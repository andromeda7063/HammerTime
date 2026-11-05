"""Parameter-recovery validation for the GNNv5 traffic estimators (novel N6).

Simulates seasons of sector times with *known* pace, tyre, fuel and traffic
effects at realistic noise levels. The traffic part has a gap-dependent curve,
release events (the car ahead pits) and two following regimes. The script then
checks that the estimators recover what was injected:

- PaceModel traffic bins and slopes
- the release-event study (traffic_events)
- the regime mixture (following_regimes)
- empirical-Bayes wake priors (wake_priors)

Simulated tables are fixtures for identifiability checks only. They are never
race data and must not be reported as results.

    uv run --frozen python hammertime_100/tools/simulate_recovery.py --races 6 --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from following_regimes import FollowingRegimes  # noqa: E402
from pace_model import GAP_BINS, PaceModel  # noqa: E402
from traffic_events import find_events, lap_states, summarize_events  # noqa: E402
from wake_priors import empirical_bayes, per_race_effect  # noqa: E402

TRUE_BINS = np.array([0.03, 0.012, 0.006, 0.003, 0.001])  # relative, gap bins below 3 s


def true_traffic(gap: np.ndarray, scale: float = 1.0) -> np.ndarray:
    gap = np.asarray(gap, float)
    index = np.searchsorted(np.asarray(GAP_BINS), gap, side="right") - 1
    return np.where((gap < GAP_BINS[-1]) & (index >= 0), scale * TRUE_BINS[np.clip(index, 0, 4)], 0.0)


def simulate_season(races: int = 6, drivers: int = 20, laps: int = 50, sectors: int = 20, seed: int = 0,
                    noise: float = 0.02) -> tuple[pd.DataFrame, dict]:
    """Sector table (pace_model schema) with injected effects; returns (table, truth)."""
    rng = np.random.default_rng(seed)
    rows = []
    race_scale = {}
    for r in range(races):
        corner_share = rng.uniform(0.3, 0.7)
        scale = 0.5 + corner_share  # circuits with more corners lose more in traffic (for N4)
        race_scale[f"R{r}"] = (scale, corner_share)
        lengths = rng.uniform(2.0, 6.0, sectors)
        for d in range(drivers):
            pace = rng.normal(0, 0.01)
            gap = rng.exponential(2.5)
            pit_lap = int(rng.integers(15, 35))
            for lap in range(1, laps + 1):
                # Gap random walk with occasional releases (car ahead pits) and catches.
                if rng.random() < 0.06 and gap < 1.0:
                    gap = rng.uniform(3.0, 6.0)
                elif rng.random() < 0.05 and gap > 3.0:
                    gap = rng.uniform(0.3, 0.9)
                else:
                    gap = float(np.clip(gap + rng.normal(0, 0.15), 0.2, 8.0))
                tyre = lap if lap <= pit_lap else lap - pit_lap
                excluded = lap in (1, pit_lap)
                for s in range(sectors):
                    g = gap + rng.normal(0, 0.05)
                    regime_extra = (rng.random() < 1 / (1 + np.exp(2 * (g - 0.8)))) * rng.normal(0.02, 0.01)
                    injected = float(true_traffic(np.array([g]), scale)[0]) + (regime_extra if g < 2 else 0.0)
                    rel = pace + 0.0008 * tyre - 0.02 * lap / laps + injected + rng.standard_t(4) * noise
                    rows.append((f"R{r}", str(d), lap, s, lengths[s] * (1 + rel), 0.0, g,
                                 "SOFT" if lap <= pit_lap else "HARD", float(tyre), excluded, injected))
    table = pd.DataFrame(rows, columns=["RaceId", "Driver", "LapNumber", "MiniSector", "Duration", "TimeSec",
                                        "EntryGap", "Compound", "TyreLife", "Excluded", "TrueTraffic"])
    table["RaceProgress"] = table["LapNumber"] / laps
    table["Stint"] = np.where(table["Compound"] == "SOFT", 1.0, 2.0)
    truth = {"traffic_bins_relative_mean_scale": (TRUE_BINS * np.mean([v[0] for v in race_scale.values()])).tolist(),
             "race_scale": race_scale, "tyre_slope": 0.0008, "fuel_slope": -0.02}
    return table, truth


def recovery_report(table: pd.DataFrame, truth: dict) -> dict:
    pace = PaceModel().fit(table)
    bins = np.searchsorted(np.asarray(GAP_BINS), table["EntryGap"].to_numpy(), side="right") - 1
    true_bins = [float(table.loc[bins == k, "TrueTraffic"].mean()) for k in range(len(GAP_BINS) - 1)]
    report = {"pace_traffic_bins": pace.traffic.round(5).tolist(),
              "true_traffic_bins": np.round(true_bins, 5).tolist(),
              "tyre_slope": pace.tyre_slope, "fuel_slope": pace.fuel_slope}
    ref = table.groupby(["RaceId", "MiniSector"])["Duration"].transform("median").to_numpy()
    relative = table["Duration"].to_numpy() / ref - 1.0
    adjusted = relative - pace._global_part(table.assign(EntryGap=99.0))
    events = find_events(lap_states(table, adjusted), "release")
    summary = summarize_events(events, draws=200)
    gaps = table["EntryGap"].to_numpy()
    report["release_event_effect"] = summary
    true_events = find_events(lap_states(table, table["TrueTraffic"].to_numpy()), "release")
    report["release_true_effect"] = float(true_events["traffic_effect"].mean()) if len(true_events) else None
    close = gaps < 2.0
    # 'adjusted' keeps the traffic part; centre it on the clean-air level.
    regimes = FollowingRegimes().fit(adjusted[close] - np.median(adjusted[~close]), gaps[close])
    report["regimes"] = regimes.params
    effects = per_race_effect(table, adjusted - np.median(adjusted))
    descriptors = np.array([truth["race_scale"][race][1] for race in effects.index])
    eb = empirical_bayes(effects["theta"].to_numpy(), effects["se"].to_numpy(), descriptors)
    report["wake_prior_slope_on_corner_share"] = eb["beta"][1]
    report["wake_prior_tau2"] = eb["tau2"]
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--races", type=int, default=6)
    parser.add_argument("--drivers", type=int, default=20)
    parser.add_argument("--laps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    table, truth = simulate_season(args.races, args.drivers, args.laps, seed=args.seed)
    print(json.dumps({"note": "Synthetic identifiability check only; not race data.",
                      **recovery_report(table, truth)}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
