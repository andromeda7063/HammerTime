"""Read-only traffic study on authentic data: data-derived estimates for the gate review.

Reads the verified normalized source and raw laps one race at a time (never
writes into them), then reports:

- pace-model traffic curve (relative and seconds per mini-sector) with a race-bootstrap CI
- the release/catch event study (natural-experiment traffic effect, CI)
- the monotone-boosting traffic curve and censored blocking-vs-aero split
- following-regime mixture parameters
- empirical-Bayes wake priors over circuit descriptors
- gate *proposals* derived from the data (they change nothing; see OPEN_QUESTIONS)

Fits use training races only (same race order rule as the cohort split).
The output is an estimate of the traffic effect, not a held-out model score.

    uv run --frozen python hammertime_100/tools/traffic_study.py \
        --normalized-source <run>/race_cache --raw-sessions-dir <raw_sessions> \
        --output .local/research-history/traffic-study.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataset import _partition_races  # noqa: E402
from following_regimes import FollowingRegimes  # noqa: E402
from interaction_model import (CensoredPaceModel, MonotoneTrafficModel, gap_chain,  # noqa: E402
                               leader_relative_time)
from pace_model import PaceModel, bootstrap_traffic_curve, build_sector_table  # noqa: E402
from traffic_events import find_events, lap_states, summarize_events  # noqa: E402
from wake_priors import (TELEMETRY_DESCRIPTORS, circuit_descriptors, empirical_bayes,  # noqa: E402
                         per_race_effect, standardized_meta_regression, telemetry_descriptors)


def _json(value):
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def pit_lap_set(raw_laps: pd.DataFrame, race_id: str) -> set:
    """(RaceId, DriverNumber, LapNumber) for pit in/out laps from raw FastF1 laps."""
    pit = raw_laps["PitInTime"].notna() | raw_laps["PitOutTime"].notna()
    rows = raw_laps.loc[pit, ["DriverNumber", "LapNumber"]].dropna()
    return {(race_id, str(driver), int(lap)) for driver, lap in rows.itertuples(index=False)}


def study(tables: dict[str, pd.DataFrame], race_order: list[str], bootstrap: int = 20,
          pit_laps: set | None = None, descriptors: pd.DataFrame | None = None) -> dict:
    """All estimates from per-race sector tables (pace_model.build_sector_table schema + Leader)."""
    groups = _partition_races([{"race_id": race} for race in race_order], 0.70, 0.15)
    train_races = [item["race_id"] for item in groups[0]]
    table = pd.concat([tables[race] for race in race_order], ignore_index=True)
    train = table[table["RaceId"].isin(train_races)].reset_index(drop=True)
    pace = PaceModel().fit(train)
    typical = float(np.median(train["Duration"]))
    result = {"train_races": train_races, "typical_sector_sec": typical,
              "pace_traffic_curve": pace.traffic_curve(typical),
              "pace_traffic_ci95_relative": bootstrap_traffic_curve(train, train_races, draws=bootstrap),
              "tyre_slope": pace.tyre_slope, "fuel_slope": pace.fuel_slope}
    ref = table.groupby(["RaceId", "MiniSector"])["Duration"].transform("median").to_numpy(dtype=float)
    relative = table["Duration"].to_numpy(dtype=float) / ref - 1.0
    adjusted = relative - pace._global_part(table.assign(EntryGap=99.0))
    lap_time = typical * table["MiniSector"].nunique()
    laps = lap_states(table, adjusted)
    result["release_events"] = summarize_events(find_events(laps, "release", pit_laps=pit_laps),
                                                lap_time_sec=lap_time)
    result["catch_events"] = summarize_events(find_events(laps, "catch", pit_laps=pit_laps),
                                              lap_time_sec=lap_time)
    result["leader_coverage"] = float(table["Leader"].notna().mean()) if "Leader" in table else 0.0
    expected = pace.expected_clean(train, "in_session")
    train_ref = train.groupby(["RaceId", "MiniSector"])["Duration"].transform("median").to_numpy(dtype=float)
    train_rel = train["Duration"].to_numpy(dtype=float) / train_ref - 1.0
    potential = expected / train_ref - 1.0
    residual = train_rel - potential
    monotone = MonotoneTrafficModel().fit(train.assign(SectorRefSpeed=train_ref), residual)
    result["monotone_curve_relative"] = monotone.curve(train.assign(SectorRefSpeed=train_ref))
    censored = CensoredPaceModel().fit(train_rel, potential, leader_relative_time(train, train_rel),
                                       train["EntryGap"].to_numpy(dtype=float))
    parts = censored.decompose(potential, leader_relative_time(train, train_rel), train["EntryGap"].to_numpy(float))
    close = train["EntryGap"].to_numpy(float) < 1.0
    result["censored"] = {**censored.params,
                          "mean_blocking_rel_gap_lt_1s": float(np.nanmean(parts["blocking"][close])),
                          "mean_aero_rel_gap_lt_1s": float(np.nanmean(parts["aero"][close]))}
    near = train["EntryGap"].to_numpy(float) < 2.0
    clean_level = float(np.nanmedian(residual[~near])) if (~near).any() else 0.0
    regimes = FollowingRegimes().fit(residual[near] - clean_level, train["EntryGap"].to_numpy(float)[near])
    result["regimes"] = regimes.params
    # Wake priors need traffic isolated from pace: use the pace-model residual
    # after each race's own effects (sector, driver, compound), not just trends.
    expected_all = pace.expected_clean(table, "in_session")
    pace_residual = (table["Duration"].to_numpy(dtype=float) - expected_all) / ref
    effects = per_race_effect(table, pace_residual)
    if descriptors is not None and set(TELEMETRY_DESCRIPTORS).issubset(descriptors.columns):
        names = list(TELEMETRY_DESCRIPTORS)
    else:  # fallback when telemetry descriptors are not supplied
        descriptors = circuit_descriptors(table)
        names = ["sector_time_mean", "sector_time_cv"]
    usable = descriptors.reindex(effects.index)[names]
    if len(effects) >= len(names) + 3 and np.isfinite(usable.to_numpy()).all():
        fit = standardized_meta_regression(effects, descriptors, names)
        result["wake_priors"] = {"per_race": effects.to_dict(orient="index"),
                                 "descriptors": descriptors.reindex(effects.index)[names].to_dict(orient="index"),
                                 "tau2": fit["tau2"], "between_circuit_sd": fit["between_circuit_sd"],
                                 "intercept": fit["intercept"], "coefficients": fit["coefficients"],
                                 "note": "beta_per_sd: change in the close-vs-clean effect per 1 SD of the descriptor."}
    clean = table["EntryGap"] >= 3.0
    result["gate_proposals"] = {
        "note": "Data-derived proposals for review only; configured gates are unchanged.",
        "clean_air_mean_pace_residual_sec": float(np.nanmean((table["Duration"] - pace.expected_clean(table))[clean])),
        "release_traffic_loss_seconds_per_lap": result["release_events"].get("mean_seconds_per_lap"),
        "release_traffic_loss_ci95_seconds_per_lap": result["release_events"].get("ci95_seconds_per_lap"),
        # Primary proposal: exogenous releases only (the car ahead pitted).
        "causal_release_loss_seconds_per_lap": (result["release_events"].get("primary_causal") or {})
        .get("mean_seconds_per_lap"),
        "causal_release_loss_ci95_seconds_per_lap": (result["release_events"].get("primary_causal") or {})
        .get("ci95_seconds_per_lap"),
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--normalized-source", type=Path, required=True)
    parser.add_argument("--raw-sessions-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=20)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    from cohort_v4 import _read_source, raw_laps_path
    specs, _records, aligned_paths, label_tables, _hash = _read_source(args.normalized_source.expanduser().resolve())
    tables, order, pits, descriptor_rows = {}, [], set(), {}
    for spec, path, labels in zip(specs, aligned_paths, label_tables):
        race_id = str(spec["race_id"])
        aligned = pd.read_parquet(path)
        chain = gap_chain(aligned, float(spec["lap_length_m"]))
        raw = pd.read_parquet(raw_laps_path(args.raw_sessions_dir, race_id))
        tables[race_id] = build_sector_table(labels.reset_index(drop=True), raw, chain)
        pits |= pit_lap_set(raw, race_id)
        descriptor_rows[race_id] = telemetry_descriptors(aligned)
        order.append(race_id)
        print(f"[traffic_study] {race_id}: {len(tables[race_id])} sectors", file=sys.stderr)
        del aligned, chain
    report = {"artifact_type": "hammertime-traffic-study",
              "note": "Read-only estimates on authentic data; not a held-out model score.",
              **study(tables, order, bootstrap=args.bootstrap, pit_laps=pits,
                      descriptors=pd.DataFrame.from_dict(descriptor_rows, orient="index"))}
    text = json.dumps(_json(report), indent=2, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
