"""Natural-experiment estimate of traffic loss (novel N2: release / catch event study).

A *release* is a lap where a follower stuck close behind a car (entry gap at
most ``close_gap`` on the ``window`` laps before) is suddenly in clean air
(gap at least ``clear_gap`` on the ``window`` laps after). It happens when the
car ahead pits, is overtaken or retires, which is unrelated to the
follower's own pace that lap. A *catch* is the mirror image.

The paired within-driver, within-stint change in pace across the event
(after minus before) estimates the traffic effect with each driver as their
own control. The pace is the lap mean of the trend-adjusted relative sector
time (tyre and fuel trends from the pace model are removed). Released laps
should be faster, so the release estimate of traffic loss is
``before - after``. CIs come from a race bootstrap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def lap_states(table: pd.DataFrame, adjusted_relative: np.ndarray) -> pd.DataFrame:
    """One row per (race, driver, lap): median entry gap, mean adjusted pace, leader, flags."""
    frame = table[["RaceId", "Driver", "LapNumber", "EntryGap", "Excluded"]].copy()
    frame["pace"] = adjusted_relative
    frame["Leader"] = table["Leader"].astype(str) if "Leader" in table else "None"
    frame["Stint"] = table["Stint"] if "Stint" in table else 1.0
    grouped = frame.groupby(["RaceId", "Driver", "LapNumber"], sort=True)
    laps = grouped.agg(gap=("EntryGap", "median"), pace=("pace", "mean"), excluded=("Excluded", "max"),
                       stint=("Stint", "first"), sectors=("pace", "size"),
                       leader=("Leader", lambda values: values.mode().iloc[0] if len(values) else "None"))
    return laps.reset_index()


def find_events(laps: pd.DataFrame, kind: str = "release", close_gap: float = 1.0, clear_gap: float = 2.5,
                window: int = 2, min_sectors: int = 10, pit_laps: set | None = None) -> pd.DataFrame:
    """Events with the mean pace on the ``window`` laps before and after (event lap excluded).

    ``pit_laps`` is a set of (RaceId, Driver, LapNumber) pit in/out laps. Pass it
    from raw lap metadata: labelled sector tables usually contain no pit-lap rows,
    so a leader's pit stop is otherwise invisible to the cause attribution.
    """
    if kind not in ("release", "catch"):
        raise ValueError("kind must be 'release' or 'catch'.")
    events = []
    if pit_laps is None:
        pit_laps = {(row.RaceId, str(row.Driver), int(row.LapNumber))
                    for row in laps[laps["excluded"].astype(bool)].itertuples(index=False)}
    else:
        pit_laps = {(str(race), str(driver), int(lap)) for race, driver, lap in pit_laps}
    for (race, driver), series in laps.groupby(["RaceId", "Driver"], sort=False):
        series = series.sort_values("LapNumber").reset_index(drop=True)
        lap_index = {int(lap): i for i, lap in enumerate(series["LapNumber"])}
        for i, row in series.iterrows():
            lap = int(row["LapNumber"])
            before = [lap_index.get(lap - k) for k in range(1, window + 1)]
            after = [lap_index.get(lap + k) for k in range(1, window + 1)]
            if None in before or None in after:
                continue
            rows = series.loc[before + after]
            if rows["excluded"].astype(bool).any() or (rows["sectors"] < min_sectors).any():
                continue
            if rows["stint"].nunique(dropna=False) > 1:
                continue
            gaps_before = series.loc[before, "gap"]
            gaps_after = series.loc[after, "gap"]
            # Anchor each event at its crossing lap so one transition is counted once:
            # the gap crosses the midpoint between lap - 1 and lap.
            midpoint = 0.5 * (close_gap + clear_gap)
            previous_gap, current_gap = series.loc[before[0], "gap"], row["gap"]
            if kind == "release":
                hit = ((gaps_before <= close_gap).all() and (gaps_after >= clear_gap).all()
                       and previous_gap <= midpoint < current_gap)
            else:
                hit = ((gaps_before >= clear_gap).all() and (gaps_after <= close_gap).all()
                       and previous_gap >= midpoint > current_gap)
            if not hit:
                continue
            leader = str(series.loc[before[0], "leader"])
            cause = "leader_pitted" if any((race, leader, lap + k) in pit_laps for k in (-1, 0, 1)) else (
                "leader_changed" if str(row["leader"]) != leader else "gap_change")
            events.append({"RaceId": race, "Driver": driver, "LapNumber": lap, "kind": kind, "cause": cause,
                           "pace_before": float(series.loc[before, "pace"].mean()),
                           "pace_after": float(series.loc[after, "pace"].mean())})
    result = pd.DataFrame(events, columns=["RaceId", "Driver", "LapNumber", "kind", "cause",
                                           "pace_before", "pace_after"])
    # Traffic loss estimate: release -> before - after; catch -> after - before.
    result["traffic_effect"] = np.where(result["kind"] == "release",
                                        result["pace_before"] - result["pace_after"],
                                        result["pace_after"] - result["pace_before"])
    return result


# Causes whose timing is plausibly unrelated to the follower's own pace. An
# overtake ("leader_changed") is self-selected: the follower is often faster.
EXOGENOUS_CAUSES = ("leader_pitted",)


def _bootstrap_mean(events: pd.DataFrame, draws: int, seed: int) -> tuple[float, list[float] | None]:
    """Mean effect with a race-bootstrap 95% CI (races are the independent units)."""
    estimate = float(events["traffic_effect"].mean())
    races = events["RaceId"].unique()
    if len(races) < 2:
        return estimate, None
    rng = np.random.default_rng(seed)
    by_race = {race: frame["traffic_effect"].to_numpy() for race, frame in events.groupby("RaceId")}
    means = [np.mean(np.concatenate([by_race[race] for race in rng.choice(races, size=len(races), replace=True)]))
             for _ in range(draws)]
    return estimate, [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _scaled(estimate, ci, lap_time_sec) -> dict:
    result = {}
    if lap_time_sec is not None:
        result["mean_seconds_per_lap"] = estimate * float(lap_time_sec)
        result["ci95_seconds_per_lap"] = None if ci is None else [value * float(lap_time_sec) for value in ci]
    return result


def summarize_events(events: pd.DataFrame, lap_time_sec: float | None = None, draws: int = 1000,
                     seed: int = 42) -> dict:
    """Pooled and per-cause traffic effects (relative per sector; optional s/lap) with race-bootstrap CIs.

    ``primary_causal`` pools only exogenous causes (``EXOGENOUS_CAUSES``), the
    estimate to use for gate proposals; the pooled value mixes in self-selected
    overtakes.
    """
    if events.empty:
        return {"events": 0, "mean_relative": None, "ci95_relative": None, "by_cause": {}, "primary_causal": None}
    estimate, ci = _bootstrap_mean(events, draws, seed)
    summary = {"events": int(len(events)), "races": int(events["RaceId"].nunique()), "mean_relative": estimate,
               "ci95_relative": ci, **_scaled(estimate, ci, lap_time_sec), "by_cause": {}}
    for cause, group in events.groupby("cause"):
        cause_estimate, cause_ci = _bootstrap_mean(group, draws, seed)
        summary["by_cause"][str(cause)] = {"n": int(len(group)), "races": int(group["RaceId"].nunique()),
                                           "mean_relative": cause_estimate, "ci95_relative": cause_ci,
                                           **_scaled(cause_estimate, cause_ci, lap_time_sec)}
    exogenous = events[events["cause"].isin(EXOGENOUS_CAUSES)]
    if exogenous.empty:
        summary["primary_causal"] = None
    else:
        causal_estimate, causal_ci = _bootstrap_mean(exogenous, draws, seed)
        summary["primary_causal"] = {"causes": list(EXOGENOUS_CAUSES), "n": int(len(exogenous)),
                                     "races": int(exogenous["RaceId"].nunique()),
                                     "mean_relative": causal_estimate, "ci95_relative": causal_ci,
                                     **_scaled(causal_estimate, causal_ci, lap_time_sec)}
    return summary
