"""Official-sector traffic-delay target (``target.definition: official_sector_v1``).

An opt-in alternative estimand to the default mini-sector target (target.py).
It measures sector time with the FIA timing loops (Sector1/2/3Time in FastF1
raw laps) instead of integrated-distance mini-sector boundaries, defines clean
air by the gap to the physically next car around the circuit, and compares
each sector with a per-(driver, stint, sector) clean-air expectation
``a + b * stint-lap``. Within a stint tyre age and lap number rise together, so
separate fuel and tyre slopes are not identifiable; the single trend carries
both.

Status: candidate estimand. A read-only diagnostic on the authentic 2023
season found a monotone traffic signal but no higher held-out gap-ceiling R²
than the default target (docs/research/gnnv4_r2_root_cause.md). It is never
used unless a config selects it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ESTIMAND = "official_sector_v1"
# TrackStatus codes that exclude a lap from targets: yellow (2), SC (4),
# red (5), VSC (6), VSC ending (7).
EXCLUDED_TRACK_STATUS = "2|4|5|6|7"


# Shared by tools/diagnose_r2.py (read-only scoring) and
# build_official_sector_targets (opt-in cohort_v4 labels).

def physical_gaps(aligned: pd.DataFrame, lap_length_m: float) -> pd.DataFrame:
    """Vectorised gap (s) to the physically next car (circular order) per frame."""
    frame = aligned[["TimeSec", "Driver", "Distance", "Speed", "IsValid", "IsPitLap"]].copy()
    frame = frame[frame["IsValid"].astype("boolean").fillna(False).astype(bool)
                  & ~frame["IsPitLap"].astype("boolean").fillna(False).astype(bool)]
    frame["pos"] = pd.to_numeric(frame["Distance"], errors="coerce") % float(lap_length_m)
    frame["v"] = (pd.to_numeric(frame["Speed"], errors="coerce") / 3.6).clip(lower=10.0)
    frame = frame.dropna(subset=["pos", "v"]).sort_values(["TimeSec", "pos"], kind="stable")
    group = frame.groupby("TimeSec", sort=False)["pos"]
    ahead = group.shift(-1)
    first = group.transform("first")
    size = group.transform("size")
    ahead = ahead.fillna(first + float(lap_length_m))  # wrap the leader-on-track to the first car
    gap = (ahead - frame["pos"]) / frame["v"]
    gap[size < 2] = np.inf
    frame["gap"] = gap
    return frame[["TimeSec", "Driver", "gap"]]


def official_sector_table(raw_laps: pd.DataFrame, gaps: pd.DataFrame, race_id: str) -> pd.DataFrame:
    """One row per (driver, lap, official sector) with timing-loop duration and gap stats."""
    laps = raw_laps.copy()
    laps["Driver"] = laps["DriverNumber"].astype(str)
    secs = lambda column: pd.to_timedelta(laps[column]).dt.total_seconds()  # noqa: E731
    starts = {1: secs("LapStartTime"), 2: secs("Sector1SessionTime"), 3: secs("Sector2SessionTime")}
    ends = {1: secs("Sector1SessionTime"), 2: secs("Sector2SessionTime"), 3: secs("Sector3SessionTime")}
    status = laps["TrackStatus"].astype(str)
    excluded = (status.str.contains(EXCLUDED_TRACK_STATUS) | laps["PitInTime"].notna() | laps["PitOutTime"].notna()
                | (pd.to_numeric(laps["LapNumber"], errors="coerce") <= 1)
                | laps["Deleted"].astype("boolean").fillna(False).astype(bool)
                | ~laps["IsAccurate"].astype("boolean").fillna(False).astype(bool))
    rows = []
    for sector in (1, 2, 3):
        duration = secs(f"Sector{sector}Time")
        rows.append(pd.DataFrame({
            "RaceId": race_id, "Driver": laps["Driver"], "LapNumber": pd.to_numeric(laps["LapNumber"]),
            "Stint": pd.to_numeric(laps["Stint"], errors="coerce"),
            "TyreLife": pd.to_numeric(laps["TyreLife"], errors="coerce"), "Sector": sector,
            "Start": starts[sector], "End": ends[sector], "Duration": duration,
            "Excluded": excluded.to_numpy()}))
    table = pd.concat(rows, ignore_index=True)
    table = table[np.isfinite(table["Duration"]) & np.isfinite(table["Start"]) & np.isfinite(table["End"])
                  & (table["End"] > table["Start"])].reset_index(drop=True)
    min_gap = np.full(len(table), np.nan)
    entry_gap = np.full(len(table), np.nan)
    for driver, idx in table.groupby("Driver").groups.items():
        driver_gaps = gaps[gaps["Driver"].astype(str) == str(driver)]
        if driver_gaps.empty:
            continue
        times = driver_gaps["TimeSec"].to_numpy(float)
        values = driver_gaps["gap"].to_numpy(float)
        order = np.argsort(times)
        times, values = times[order], values[order]
        for row in idx:
            lo, hi = np.searchsorted(times, [table.at[row, "Start"], table.at[row, "End"]])
            if hi > lo:
                min_gap[row] = float(np.min(values[lo:hi]))
                entry_gap[row] = float(values[lo])
    table["MinGap"] = min_gap
    table["EntryGap"] = entry_gap
    return table


def official_sector_residuals(table: pd.DataFrame, clean_gap: float = 2.5, min_clean: int = 4) -> pd.DataFrame:
    """Expected clean-air time per (driver, stint, sector) = a + b * stint-lap.

    Within a stint TyreLife and LapNumber rise together, so a separate fuel
    (lap) and tyre (age) slope are not identifiable; one linear stint-lap trend
    carries both. ``ResidualInSample`` fits on all clean laps of the stint
    (retrospective calibration, like the current target); ``ResidualCausal``
    fits only on earlier clean laps (forecast-valid).
    """
    table = table.copy()
    table["Clean"] = (~table["Excluded"]) & (table["MinGap"] > clean_gap)
    table["ResidualInSample"] = np.nan
    table["ResidualCausal"] = np.nan
    for _, group in table.groupby(["Driver", "Stint", "Sector"]):
        group = group.sort_values("LapNumber")
        clean = group[group["Clean"]]
        if len(clean) >= min_clean and clean["LapNumber"].nunique() >= 2:
            slope, intercept = np.polyfit(clean["LapNumber"], clean["Duration"], 1)
            usable = group.index[~group["Excluded"]]
            table.loc[usable, "ResidualInSample"] = (
                group.loc[usable, "Duration"] - (intercept + slope * group.loc[usable, "LapNumber"]))
        for row, lap in zip(group.index, group["LapNumber"]):
            if group.at[row, "Excluded"]:
                continue
            history = clean[clean["LapNumber"] < lap]
            if len(history) >= min_clean and history["LapNumber"].nunique() >= 2:
                slope, intercept = np.polyfit(history["LapNumber"], history["Duration"], 1)
                table.at[row, "ResidualCausal"] = table.at[row, "Duration"] - (intercept + slope * lap)
    return table


DEFAULT_OFFICIAL = {"clean_gap_sec": 2.5, "min_clean_laps": 4, "reference": "in_sample",
                    "sectors_per_lap": 3}


def official_settings(config: dict) -> dict:
    """Effective ``target.official`` settings with defaults."""
    settings = {**DEFAULT_OFFICIAL, **((config.get("target") or {}).get("official") or {})}
    if settings["reference"] not in ("in_sample", "causal"):
        raise ValueError("target.official.reference must be 'in_sample' or 'causal'.")
    return settings


def target_definition(config: dict) -> str:
    definition = str((config.get("target") or {}).get("definition", "mini_sector_v1"))
    if definition not in TARGET_DEFINITIONS:
        raise ValueError(f"target.definition must be one of {TARGET_DEFINITIONS}.")
    return definition


TARGET_DEFINITIONS = ("mini_sector_v1", "official_sector_v1", "pace_residual_v1", "speed_deficit_v1")
# Estimands whose labels need raw_laps.parquet (lap metadata / timing loops).
RAW_LAPS_DEFINITIONS = ("official_sector_v1", "pace_residual_v1")


def build_official_sector_targets(aligned: pd.DataFrame, raw_laps: pd.DataFrame,
                                  config: dict) -> tuple[pd.DataFrame, dict]:
    """Label table for one race in the schema the window builder consumes.

    ``TimeSec`` is the sector entry time (prediction anchor), ``MiniSector`` is
    the official sector index 0-2 and ``AvgGap`` is the minimum physical gap
    during the sector (99 s when no other car is on track, matching the
    pipeline's "no car ahead" convention). Excluded laps and sectors without a
    stint fit produce no label; their telemetry still feeds the inputs.
    """
    settings = official_settings(config)
    race_id = str(config["session"]["race_id"])
    lap_length = float(config["track"]["lap_length_m"])
    clip_low, clip_high = (float(value) for value in config["target"]["clip_delta_sec"])
    gaps = physical_gaps(aligned, lap_length)
    table = official_sector_residuals(official_sector_table(raw_laps, gaps, race_id),
                                      clean_gap=float(settings["clean_gap_sec"]),
                                      min_clean=int(settings["min_clean_laps"]))
    column = "ResidualInSample" if settings["reference"] == "in_sample" else "ResidualCausal"
    usable = (~table["Excluded"]) & table[column].notna()
    labels_frame = table[usable]
    teams = (raw_laps.assign(Driver=raw_laps["DriverNumber"].astype(str))
             .dropna(subset=["Team"]).groupby("Driver")["Team"].first()
             if "Team" in raw_laps else pd.Series(dtype=object))
    min_gap = labels_frame["MinGap"].replace([np.inf, -np.inf], 99.0)
    entry_gap = labels_frame["EntryGap"].replace([np.inf, -np.inf], 99.0)
    residual = labels_frame[column].astype(float)
    labels = pd.DataFrame({
        "Driver": labels_frame["Driver"].astype(str).to_numpy(),
        "TimeSec": labels_frame["Start"].to_numpy(dtype=float),
        "SectorExitTimeSec": labels_frame["End"].to_numpy(dtype=float),
        "LapNumber": labels_frame["LapNumber"].astype(int).to_numpy(),
        "MiniSector": (labels_frame["Sector"].astype(int) - 1).to_numpy(),
        "Duration": labels_frame["Duration"].to_numpy(dtype=float),
        "Baseline": (labels_frame["Duration"] - residual).to_numpy(dtype=float),
        "DeltaT_Sector": residual.clip(clip_low, clip_high).to_numpy(dtype=float),
        "AvgGap": min_gap.to_numpy(dtype=float),
        "EntryGap": entry_gap.to_numpy(dtype=float),
        "Team": labels_frame["Driver"].astype(str).map(teams).to_numpy(),
        "RaceId": race_id,
        "Estimand": ESTIMAND,
    }).sort_values(["TimeSec", "Driver"], kind="stable").reset_index(drop=True)
    report = {"estimand": ESTIMAND, "reference": settings["reference"],
              "sectors_total": int(len(table)), "sectors_excluded": int(table["Excluded"].sum()),
              "sectors_without_fit": int(((~table["Excluded"]) & table[column].isna()).sum()),
              "labels": int(len(labels))}
    return labels, report

