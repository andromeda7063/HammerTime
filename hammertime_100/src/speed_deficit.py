"""Speed-deficit target with kinematic integration (novel N3, estimand ``speed_deficit_v1``).

Traffic shows up as lost speed in corners and on exits before it shows up in
a noisy integrated sector time. For each frame, the driver's speed is compared
with the driver's *own causal clean-air reference* at the same track position
(25 m distance bins; median over the driver's last ``reference_laps``
completed clean passes of that bin, strictly earlier laps). Time loss then
follows from kinematics::

    dt_loss = integral (1/v - 1/v_ref) ds = integral (1 - v / v_ref) dt
            ~ sum_frames  dt * (1 - v / v_ref)

summed per (driver, lap, mini-sector). The reference uses only clean frames
(race-order gap above ``clean_gap``), so a car stuck in a train does not
learn a slow reference. Limits: telemetry is 4 Hz and interpolated, so apex
minima are smoothed; the estimand is review-gated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ESTIMAND = "speed_deficit_v1"


def frame_time_loss(aligned: pd.DataFrame, bin_m: float = 25.0, reference_laps: int = 5,
                    clean_gap: float = 2.5, dt: float = 0.25) -> pd.DataFrame:
    """Per-frame kinematic time loss against the own causal clean-air speed reference."""
    frame = aligned[["TimeSec", "Driver", "LapNumber", "Distance", "Speed", "MiniSector",
                     "IsValid", "IsPitLap", "IsSafetyCar"] + (["DeltaT"] if "DeltaT" in aligned else [])].copy()
    frame["Driver"] = frame["Driver"].astype(str)
    for column in ("IsValid", "IsPitLap", "IsSafetyCar"):
        frame[column] = frame[column].astype("boolean").fillna(column != "IsValid").astype(bool)
    frame = frame[frame["IsValid"] & ~frame["IsPitLap"] & ~frame["IsSafetyCar"]].copy()
    frame = frame.dropna(subset=["LapNumber", "Distance", "Speed"])
    frame["bin"] = np.floor(pd.to_numeric(frame["Distance"]) / bin_m).astype(int)
    clean = frame["DeltaT"].fillna(99.0) > clean_gap if "DeltaT" in frame else pd.Series(True, index=frame.index)
    passes = (frame[clean].groupby(["Driver", "bin", "LapNumber"], sort=True)["Speed"].mean()
              .rename("pass_speed").reset_index())
    passes["v_ref"] = (passes.groupby(["Driver", "bin"], sort=False)["pass_speed"]
                       .transform(lambda s: s.rolling(reference_laps, min_periods=2).median().shift(1)))
    # The reference for lap L is the latest reference computed from laps < L.
    reference = passes[["Driver", "bin", "LapNumber", "v_ref"]].dropna().sort_values("LapNumber")
    frame = frame.sort_values("LapNumber")
    joined = pd.merge_asof(frame.reset_index().sort_values("LapNumber"),
                           reference.assign(LapRef=reference["LapNumber"]).sort_values("LapNumber"),
                           on="LapNumber", by=["Driver", "bin"], direction="backward", allow_exact_matches=True)
    # allow_exact_matches includes the row computed *for* lap L, whose value only uses laps < L (shift(1)).
    joined = joined.set_index("index").sort_index()
    v = joined["Speed"].to_numpy(dtype=float)
    v_ref = joined["v_ref"].to_numpy(dtype=float)
    ok = np.isfinite(v_ref) & (v_ref > 5.0)
    joined["frame_loss"] = np.where(ok, dt * (1.0 - v / np.where(ok, v_ref, 1.0)), np.nan)
    return joined


def speed_deficit_labels(aligned: pd.DataFrame, race_id: str, dt: float = 0.25, **kwargs) -> tuple[pd.DataFrame, dict]:
    """Per-(driver, lap, mini-sector) kinematic time-loss labels in the window-builder schema."""
    frames = frame_time_loss(aligned, dt=dt, **kwargs)
    grouped = frames.groupby(["Driver", "LapNumber", "MiniSector"], sort=False)
    labels = grouped.agg(TimeSec=("TimeSec", "min"), SectorExitTimeSec=("TimeSec", "max"),
                         DeltaT_Sector=("frame_loss", "sum"), coverage=("frame_loss", lambda s: s.notna().mean()),
                         frames=("frame_loss", "size"),
                         AvgGap=("DeltaT", "mean") if "DeltaT" in frames else ("TimeSec", lambda s: np.nan))
    labels = labels.reset_index()
    labels = labels[(labels["coverage"] >= 0.9) & (labels["frames"] >= 3)].copy()
    labels["Duration"] = labels["SectorExitTimeSec"] - labels["TimeSec"] + dt
    labels["Baseline"] = labels["Duration"] - labels["DeltaT_Sector"]
    labels["LapNumber"] = labels["LapNumber"].astype(int)
    labels["MiniSector"] = labels["MiniSector"].astype(int)
    labels["RaceId"] = race_id
    labels["Team"] = None
    labels["Estimand"] = ESTIMAND
    report = {"estimand": ESTIMAND, "labels": int(len(labels)),
              "frames_with_reference": float(np.isfinite(frames["frame_loss"]).mean()) if len(frames) else 0.0}
    columns = ["Driver", "TimeSec", "SectorExitTimeSec", "LapNumber", "MiniSector", "Duration", "Baseline",
               "DeltaT_Sector", "AvgGap", "Team", "RaceId", "Estimand"]
    return labels[columns].sort_values(["TimeSec", "Driver"]).reset_index(drop=True), report
