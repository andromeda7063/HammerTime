"""Evaluation protocol for weak-signal traffic models (GNNv5 audit redesign).

Reported *next to* the unchanged gate metrics (MAE, R² and physics tests):

- race-grouped cross-validation folds (no race shared between train and test)
- race-bootstrap 95% CIs for every metric (races are the independent units;
  windows and sectors inside a race are pseudo-replicates)
- R² as a fraction of the explained-variance ceiling (``noise_ceiling_r2``)
- Student-t negative log-likelihood and CRPS (Gaussian and Student-t closed forms)
- lap-level traffic-loss error (sums over a driver-lap, where noise averages down)
- calibration of the traffic curve (predicted vs observed mean by gap bin)
- split-conformal prediction intervals calibrated with race-grouped residuals (N7)
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import special, stats

GAP_BINS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, np.inf)


def race_folds(race_ids: list[str], n_folds: int = 7, seed: int = 42) -> list[tuple[list[str], list[str]]]:
    """Grouped folds over races: each race is held out exactly once."""
    races = list(dict.fromkeys(str(race) for race in race_ids))
    order = np.random.default_rng(seed).permutation(len(races))
    chunks = np.array_split(order, min(n_folds, len(races)))
    folds = []
    for chunk in chunks:
        held = [races[i] for i in chunk]
        folds.append(([race for race in races if race not in held], held))
    return folds


def r2(y_true, y_pred) -> float | None:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    total = float(np.sum((y_true - y_true.mean()) ** 2))
    return None if len(y_true) < 2 or total <= 0 else 1.0 - float(np.sum((y_true - y_pred) ** 2)) / total


def student_t_nll(y, mu, scale, nu: float = 4.0) -> float:
    """Mean negative log-likelihood of a Student-t predictive distribution."""
    y, mu, scale = (np.asarray(v, float) for v in (y, mu, scale))
    return float(-np.mean(stats.t.logpdf(y, df=nu, loc=mu, scale=scale)))


def crps_gaussian(y, mu, sigma) -> float:
    y, mu, sigma = (np.asarray(v, float) for v in (y, mu, sigma))
    z = (y - mu) / sigma
    return float(np.mean(sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))))


def crps_student_t(y, mu, scale, nu: float = 4.0) -> float:
    """Closed-form CRPS of a location-scale Student-t (nu > 1)."""
    if nu <= 1:
        raise ValueError("CRPS of a Student-t requires nu > 1.")
    y, mu, scale = (np.asarray(v, float) for v in (y, mu, scale))
    z = (y - mu) / scale
    beta = special.beta(0.5, nu - 0.5) / special.beta(0.5, nu / 2) ** 2
    term = (z * (2 * stats.t.cdf(z, nu) - 1) + 2 * stats.t.pdf(z, nu) * (nu + z ** 2) / (nu - 1)
            - 2 * math.sqrt(nu) * beta / (nu - 1))
    return float(np.mean(scale * term))


def noise_ceiling_r2(y, gap, sector=None) -> float | None:
    """In-sample R² of the best gap-bin (x sector) predictor: an upper bound for gap-driven skill."""
    frame = pd.DataFrame({"y": np.asarray(y, float), "g": pd.cut(np.asarray(gap, float), GAP_BINS, right=False)})
    keys = ["g"]
    if sector is not None:
        frame["s"] = np.asarray(sector)
        keys.append("s")
    fitted = frame.groupby(keys, observed=True)["y"].transform("mean")
    return r2(frame["y"], fitted)


def lap_aggregate_error(records: pd.DataFrame) -> dict:
    """MAE of per-(race, driver, lap) sums of predicted vs observed delay."""
    laps = records.groupby(["RaceId", "Driver", "LapNumber"])[["y_true", "y_pred"]].sum()
    return {"laps": int(len(laps)), "lap_mae_sec": float(np.mean(np.abs(laps["y_true"] - laps["y_pred"]))),
            "lap_r2": r2(laps["y_true"], laps["y_pred"])}


def curve_calibration(records: pd.DataFrame, gap_column: str = "gap_sec") -> list[dict]:
    """Predicted vs observed mean delay per gap bin."""
    frame = records.dropna(subset=[gap_column])
    bins = pd.cut(frame[gap_column], GAP_BINS, right=False)
    rows = []
    for key, group in frame.groupby(bins, observed=True):
        rows.append({"gap_bin": str(key), "n": int(len(group)), "mean_true": float(group["y_true"].mean()),
                     "mean_pred": float(group["y_pred"].mean())})
    return rows


def race_bootstrap(records: pd.DataFrame, metric, draws: int = 500, seed: int = 42) -> dict:
    """Point estimate and race-bootstrap 95% CI of ``metric(records) -> float``."""
    races = records["RaceId"].astype(str).unique()
    by_race = {race: frame for race, frame in records.groupby(records["RaceId"].astype(str))}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        sample = pd.concat([by_race[race] for race in rng.choice(races, size=len(races), replace=True)],
                           ignore_index=True)
        value = metric(sample)
        if value is not None and np.isfinite(value):
            values.append(value)
    point = metric(records)
    return {"estimate": point, "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
            if values else None, "draws": len(values)}


def conformal_interval(calibration_residuals: np.ndarray, alpha: float = 0.1) -> float:
    """Split-conformal half-width: the ceil((n+1)(1-alpha))/n quantile of |residual|."""
    scores = np.sort(np.abs(np.asarray(calibration_residuals, float)))
    n = len(scores)
    if n == 0:
        raise ValueError("Conformal calibration needs residuals.")
    rank = min(n, int(math.ceil((n + 1) * (1 - alpha))))
    return float(scores[rank - 1])


def race_grouped_conformal(records: pd.DataFrame, calibration_races: list[str], alpha: float = 0.1,
                           unit: str = "lap") -> dict:
    """Conformal half-width from calibration races; coverage on the remaining races.

    ``unit='lap'`` calibrates on per-lap traffic-loss sums (the broadcast unit).
    """
    frame = records.copy()
    if unit == "lap":
        frame = frame.groupby(["RaceId", "Driver", "LapNumber"], as_index=False)[["y_true", "y_pred"]].sum()
    is_cal = frame["RaceId"].astype(str).isin([str(r) for r in calibration_races])
    width = conformal_interval((frame.loc[is_cal, "y_true"] - frame.loc[is_cal, "y_pred"]).to_numpy(), alpha)
    test = frame[~is_cal]
    covered = (np.abs(test["y_true"] - test["y_pred"]) <= width).mean() if len(test) else None
    return {"alpha": alpha, "unit": unit, "half_width_sec": width,
            "test_coverage": None if covered is None else float(covered), "test_rows": int(len(test))}


def evaluation_report(records: pd.DataFrame, train_targets: np.ndarray | None = None,
                      calibration_races: list[str] | None = None, draws: int = 200) -> dict:
    """All protocol diagnostics for held-out prediction records (y_true, y_pred, gap_sec, ...)."""
    y, pred = records["y_true"].to_numpy(float), records["y_pred"].to_numpy(float)
    report = {
        "mae": race_bootstrap(records, lambda f: float(np.mean(np.abs(f["y_true"] - f["y_pred"]))), draws),
        "r2": race_bootstrap(records, lambda f: r2(f["y_true"], f["y_pred"]), draws),
        "mae_zero": float(np.mean(np.abs(y))),
        "mae_skill_vs_zero": float(1 - np.mean(np.abs(y - pred)) / max(np.mean(np.abs(y)), 1e-12)),
    }
    if "gap_sec" in records:
        ceiling = noise_ceiling_r2(y, records["gap_sec"].to_numpy(float),
                                   records["MiniSector"].to_numpy() if "MiniSector" in records else None)
        report["noise_ceiling_r2"] = ceiling
        report["r2_fraction_of_ceiling"] = (None if not ceiling or report["r2"]["estimate"] is None
                                            else report["r2"]["estimate"] / ceiling)
        report["curve_calibration"] = curve_calibration(records)
    scale = 1.4826 * float(np.median(np.abs((y - pred) - np.median(y - pred)))) + 1e-9
    report["student_t_nll_nu4"] = student_t_nll(y, pred, np.full_like(y, scale))
    report["crps_student_t_nu4"] = crps_student_t(y, pred, np.full_like(y, scale))
    if {"Driver", "LapNumber"}.issubset(records.columns):
        report["lap_level"] = lap_aggregate_error(records)
    if calibration_races:
        report["conformal_lap_90"] = race_grouped_conformal(records, calibration_races, 0.1, "lap")
    if train_targets is not None and len(train_targets):
        report["train_median_mae"] = float(np.mean(np.abs(y - np.median(train_targets))))
    return report
