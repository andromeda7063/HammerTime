"""Hierarchical circuit transfer of wake sensitivity (novel N4).

Each race r gives a noisy estimate theta_r (for example the pace-model
traffic coefficient for gaps below 1 s) with standard error se_r. Circuits
differ systematically (corner speeds, full-throttle share, DRS zones), so::

    theta_r = x_r' beta + eta_r + err_r,   eta_r ~ N(0, tau^2),  err_r ~ N(0, se_r^2)

beta and tau^2 are estimated by precision-weighted least squares with a
DerSimonian-Laird moment estimator for tau^2. Each race then gets a shrunken
(posterior-mean) estimate, and an unseen circuit gets the prior
``x' beta`` with variance ``tau^2 + x' Var(beta) x``. That is an informed
wake prior for a held-out track instead of "no reference".
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def circuit_descriptors(table: pd.DataFrame) -> pd.DataFrame:
    """Per-race descriptors from a sector table: mean / spread of sector reference speed proxies."""
    ref = table.groupby(["RaceId", "MiniSector"])["Duration"].median().rename("ref").reset_index()
    stats = ref.groupby("RaceId")["ref"].agg(["mean", "std"])
    stats.columns = ["sector_time_mean", "sector_time_std"]
    # Spread of mini-sector durations relative to their mean: higher for tracks
    # that mix slow corners with long straights.
    stats["sector_time_cv"] = stats["sector_time_std"] / stats["sector_time_mean"]
    return stats


def per_race_effect(table: pd.DataFrame, residual_rel: np.ndarray, close_gap: float = 1.0) -> pd.DataFrame:
    """Difference in mean residual between gap < close_gap and gap >= 3 s, with standard error, per race."""
    frame = pd.DataFrame({"RaceId": table["RaceId"].to_numpy(), "gap": table["EntryGap"].to_numpy(float),
                          "r": residual_rel})
    rows = []
    for race, group in frame.groupby("RaceId"):
        close = group.loc[group["gap"] < close_gap, "r"].dropna()
        clean = group.loc[group["gap"] >= 3.0, "r"].dropna()
        if len(close) < 20 or len(clean) < 20:
            continue
        estimate = close.mean() - clean.mean()
        se = np.sqrt(close.var(ddof=1) / len(close) + clean.var(ddof=1) / len(clean))
        if not (np.isfinite(estimate) and np.isfinite(se) and se > 0):
            continue  # degenerate race (no residual variation): carries no usable information
        rows.append({"RaceId": race, "theta": float(estimate), "se": float(se), "n_close": int(len(close))})
    return pd.DataFrame(rows).set_index("RaceId") if rows else pd.DataFrame(columns=["theta", "se", "n_close"])


def empirical_bayes(theta: np.ndarray, se: np.ndarray, x: np.ndarray) -> dict:
    """Random-effects meta-regression (DerSimonian-Laird) with shrinkage and prior prediction."""
    theta, se = np.asarray(theta, float), np.asarray(se, float)
    x = np.column_stack([np.ones(len(theta)), np.asarray(x, float)]) if np.ndim(x) else np.ones((len(theta), 1))
    keep = np.isfinite(theta) & np.isfinite(se) & (se > 0) & np.isfinite(x).all(axis=1)
    if keep.sum() < x.shape[1]:
        raise ValueError("empirical_bayes needs at least as many finite, positive-SE races as parameters.")
    theta, se, x = theta[keep], se[keep], x[keep]
    w = 1.0 / se ** 2
    xtwx = x.T @ (w[:, None] * x)
    beta_fixed = np.linalg.pinv(xtwx) @ (x.T @ (w * theta))  # pinv tolerates collinear descriptors
    q = float(np.sum(w * (theta - x @ beta_fixed) ** 2))
    k, p = len(theta), x.shape[1]
    trace = np.sum(w) - np.trace(np.linalg.pinv(xtwx) @ (x.T @ ((w ** 2)[:, None] * x)))
    tau2 = max(0.0, (q - (k - p)) / trace) if trace > 0 else 0.0
    w_star = 1.0 / (se ** 2 + tau2)
    cov_beta = np.linalg.pinv(x.T @ (w_star[:, None] * x))
    beta = cov_beta @ (x.T @ (w_star * theta))
    prior = x @ beta
    shrink = tau2 / (tau2 + se ** 2) if tau2 > 0 else np.zeros_like(se)
    posterior = prior + shrink * (theta - prior)
    return {"beta": beta.tolist(), "cov_beta": cov_beta.tolist(), "tau2": float(tau2), "q": q,
            "prior_mean": prior.tolist(), "posterior_mean": posterior.tolist(), "shrinkage": shrink.tolist()}


def predict_prior(fit: dict, x_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Prior mean and variance of theta for unseen circuits with descriptors ``x_new``."""
    x = np.column_stack([np.ones(len(x_new)), np.asarray(x_new, float)])
    beta, cov = np.asarray(fit["beta"]), np.asarray(fit["cov_beta"])
    mean = x @ beta
    variance = fit["tau2"] + np.einsum("ij,jk,ik->i", x, cov, x)
    return mean, variance
