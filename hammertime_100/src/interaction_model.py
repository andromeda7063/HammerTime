"""Traffic interaction models on top of the pace model (GNNv5 audit redesign).

1. ``gap_chain``: physical leader chain at every frame (gap to the car 1 and
   2 ahead around the circuit, closing speed, DRS), the entry state of a sector.
2. ``MonotoneTrafficModel``: gradient boosting on the pace-model residual with
   monotone constraints (delay non-increasing in gap, non-decreasing in
   closing speed), a strong shape-constrained reference for any neural model.
3. ``CensoredPaceModel`` (novel N1): a follower that cannot pass cannot run
   its potential pace. With relative sector times::

       y* = p + e,                 e ~ N(0, s^2)        (potential, p from the pace model)
       z  = max(y*, L) + w(gap) + m,  m ~ N(0, sm^2)    (observed)
       L  = y_leader - kappa                            (blocking bound)
       w  = a * exp(-gap / tau)                         (aero wake)

   With Gaussian noise the likelihood of z has a closed form (a point mass at
   the bound convolved with measurement noise, plus a truncated-normal
   convolution). Real sector residuals are heavy-tailed, and under the
   Gaussian form the potential-pace scale collapsed to ~0 on the authentic
   season. The default therefore uses the Student-t analogue (same
   structure, t densities and CDFs, nu = 4), which reduces to the exact
   Gaussian form as nu -> inf (``nu=None``). Fitting it separates *blocking
   loss* E[max(y*, L)] - p from *aero loss* w. A fit whose potential-pace
   scale falls below 5% of the measurement scale is flagged ``degenerate``:
   the split is then not identified.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

from pace_model import PaceModel


def gap_chain(aligned: pd.DataFrame, lap_length_m: float) -> pd.DataFrame:
    """Per-frame physical leader chain: Gap1/Gap2 (s), Leader, ClosingSpeed (m/s), DRSActive."""
    columns = ["TimeSec", "Driver", "Distance", "Speed", "IsValid", "IsPitLap"]
    frame = aligned[columns + (["DRSActive"] if "DRSActive" in aligned else [])].copy()
    frame = frame[frame["IsValid"].astype("boolean").fillna(False).astype(bool)
                  & ~frame["IsPitLap"].astype("boolean").fillna(False).astype(bool)]
    frame["Driver"] = frame["Driver"].astype(str)
    frame["pos"] = pd.to_numeric(frame["Distance"], errors="coerce") % float(lap_length_m)
    frame["v"] = pd.to_numeric(frame["Speed"], errors="coerce") / 3.6
    frame = frame.dropna(subset=["pos", "v"]).sort_values(["TimeSec", "pos"], kind="stable").reset_index(drop=True)
    group = frame.groupby("TimeSec", sort=False)
    size = group["pos"].transform("size").to_numpy()
    rank = group.cumcount().to_numpy()
    first_index = np.arange(len(frame)) - rank
    safe = np.maximum(size, 1)
    ahead1 = first_index + (rank + 1) % safe  # circular: the car ahead of the last car is the first
    ahead2 = first_index + (rank + 2) % safe
    pos = frame["pos"].to_numpy()
    v = frame["v"].to_numpy()
    follower_speed = np.maximum(v, 10.0)
    d1 = (pos[ahead1] - pos) % float(lap_length_m)
    d2 = d1 + (pos[ahead2] - pos[ahead1]) % float(lap_length_m)
    valid = size >= 2
    out = pd.DataFrame({
        "TimeSec": frame["TimeSec"].to_numpy(), "Driver": frame["Driver"].to_numpy(),
        "gap": np.where(valid, d1 / follower_speed, np.inf),
        "Gap2": np.where(size >= 3, d2 / follower_speed, np.inf),
        "Leader": np.where(valid, frame["Driver"].to_numpy()[ahead1], None),
        "ClosingSpeed": np.where(valid, v - v[ahead1], 0.0),
        "DRSActive": (frame["DRSActive"].to_numpy(dtype=float) if "DRSActive" in frame else 0.0),
    })
    return out


TRAFFIC_FEATURES = ("EntryGap", "Gap2", "ClosingSpeed", "DRSActive", "SectorRefSpeed", "MiniSector")
MONOTONE = {"EntryGap": -1, "Gap2": -1, "ClosingSpeed": 1}


def traffic_design(table: pd.DataFrame) -> np.ndarray:
    columns = []
    for name in TRAFFIC_FEATURES:
        values = pd.to_numeric(table.get(name, pd.Series(0.0, index=table.index)), errors="coerce")
        if name in ("EntryGap", "Gap2"):
            values = values.clip(upper=5.0).fillna(5.0)
        columns.append(values.fillna(0.0).to_numpy(dtype=float))
    return np.column_stack(columns)


@dataclass
class MonotoneTrafficModel:
    """Shape-constrained boosting on the pace residual (relative units)."""

    max_iter: int = 300
    learning_rate: float = 0.05
    model: object = None

    def fit(self, table: pd.DataFrame, residual_rel: np.ndarray) -> "MonotoneTrafficModel":
        from sklearn.ensemble import HistGradientBoostingRegressor
        ok = np.isfinite(residual_rel)
        constraints = [MONOTONE.get(name, 0) for name in TRAFFIC_FEATURES]
        self.model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=self.max_iter,
                                                   learning_rate=self.learning_rate, monotonic_cst=constraints,
                                                   l2_regularization=1.0, min_samples_leaf=200, random_state=42)
        self.model.fit(traffic_design(table[ok]), residual_rel[ok])
        # Anchor: no traffic => zero effect (subtract the prediction at a clean reference state).
        clean = table[ok].assign(EntryGap=5.0, Gap2=5.0, ClosingSpeed=0.0, DRSActive=0.0)
        self.offset_ = float(np.median(self.model.predict(traffic_design(clean))))
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        return self.model.predict(traffic_design(table)) - self.offset_

    def curve(self, table: pd.DataFrame, gaps=(0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)) -> dict:
        """Partial dependence on EntryGap (median over rows), relative units."""
        values = []
        for gap in gaps:
            values.append(float(np.median(self.predict(table.assign(EntryGap=gap, Gap2=max(gap, 2.0) + 1.0)))))
        return {"gap_s": list(gaps), "relative_effect": values}


@dataclass
class CensoredPaceModel:
    """Blocking (censoring at the leader's pace) plus aero wake, by maximum likelihood."""

    max_gap: float = 2.0
    nu: float | None = 4.0
    scale_floor: float = 1e-4
    params: dict = field(default_factory=dict)

    def _negative_log_likelihood(self, theta, z, p, y_lead, gap):
        kappa, log_a, log_tau, log_s, log_sm = theta
        a, tau = np.exp(log_a), np.exp(log_tau)
        s, sm = self.scale_floor + np.exp(log_s), self.scale_floor + np.exp(log_sm)
        lower = y_lead - np.abs(kappa)
        x = z - a * np.exp(-gap / tau)
        total = np.sqrt(s ** 2 + sm ** 2)
        mu_c = (sm ** 2 * p + s ** 2 * x) / total ** 2
        sigma_c = s * sm / total
        if self.nu is None:
            pdf, cdf = stats.norm.pdf, stats.norm.cdf
        else:
            pdf = lambda value, loc=0.0, scale=1.0: stats.t.pdf(value, self.nu, loc=loc, scale=scale)  # noqa: E731
            cdf = lambda value: stats.t.cdf(value, self.nu)  # noqa: E731
        # Point mass at the bound (blocked), convolved with measurement noise.
        blocked = cdf((lower - p) / s) * pdf(x, loc=lower, scale=sm)
        # Potential pace realized above the bound, convolved with measurement noise.
        free = pdf(x, loc=p, scale=total) * cdf((mu_c - lower) / sigma_c)
        return -float(np.sum(np.log(blocked + free + 1e-300)))

    def fit(self, z: np.ndarray, p: np.ndarray, y_lead: np.ndarray, gap: np.ndarray) -> "CensoredPaceModel":
        ok = np.isfinite(z) & np.isfinite(p) & np.isfinite(y_lead) & np.isfinite(gap) & (gap < self.max_gap)
        z, p, y_lead, gap = z[ok], p[ok], y_lead[ok], gap[ok]
        spread = float(np.std(z - p)) or 0.01
        start = np.array([0.005, np.log(0.005), np.log(0.5), np.log(spread), np.log(spread / 3)])
        result = optimize.minimize(self._negative_log_likelihood, start, args=(z, p, y_lead, gap),
                                   method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-7, "fatol": 1e-7})
        kappa, log_a, log_tau, log_s, log_sm = result.x
        sigma_potential = float(self.scale_floor + np.exp(log_s))
        sigma_measurement = float(self.scale_floor + np.exp(log_sm))
        self.params = {"kappa": float(abs(kappa)), "wake_a": float(np.exp(log_a)), "wake_tau_s": float(np.exp(log_tau)),
                       "sigma_potential": sigma_potential, "sigma_measurement": sigma_measurement,
                       "noise": "gaussian" if self.nu is None else f"student_t(nu={self.nu:g})",
                       # A Student-t scale is not a standard deviation: SD = scale * sqrt(nu / (nu - 2)).
                       "sd_potential": (sigma_potential if self.nu is None or self.nu <= 2
                                        else sigma_potential * float(np.sqrt(self.nu / (self.nu - 2)))),
                       "sd_measurement": (sigma_measurement if self.nu is None or self.nu <= 2
                                          else sigma_measurement * float(np.sqrt(self.nu / (self.nu - 2)))),
                       "degenerate": bool(sigma_potential < 0.05 * sigma_measurement),
                       "rows": int(ok.sum()), "converged": bool(result.success),
                       "negative_log_likelihood": float(result.fun)}
        return self

    def decompose(self, p: np.ndarray, y_lead: np.ndarray, gap: np.ndarray) -> dict:
        """Expected blocking loss E[max(y*, L)] - p and aero loss w (relative units)."""
        s = self.params["sigma_potential"]
        lower = y_lead - self.params["kappa"]
        alpha = (lower - p) / s
        if self.nu is None:
            expected_max = lower * stats.norm.cdf(alpha) + p * stats.norm.sf(alpha) + s * stats.norm.pdf(alpha)
        else:
            # E[max(y*, L)] for y* = p + s*T_nu: L*F(a) + p*(1-F(a)) + s*E[T; T > a],
            # with E[T; T > a] = (nu + a^2) / (nu - 1) * f(a) for nu > 1.
            nu = self.nu
            tail = (nu + alpha ** 2) / (nu - 1) * stats.t.pdf(alpha, nu)
            expected_max = lower * stats.t.cdf(alpha, nu) + p * stats.t.sf(alpha, nu) + s * tail
        blocking = np.where(gap < self.max_gap, expected_max - p, 0.0)
        aero = np.where(gap < self.max_gap, self.params["wake_a"] * np.exp(-gap / self.params["wake_tau_s"]), 0.0)
        return {"blocking": blocking, "aero": aero}


def leader_relative_time(table: pd.DataFrame, relative: np.ndarray) -> np.ndarray:
    """Relative time of the leader's most recent pass of the same sector before the follower entered it."""
    work = table[["RaceId", "Driver", "MiniSector", "TimeSec"]].copy()
    work["rel"] = relative
    work["_row"] = np.arange(len(work))
    queries = work.assign(Driver=table.get("Leader", pd.Series(None, index=table.index)).astype(str))
    queries = queries[queries["Driver"].notna() & (queries["Driver"] != "None")]
    source = work[["RaceId", "Driver", "MiniSector", "TimeSec", "rel"]].rename(columns={"rel": "leader_rel"})
    out = np.full(len(work), np.nan)
    if queries.empty:
        return out
    merged = pd.merge_asof(queries.sort_values("TimeSec"), source.sort_values("TimeSec"), on="TimeSec",
                           by=["RaceId", "Driver", "MiniSector"], direction="backward", tolerance=10.0,
                           allow_exact_matches=False)
    out[merged["_row"].to_numpy()] = merged["leader_rel"].to_numpy(dtype=float)
    return out


def fit_traffic_models(table: pd.DataFrame, train_races: list[str], pace: PaceModel | None = None) -> dict:
    """Fit pace, monotone and censored models on training races and return estimates."""
    train = table[table["RaceId"].isin(train_races)].reset_index(drop=True)
    pace = pace or PaceModel().fit(train)
    expected = pace.expected_clean(train, "in_session")
    ref = train.groupby(["RaceId", "MiniSector"])["Duration"].transform("median").to_numpy(dtype=float)
    relative = train["Duration"].to_numpy(dtype=float) / ref - 1.0
    potential = expected / ref - 1.0
    residual = relative - potential
    monotone = MonotoneTrafficModel().fit(train.assign(SectorRefSpeed=ref), residual)
    y_lead = leader_relative_time(train, relative)
    censored = CensoredPaceModel().fit(relative, potential, y_lead, train["EntryGap"].to_numpy(dtype=float))
    return {"pace": pace, "monotone": monotone, "censored": censored,
            "pace_traffic_curve": pace.traffic_curve(float(np.median(train["Duration"]))),
            "monotone_curve": monotone.curve(train.assign(SectorRefSpeed=ref)),
            "censored_params": censored.params}
