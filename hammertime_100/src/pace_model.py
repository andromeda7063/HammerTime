"""Pace model: decompose sector time into own pace and traffic (GNNv5 audit redesign).

Instead of "delay versus a clean-air median" (mini_sector_v1), sector time
is modelled directly in *relative* units so that effects are fractions of
the sector's typical duration (this removes the scale dependence found in
the audit)::

    y = Duration / ref[r, s] - 1
      = mu[r, s] + u[r, d] + c[r, compound] + b[compound] * tyre_age
        + f * race_progress + sum_k I_k * 1[gap in bin k] + eps

``ref[r, s]`` is the median duration of mini-sector s in race r. The traffic
bins are referenced to "gap >= 3 s" (so I(gap -> inf) = 0 by construction).
The noise is Student-t (nu = 4), fitted by iteratively reweighted least
squares, so outliers are down-weighted instead of clipped. All laps are used,
not only clean ones, which removes the clean-air selection bias and the
median zero-point offset.

Global parameters (tyre slopes, fuel trend, traffic bins) are fitted on
training races. Race-specific effects (mu, u, c) of any race are then
re-estimated by robust backfitting with the global parts held fixed, either
over the whole session (``in_session``, the calibration used by the current
target) or from earlier laps only (``causal``, forecast-valid).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import lsqr

GAP_BINS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)  # last bin [3, inf) is the reference
EXCLUDED_TRACK_STATUS = "2|4|5|6|7"


def gap_bin(gap: np.ndarray) -> np.ndarray:
    """Index of the gap bin (0..len(GAP_BINS)-2) or -1 for the reference / unknown."""
    gap = np.asarray(gap, dtype=float)
    index = np.searchsorted(np.asarray(GAP_BINS), gap, side="right") - 1
    index[~np.isfinite(gap) | (gap >= GAP_BINS[-1]) | (gap < 0)] = -1
    return index


def build_sector_table(labels: pd.DataFrame, raw_laps: pd.DataFrame | None = None,
                       entry_gaps: pd.DataFrame | None = None) -> pd.DataFrame:
    """Join mini-sector labels with lap metadata and the physical gap at sector entry.

    ``entry_gaps`` is a per-frame physical gap table (``target_official.physical_gaps``).
    Without it the race-order outcome-window ``AvgGap`` is used and recorded.
    """
    table = labels[["RaceId", "Driver", "LapNumber", "MiniSector", "Duration", "TimeSec", "AvgGap"]].copy()
    table["Driver"] = table["Driver"].astype(str)
    table["LapNumber"] = pd.to_numeric(table["LapNumber"], errors="coerce")
    if raw_laps is not None and len(raw_laps):
        laps = raw_laps.copy()
        laps["Driver"] = laps["DriverNumber"].astype(str)
        laps["LapNumber"] = pd.to_numeric(laps["LapNumber"], errors="coerce")
        status = laps.get("TrackStatus", pd.Series("1", index=laps.index)).astype(str)
        laps["Excluded"] = (status.str.contains(EXCLUDED_TRACK_STATUS)
                            | laps.get("PitInTime", pd.Series(pd.NaT, index=laps.index)).notna()
                            | laps.get("PitOutTime", pd.Series(pd.NaT, index=laps.index)).notna()
                            | (laps["LapNumber"] <= 1))
        keep = [c for c in ("Driver", "LapNumber", "Compound", "TyreLife", "Stint", "Excluded") if c in laps]
        table = table.merge(laps[keep].drop_duplicates(["Driver", "LapNumber"]),
                            on=["Driver", "LapNumber"], how="left")
    for column, default in (("Compound", "UNKNOWN"), ("TyreLife", np.nan), ("Stint", 1.0), ("Excluded", False)):
        if column not in table:
            table[column] = default
    table["Compound"] = table["Compound"].fillna("UNKNOWN").astype(str).str.upper()
    table["Excluded"] = table["Excluded"].astype("boolean").fillna(False).astype(bool) | (table["LapNumber"] <= 1)
    if entry_gaps is not None and len(entry_gaps):
        gaps = entry_gaps.rename(columns={"gap": "EntryGap"}).copy()
        gaps["Driver"] = gaps["Driver"].astype(str)
        gaps = gaps.sort_values("TimeSec")
        # Carry every entry-state column (Leader, Gap2, ClosingSpeed, DRSActive, ...),
        # not only the gap: the censored model and event causes need the leader.
        carried = [column for column in gaps.columns if column not in ("TimeSec", "Driver")]
        base = table.drop(columns=[c for c in carried if c in table.columns]).reset_index()
        merged = pd.merge_asof(base.sort_values("TimeSec"), gaps, on="TimeSec", by="Driver",
                               direction="backward", tolerance=0.5).set_index("index").sort_index()
        for column in carried:
            table[column] = merged[column].to_numpy()
        table["EntryGap"] = pd.to_numeric(table["EntryGap"], errors="coerce")
        if "Gap2" in table:
            table["Gap2"] = pd.to_numeric(table["Gap2"], errors="coerce").replace([np.inf, -np.inf], 99.0)
        if "Leader" in table:
            table["Leader"] = table["Leader"].where(table["Leader"].notna(), None).astype(object)
        table["GapSource"] = "physical_entry"
    else:
        table["EntryGap"] = pd.to_numeric(table["AvgGap"], errors="coerce")
        table["GapSource"] = "race_order_outcome_window"
    table["EntryGap"] = table["EntryGap"].replace([np.inf, -np.inf], 99.0)
    max_lap = table.groupby("RaceId")["LapNumber"].transform("max")
    table["RaceProgress"] = (table["LapNumber"] / max_lap).astype(float)
    return table


def _student_t_weights(residual: np.ndarray, nu: float) -> tuple[np.ndarray, float]:
    scale = 1.4826 * np.median(np.abs(residual - np.median(residual))) + 1e-9
    return (nu + 1.0) / (nu + (residual / scale) ** 2), float(scale)


def _codes(values) -> tuple[np.ndarray, list]:
    categories, codes = np.unique(np.asarray(values).astype(str), return_inverse=True)
    return codes, list(categories)


@dataclass
class PaceModel:
    """Robust additive pace + traffic model (see module docstring)."""

    nu: float = 4.0
    ridge: float = 1e-3
    iterations: int = 6
    compounds: list = field(default_factory=list)
    tyre_slope: dict = field(default_factory=dict)
    fuel_slope: float = 0.0
    traffic: np.ndarray = field(default_factory=lambda: np.zeros(len(GAP_BINS) - 1))
    scale: float = 0.0
    fitted: bool = False

    # ----- design helpers -----
    @staticmethod
    def relative_time(table: pd.DataFrame, reference: pd.Series | None = None) -> tuple[np.ndarray, np.ndarray]:
        ref = (reference if reference is not None
               else table.groupby(["RaceId", "MiniSector"])["Duration"].transform("median"))
        ref = ref.to_numpy(dtype=float)
        return table["Duration"].to_numpy(dtype=float) / ref - 1.0, ref

    def _global_part(self, table: pd.DataFrame) -> np.ndarray:
        tyre = pd.to_numeric(table["TyreLife"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        slopes = table["Compound"].map(self.tyre_slope).fillna(0.0).to_numpy(dtype=float)
        bins = gap_bin(table["EntryGap"].to_numpy(dtype=float))
        traffic = np.where(bins >= 0, self.traffic[np.clip(bins, 0, None)], 0.0)
        return slopes * tyre + self.fuel_slope * table["RaceProgress"].to_numpy(dtype=float) + traffic

    # ----- fitting -----
    def fit(self, table: pd.DataFrame) -> "PaceModel":
        data = table[~table["Excluded"]].dropna(subset=["Duration", "RaceProgress"]).reset_index(drop=True)
        y, _ = self.relative_time(data)
        ok = np.isfinite(y)
        data, y = data[ok].reset_index(drop=True), y[ok]
        n = len(data)
        blocks, offset = [], 0
        rs_codes, rs_names = _codes(data["RaceId"].astype(str) + "|" + data["MiniSector"].astype(str))
        rd_codes, _ = _codes(data["RaceId"].astype(str) + "|" + data["Driver"])
        rc_codes, _ = _codes(data["RaceId"].astype(str) + "|" + data["Compound"])
        for codes in (rs_codes, rd_codes, rc_codes):
            k = int(codes.max()) + 1
            blocks.append(sparse.csr_matrix((np.ones(n), (np.arange(n), codes)), shape=(n, k)))
            offset += k
        self.compounds = sorted(data["Compound"].unique())
        tyre = pd.to_numeric(data["TyreLife"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        tyre_cols = np.column_stack([tyre * (data["Compound"] == c).to_numpy() for c in self.compounds])
        bins = gap_bin(data["EntryGap"].to_numpy(dtype=float))
        traffic_cols = np.column_stack([(bins == k).astype(float) for k in range(len(GAP_BINS) - 1)])
        dense = np.column_stack([tyre_cols, data["RaceProgress"].to_numpy(dtype=float), traffic_cols])
        design = sparse.hstack(blocks + [sparse.csr_matrix(dense)]).tocsr()
        weights = np.ones(n)
        coefficients = np.zeros(design.shape[1])
        for _ in range(self.iterations):
            root = np.sqrt(weights)
            weighted = sparse.diags(root) @ design
            coefficients = lsqr(weighted, root * y, damp=self.ridge, atol=1e-10, btol=1e-10, iter_lim=5000)[0]
            residual = y - design @ coefficients
            weights, self.scale = _student_t_weights(residual, self.nu)
        dense_coef = coefficients[offset:]
        nc = len(self.compounds)
        self.tyre_slope = {c: float(dense_coef[i]) for i, c in enumerate(self.compounds)}
        self.fuel_slope = float(dense_coef[nc])
        self.traffic = np.asarray(dense_coef[nc + 1:], dtype=float)
        self.fitted = True
        return self

    # ----- race effects and expectations -----
    @staticmethod
    def _robust_backfit(z: np.ndarray, keys: list[np.ndarray], iterations: int = 4) -> np.ndarray:
        """Additive race effects by alternating medians (robust two/three-way fixed effects)."""
        fitted = np.zeros_like(z)
        effects = [np.zeros_like(z) for _ in keys]
        for _ in range(iterations):
            for index, key in enumerate(keys):
                partial = z - (fitted - effects[index])
                medians = pd.Series(partial).groupby(key).transform("median").to_numpy()
                fitted = fitted - effects[index] + medians
                effects[index] = medians
        return fitted

    def expected_clean(self, table: pd.DataFrame, mode: str = "in_session", block_laps: int = 5) -> np.ndarray:
        """Expected sector time (s) with no traffic, for every row (NaN where not estimable)."""
        if not self.fitted:
            raise ValueError("PaceModel must be fitted first.")
        if mode not in ("in_session", "causal"):
            raise ValueError("mode must be 'in_session' or 'causal'.")
        out = np.full(len(table), np.nan)
        traffic_free = self._global_part(table.assign(EntryGap=99.0))
        global_all = self._global_part(table)
        for race_id, race in table.groupby("RaceId", sort=False):
            index = race.index.to_numpy()
            positions = table.index.get_indexer(index)
            usable = ~race["Excluded"].to_numpy()
            laps = race["LapNumber"].to_numpy(dtype=float)
            blocks = ([(np.inf, np.ones(len(race), bool))] if mode == "in_session" else
                      [(start, (laps >= start) & (laps < start + block_laps))
                       for start in range(2, int(np.nanmax(laps)) + 1, block_laps)])
            for start, target_rows in blocks:
                history = usable & (laps < start) if mode == "causal" else usable
                if history.sum() < 20 or not target_rows.any():
                    continue
                hist = race[history]
                ref = hist.groupby("MiniSector")["Duration"].median()
                hist_ref = hist["MiniSector"].map(ref).to_numpy(dtype=float)
                z = hist["Duration"].to_numpy(dtype=float) / hist_ref - 1.0 - global_all[positions[history]]
                keys = [hist["MiniSector"].to_numpy(), hist["Driver"].to_numpy(), hist["Compound"].to_numpy()]
                fitted = self._robust_backfit(z, keys)
                frame = pd.DataFrame({"s": keys[0], "d": keys[1], "c": keys[2], "f": fitted})
                sector_eff = frame.groupby("s")["f"].median()
                residual_d = (frame["f"] - frame["s"].map(sector_eff)).groupby(frame["d"]).median()
                residual_c = (frame["f"] - frame["s"].map(sector_eff) - frame["d"].map(residual_d)).groupby(frame["c"]).median()
                rows = race[target_rows]
                effect = (rows["MiniSector"].map(sector_eff).to_numpy(dtype=float)
                          + rows["Driver"].map(residual_d).fillna(0.0).to_numpy(dtype=float)
                          + rows["Compound"].map(residual_c).fillna(0.0).to_numpy(dtype=float))
                row_ref = rows["MiniSector"].map(ref).to_numpy(dtype=float)
                out[positions[target_rows]] = row_ref * (1.0 + effect + traffic_free[positions[target_rows]])
        return out

    def traffic_curve(self, typical_sector_sec: float | None = None) -> dict:
        """Traffic effect per gap bin, relative and (optionally) in seconds per sector."""
        labels = [f"[{GAP_BINS[k]}, {GAP_BINS[k + 1]})" for k in range(len(GAP_BINS) - 1)]
        curve = {"bins_s": labels, "relative": self.traffic.tolist(), "reference_bin": f">= {GAP_BINS[-1]}"}
        if typical_sector_sec is not None:
            curve["seconds_per_sector"] = (self.traffic * float(typical_sector_sec)).tolist()
        return curve


def bootstrap_traffic_curve(table: pd.DataFrame, races: list[str], draws: int = 30, seed: int = 42,
                            **model_kwargs) -> dict:
    """Race-bootstrap 95% CI of the traffic coefficients."""
    rng = np.random.default_rng(seed)
    estimates = []
    by_race = {race: frame for race, frame in table.groupby("RaceId")}
    for _ in range(draws):
        picks = rng.choice(races, size=len(races), replace=True)
        sample = pd.concat([by_race[race].assign(RaceId=f"{race}#{i}") for i, race in enumerate(picks)],
                           ignore_index=True)
        estimates.append(PaceModel(**model_kwargs).fit(sample).traffic)
    estimates = np.asarray(estimates)
    return {"draws": draws, "low": np.quantile(estimates, 0.025, axis=0).tolist(),
            "high": np.quantile(estimates, 0.975, axis=0).tolist()}


def pace_residual_labels(labels: pd.DataFrame, table: pd.DataFrame, expected: np.ndarray) -> pd.DataFrame:
    """Labels of the review-gated ``pace_residual_v1`` estimand (seconds, traffic + noise)."""
    result = labels.copy().reset_index(drop=True)
    expected = np.asarray(expected, dtype=float)
    keep = np.isfinite(expected) & ~table["Excluded"].to_numpy()
    result["Baseline"] = expected
    result["DeltaT_Sector"] = result["Duration"].to_numpy(dtype=float) - expected
    result["AvgGap"] = table["EntryGap"].to_numpy(dtype=float)
    result["Estimand"] = "pace_residual_v1"
    return result[keep].reset_index(drop=True)
