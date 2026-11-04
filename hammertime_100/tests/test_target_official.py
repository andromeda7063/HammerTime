"""Contracts for the opt-in official-sector estimand (synthetic fixtures only)."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
TEST_DIR = Path(__file__).resolve().parent
for path in (SRC_DIR, TEST_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cohort_v4  # noqa: E402
from config_validation import validate_config  # noqa: E402
from target_official import (  # noqa: E402
    ESTIMAND, build_official_sector_targets, official_sector_residuals, official_sector_table,
    physical_gaps, target_definition,
)
from test_cohort_v4 import DRIVERS, LAP, build_fixture, fixture_config, race_tables  # noqa: E402

OFFICIAL_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "train_2023_fastf1_season_gnnv4_official.yaml"
SPEED = 50.0  # m/s
TRACK = 1500.0  # 30 s lap, three 10 s sectors


def synthetic_aligned(laps=8):
    """A leads, B sits 20 m (0.4 s) behind A, C runs 700 m behind (clean)."""
    rows = []
    for t in np.arange(0.0, laps * TRACK / SPEED, 0.25):
        for driver, offset in (("1", 0.0), ("11", -20.0), ("16", -700.0)):
            progress = SPEED * t + offset
            rows.append({"TimeSec": float(t), "Driver": driver, "Distance": progress % TRACK,
                         "Speed": SPEED * 3.6, "IsValid": True, "IsPitLap": False})
    return pd.DataFrame(rows)


def synthetic_raw_laps(laps=8, spike=None, overrides=None):
    rows = []
    for driver in ("1", "11", "16"):
        start = 0.0
        for lap in range(1, laps + 1):
            sectors = [10.0 + 0.01 * lap, 10.0 + 0.01 * lap, 10.0 + 0.01 * lap]
            if spike and spike[:2] == (driver, lap):
                sectors[spike[2] - 1] += spike[3]
            s1, s2 = start + sectors[0], start + sectors[0] + sectors[1]
            end = s2 + sectors[2]
            rows.append({"DriverNumber": driver, "Driver": f"D{driver}", "LapNumber": float(lap),
                         "Stint": 1.0, "TyreLife": float(lap), "Team": f"T{driver}",
                         "LapStartTime": pd.to_timedelta(start, unit="s"),
                         "Sector1SessionTime": pd.to_timedelta(s1, unit="s"),
                         "Sector2SessionTime": pd.to_timedelta(s2, unit="s"),
                         "Sector3SessionTime": pd.to_timedelta(end, unit="s"),
                         "Sector1Time": pd.to_timedelta(sectors[0], unit="s"),
                         "Sector2Time": pd.to_timedelta(sectors[1], unit="s"),
                         "Sector3Time": pd.to_timedelta(sectors[2], unit="s"),
                         "TrackStatus": "1", "PitInTime": pd.NaT, "PitOutTime": pd.NaT,
                         "Deleted": False, "IsAccurate": True})
            start = end
    frame = pd.DataFrame(rows)
    for (driver, lap), values in (overrides or {}).items():
        mask = (frame["DriverNumber"] == driver) & (frame["LapNumber"] == lap)
        for key, value in values.items():
            frame.loc[mask, key] = value
    return frame


def official_config(race_id="R0", **official):
    config = yaml.safe_load(OFFICIAL_CONFIG.read_text(encoding="utf-8"))
    config["session"]["race_id"] = race_id
    config["track"]["lap_length_m"] = TRACK
    config["target"]["official"].update(official)
    return config


class OfficialTableTests(unittest.TestCase):
    def test_timing_loop_durations_and_windows(self):
        table = official_sector_table(synthetic_raw_laps(), physical_gaps(synthetic_aligned(), TRACK), "R0")
        lap3 = table[(table["Driver"] == "1") & (table["LapNumber"] == 3)].sort_values("Sector")
        np.testing.assert_allclose(lap3["Duration"], [10.03, 10.03, 10.03])
        np.testing.assert_allclose((lap3["End"] - lap3["Start"]).to_numpy(), [10.03, 10.03, 10.03])

    def test_min_gap_uses_circular_physical_order(self):
        table = official_sector_table(synthetic_raw_laps(), physical_gaps(synthetic_aligned(), TRACK), "R0")
        by_driver = table.groupby("Driver")["MinGap"].median()
        self.assertAlmostEqual(by_driver["11"], 0.4, places=2)   # 20 m behind at 50 m/s
        self.assertAlmostEqual(by_driver["1"], 16.0, places=1)   # C is 800 m ahead around the lap
        self.assertGreater(by_driver["16"], 2.5)

    def test_every_exclusion_rule(self):
        overrides = {("1", 3): {"TrackStatus": "12"}, ("1", 4): {"PitInTime": pd.to_timedelta(1, unit="s")},
                     ("1", 5): {"Deleted": True}, ("1", 6): {"IsAccurate": False},
                     ("16", 3): {"TrackStatus": "4"}, ("16", 4): {"PitOutTime": pd.to_timedelta(1, unit="s")}}
        table = official_sector_table(synthetic_raw_laps(overrides=overrides),
                                      physical_gaps(synthetic_aligned(), TRACK), "R0")
        excluded = table[table["Excluded"]].groupby("Driver")["LapNumber"].unique()
        self.assertEqual(sorted(excluded["1"]), [1, 3, 4, 5, 6])
        self.assertEqual(sorted(excluded["16"]), [1, 3, 4])

    def test_in_sample_residual_recovers_spike(self):
        raw = synthetic_raw_laps(spike=("1", 5, 2, 0.6))
        table = official_sector_residuals(
            official_sector_table(raw, physical_gaps(synthetic_aligned(), TRACK), "R0"), min_clean=4)
        spike = table[(table["Driver"] == "1") & (table["LapNumber"] == 5) & (table["Sector"] == 2)]
        other = table[(table["Driver"] == "1") & (table["LapNumber"] == 6) & (table["Sector"] == 2)]
        self.assertGreater(float(spike["ResidualInSample"].iloc[0]), 0.4)
        self.assertLess(abs(float(other["ResidualInSample"].iloc[0])), 0.15)
        # B is never in clean air, so no stint fit exists for it.
        self.assertTrue(table[table["Driver"] == "11"]["ResidualInSample"].isna().all())

    def test_causal_residual_ignores_later_laps(self):
        gaps = physical_gaps(synthetic_aligned(), TRACK)
        base = official_sector_residuals(official_sector_table(synthetic_raw_laps(), gaps, "R0"), min_clean=3)
        later = synthetic_raw_laps(overrides={("1", 8): {"Sector1Time": pd.to_timedelta(13.0, unit="s")}})
        changed = official_sector_residuals(official_sector_table(later, gaps, "R0"), min_clean=3)
        mask = (base["Driver"] == "1") & (base["LapNumber"] < 8) & (base["Sector"] == 1)
        np.testing.assert_allclose(base.loc[mask, "ResidualCausal"].to_numpy(dtype=float),
                                   changed.loc[mask, "ResidualCausal"].to_numpy(dtype=float), equal_nan=True)
        self.assertTrue(base.loc[mask & (base["LapNumber"] <= 4), "ResidualCausal"].isna().all())


class BuilderTests(unittest.TestCase):
    def test_schema_clip_and_report(self):
        raw = synthetic_raw_laps(spike=("1", 5, 2, 30.0))
        labels, report = build_official_sector_targets(synthetic_aligned(), raw, official_config())
        required = {"Driver", "TimeSec", "SectorExitTimeSec", "LapNumber", "MiniSector", "Duration",
                    "Baseline", "DeltaT_Sector", "AvgGap", "EntryGap", "Team", "RaceId", "Estimand"}
        self.assertTrue(required.issubset(labels.columns))
        self.assertTrue(set(labels["MiniSector"]).issubset({0, 1, 2}))
        self.assertLessEqual(labels["DeltaT_Sector"].max(), 10.0)
        self.assertTrue((labels["Estimand"] == ESTIMAND).all())
        self.assertNotIn(1, set(labels["LapNumber"]))
        self.assertEqual(report["labels"], len(labels))
        self.assertGreater(report["sectors_without_fit"], 0)
        # The residual is clipped with the existing target.clip_delta_sec at both ends.
        np.testing.assert_allclose(labels["DeltaT_Sector"],
                                   (labels["Duration"] - labels["Baseline"]).clip(-2.0, 10.0))

    def test_default_definition_and_validation(self):
        self.assertEqual(target_definition({}), "mini_sector_v1")
        base = yaml.safe_load((OFFICIAL_CONFIG.parent / "train_2023_fastf1_season_gnnv4.yaml").read_text())
        validate_config(base)
        config = official_config()
        validate_config(copy.deepcopy(config))
        bad = copy.deepcopy(config)
        bad["review_flags"]["rescale_lap_distance"] = True
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            validate_config(bad)
        bad = copy.deepcopy(config)
        bad["target"]["official"]["reference"] = "future"
        with self.assertRaisesRegex(ValueError, "reference"):
            validate_config(bad)
        bad = copy.deepcopy(config)
        bad["target"]["definition"] = "unknown"
        with self.assertRaisesRegex(ValueError, "target.definition"):
            validate_config(bad)


def fixture_raw_laps(race_index, seconds=200.0):
    """raw_laps consistent with test_cohort_v4.race_tables timing."""
    rows = []
    for car, driver in enumerate(DRIVERS):
        speed = 48.0 + 2.0 * car
        offset = 30.0 * car
        lap = 1
        while True:
            start = ((lap - 1) * LAP - offset) / speed
            end = (lap * LAP - offset) / speed
            if end > seconds - 0.5:
                break
            if start >= 0:
                bounds = [start + (end - start) * k / 3 for k in range(4)]
                rows.append({"DriverNumber": driver, "LapNumber": float(lap), "Stint": 1.0,
                             "TyreLife": float(lap), "Team": f"T{car}",
                             "LapStartTime": pd.to_timedelta(bounds[0], unit="s"),
                             **{f"Sector{k}SessionTime": pd.to_timedelta(bounds[k], unit="s") for k in (1, 2, 3)},
                             **{f"Sector{k}Time": pd.to_timedelta(bounds[k] - bounds[k - 1], unit="s")
                                for k in (1, 2, 3)},
                             "TrackStatus": "1", "PitInTime": pd.NaT, "PitOutTime": pd.NaT,
                             "Deleted": False, "IsAccurate": True})
            lap += 1
    return pd.DataFrame(rows)


class OfficialCohortTests(unittest.TestCase):
    def test_cohort_build_with_official_estimand(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = fixture_config()
            config["target"]["definition"] = ESTIMAND
            config["target"]["official"] = {"clean_gap_sec": 0.0, "min_clean_laps": 2,
                                            "reference": "in_sample", "sectors_per_lap": 3}
            specs, records, paths, labels = [], [], [], []
            raw_root = root / "raw"
            for index in range(3):
                aligned, label_table = race_tables(index, seconds=200.0)
                path = root / f"aligned_{index}.parquet"
                aligned.to_parquet(path, index=False)
                (raw_root / f"R{index}").mkdir(parents=True)
                fixture_raw_laps(index).to_parquet(raw_root / f"R{index}" / "raw_laps.parquet")
                specs.append({"race_id": f"R{index}", "circuit_id": f"c{index}", "lap_length_m": LAP,
                              "year": 2023, "gp": f"G{index}", "session_type": "R"})
                records.append({"race_id": f"R{index}"})
                paths.append(path)
                labels.append(label_table)
            with self.assertRaisesRegex(ValueError, "raw-sessions-dir"):
                cohort_v4.build_compact_cohort_from_tables(specs, records, paths, labels, "fixture", config,
                                                           root / "nope", headroom_fraction=0.0)
            manifest = cohort_v4.build_compact_cohort_from_tables(
                specs, records, paths, labels, "fixture", config, root / "cohort",
                raw_sessions_dir=raw_root, headroom_fraction=0.0)
            self.assertEqual(manifest["estimand"], ESTIMAND)
            self.assertTrue(all(race["target"]["estimand"] == ESTIMAND for race in manifest["races"]))
            self.assertGreater(sum(race["target"]["labels"] for race in manifest["races"]), 0)
            cohort = cohort_v4.CompactCohort(root / "cohort")
            train, val, test, _ = cohort_v4.create_compact_dataloaders(cohort, config)
            sectors = {float(value) for index in range(len(test.dataset))
                       for value in test.dataset.samples[index]["mini_sector"] if np.isfinite(value)}
            self.assertTrue(sectors.issubset({0.0, 1.0, 2.0}))


if __name__ == "__main__":
    unittest.main()
