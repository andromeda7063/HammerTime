"""Cohort builds with the review-gated GNNv5 estimands (synthetic fixtures only)."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TEST_DIR = Path(__file__).resolve().parent
SRC_DIR = TEST_DIR.parent / "src"
for path in (SRC_DIR, TEST_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cohort_v4  # noqa: E402
from config_validation import validate_config  # noqa: E402
from test_cohort_v4 import LAP, fixture_config, race_tables  # noqa: E402
from test_target_official import fixture_raw_laps  # noqa: E402


def build_inputs(root: Path):
    specs, records, paths, labels = [], [], [], []
    raw = root / "raw"
    for index in range(3):
        aligned, label_table = race_tables(index, seconds=200.0)
        path = root / f"aligned_{index}.parquet"
        aligned.to_parquet(path, index=False)
        (raw / f"R{index}").mkdir(parents=True)
        fixture_raw_laps(index).to_parquet(raw / f"R{index}" / "raw_laps.parquet")
        # Durations consistent with the label times so the pace model has something to fit.
        label_table["Duration"] = 1.0 + 0.02 * np.random.default_rng(index).standard_normal(len(label_table))
        specs.append({"race_id": f"R{index}", "circuit_id": f"c{index}", "lap_length_m": LAP,
                      "year": 2023, "gp": f"G{index}", "session_type": "R"})
        records.append({"race_id": f"R{index}"})
        paths.append(path)
        labels.append(label_table)
    return specs, records, paths, labels, raw


class EstimandCohortTests(unittest.TestCase):
    def _build(self, definition, raw_needed):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            specs, records, paths, labels, raw = build_inputs(root)
            config = fixture_config()
            config["target"]["definition"] = definition
            validate_config(copy.deepcopy(config))
            if raw_needed:
                with self.assertRaisesRegex(ValueError, "raw-sessions-dir"):
                    cohort_v4.build_compact_cohort_from_tables(specs, records, paths, labels, "f", config,
                                                               root / "x", headroom_fraction=0.0)
            manifest = cohort_v4.build_compact_cohort_from_tables(
                specs, records, paths, labels, "f", config, root / "cohort",
                raw_sessions_dir=raw if raw_needed else None, headroom_fraction=0.0)
            cohort = cohort_v4.CompactCohort(root / "cohort")
            train, _, test, _ = cohort_v4.create_compact_dataloaders(cohort, config)
            batch = next(iter(train))
            self.assertTrue(np.isfinite(batch[1][batch[2]].numpy()).all())
            return manifest

    def test_pace_residual_cohort_fits_on_training_races_only(self):
        manifest = self._build("pace_residual_v1", raw_needed=True)
        self.assertEqual(manifest["estimand"], "pace_residual_v1")
        self.assertEqual(manifest["pace_model"]["train_races"], manifest["split"]["train"])
        self.assertTrue(all(race["target"]["estimand"] == "pace_residual_v1" for race in manifest["races"]))

    def test_speed_deficit_cohort(self):
        manifest = self._build("speed_deficit_v1", raw_needed=False)
        self.assertEqual(manifest["estimand"], "speed_deficit_v1")
        self.assertGreater(sum(race["target"]["labels"] for race in manifest["races"]), 0)


if __name__ == "__main__":
    unittest.main()
