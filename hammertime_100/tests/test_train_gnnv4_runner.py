"""End-to-end runner contract on synthetic fixtures (no real data, no network)."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

HERE = Path(__file__).resolve().parents[1]
for path in (HERE, HERE / "src", Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cohort_v4  # noqa: E402
import train_gnnv4  # noqa: E402
from test_cohort_v4 import build_fixture, fixture_config  # noqa: E402


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = fixture_config(train_stride=2)
        self.config["train"]["max_epochs"] = 1
        self.config_path = self.root / "config.yaml"
        self.config_path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        self.fixture = build_fixture(self.root, self.config)
        self.source = self.root / "race_cache"
        self.source.mkdir()
        manifest = self.source / "normalized_source_manifest.json"
        manifest.write_text(json.dumps({"fixture": True}), encoding="utf-8")
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        (self.source / "normalized_source_manifest.json.sha256").write_text(f"{digest}  x\n", encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    def _argv(self, output, *extra):
        return ["--normalized-source", str(self.source), "--config", str(self.config_path),
                "--output", str(output), "--cohort-root", str(self.root / "cohorts"),
                "--threads", "1", "--log-every-batches", "1", *extra]

    def _source(self, *_args, **_kwargs):
        specs, records, paths, labels = self.fixture
        return specs, records, paths, labels, "fixture-hash"

    def test_preflight_builds_nothing(self):
        with patch.object(cohort_v4, "_read_source", self._source):
            code = train_gnnv4.main(self._argv(self.root / "pre", "--preflight-only", "--device", "cpu"))
        self.assertEqual(code, 0)
        self.assertFalse((self.root / "cohorts").exists())
        self.assertFalse((self.root / "pre").exists())

    def test_full_fixture_run_with_cuda_fallback_then_cohort_reuse(self):
        with patch.object(cohort_v4, "_read_source", self._source), \
                patch.object(torch.cuda, "is_available", return_value=False):
            code = train_gnnv4.main(self._argv(self.root / "run1", "--device", "cuda"))
        self.assertEqual(code, 0)
        report = json.loads((self.root / "run1" / "test_metrics.json").read_text(encoding="utf-8"))
        self.assertIn("r2_score", report["metrics"])
        self.assertEqual(report["device"], "cpu")
        self.assertIn("dense_test_stride1", report["supplementary"])
        protocol = report["supplementary"]["evaluation_protocol"]
        self.assertIn("ci95", protocol["r2"])
        self.assertIn("conformal_lap_90_calibrated_on_validation", protocol)
        self.assertIn("corner_loss_a", report["aero_coefficients"])
        cohorts = list((self.root / "cohorts").iterdir())
        self.assertEqual(len(cohorts), 1)
        # Second run reuses the fingerprinted cohort (the source is never read again).
        with patch.object(cohort_v4, "_read_source", side_effect=AssertionError("rebuilt")):
            code = train_gnnv4.main(self._argv(self.root / "run2", "--device", "cpu", "--skip-dense-test"))
        self.assertEqual(code, 0)
        self.assertEqual(len(list((self.root / "cohorts").iterdir())), 1)

    def test_gnnv5_additive_config_runs_end_to_end(self):
        config = yaml.safe_load((HERE / "configs" / "train_2023_fastf1_season_gnnv5.yaml").read_text())
        for key in ("graph", "track"):
            config[key].update({k: v for k, v in self.config[key].items() if k in ("num_nodes", "lap_length_m")})
        config["auxiliary"]["future_speed_enabled"] = False
        config["model"]["predict_future_speed"] = False
        config["train"].update({"batch_size": 4, "max_epochs": 1, "grad_accum_steps": 1, "lr_scheduler": "none"})
        path = self.root / "v5.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        argv = self._argv(self.root / "v5run", "--device", "cpu", "--skip-dense-test")
        argv[argv.index("--config") + 1] = str(path)
        with patch.object(cohort_v4, "_read_source", self._source):
            self.assertEqual(train_gnnv4.main(argv), 0)
        report = json.loads((self.root / "v5run" / "test_metrics.json").read_text(encoding="utf-8"))
        self.assertIn("additive_components_note", report["supplementary"])

    def test_existing_output_requires_resume(self):
        (self.root / "taken").mkdir()
        self.assertEqual(train_gnnv4.main(self._argv(self.root / "taken", "--device", "cpu")), 2)

    def test_training_memory_preflight_failure_returns_3(self):
        with patch.object(cohort_v4, "_read_source", self._source), \
                patch.object(cohort_v4, "estimate_training_bytes", return_value=10 ** 15):
            code = train_gnnv4.main(self._argv(self.root / "mem", "--device", "cpu"))
        self.assertEqual(code, 3)


class OfficialRunnerTests(unittest.TestCase):
    def setUp(self):
        from test_cohort_v4 import LAP, race_tables
        from test_target_official import fixture_raw_laps
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        config = fixture_config(train_stride=2)
        config["train"]["max_epochs"] = 1
        config["target"]["definition"] = "official_sector_v1"
        config["target"]["official"] = {"clean_gap_sec": 0.0, "min_clean_laps": 2,
                                        "reference": "in_sample", "sectors_per_lap": 3}
        self.config_path = self.root / "config.yaml"
        self.config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        self.raw = self.root / "raw"
        specs, records, paths, labels = [], [], [], []
        for index in range(3):
            aligned, label_table = race_tables(index, seconds=200.0)
            path = self.root / f"aligned_{index}.parquet"
            aligned.to_parquet(path, index=False)
            (self.raw / f"R{index}").mkdir(parents=True)
            fixture_raw_laps(index).to_parquet(self.raw / f"R{index}" / "raw_laps.parquet")
            specs.append({"race_id": f"R{index}", "circuit_id": f"c{index}", "lap_length_m": LAP,
                          "year": 2023, "gp": f"G{index}", "session_type": "R"})
            records.append({"race_id": f"R{index}"})
            paths.append(path)
            labels.append(label_table)
        self.fixture = (specs, records, paths, labels)
        self.source = self.root / "race_cache"
        self.source.mkdir()
        manifest = self.source / "normalized_source_manifest.json"
        manifest.write_text(json.dumps({"fixture": "official"}), encoding="utf-8")
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        (self.source / "normalized_source_manifest.json.sha256").write_text(f"{digest}  x\n", encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    def _source(self, *_args, **_kwargs):
        return (*self.fixture, "fixture-hash")

    def _argv(self, output, *extra):
        return ["--normalized-source", str(self.source), "--config", str(self.config_path),
                "--output", str(output), "--cohort-root", str(self.root / "cohorts"),
                "--threads", "1", "--log-every-batches", "1", "--device", "cpu", *extra]

    def test_missing_raw_sessions_is_rejected(self):
        self.assertEqual(train_gnnv4.main(self._argv(self.root / "run", "--preflight-only")), 2)

    def test_official_run_reports_estimand_and_three_sector_laps(self):
        with patch.object(cohort_v4, "_read_source", self._source):
            code = train_gnnv4.main(self._argv(self.root / "run", "--raw-sessions-dir", str(self.raw)))
        self.assertEqual(code, 0)
        report = json.loads((self.root / "run" / "test_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["estimand"], "official_sector_v1")
        self.assertEqual(report["sectors_per_lap_for_lap_tests"], 3)
        self.assertIn("only after review", report["target_definition"])


if __name__ == "__main__":
    unittest.main()
