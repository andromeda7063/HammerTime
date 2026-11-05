"""Contracts for the additive_v5 architecture and Student-t training (fixtures only)."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy import stats
from torch_geometric.data import Data

TEST_DIR = Path(__file__).resolve().parent
SRC_DIR = TEST_DIR.parent / "src"
for path in (SRC_DIR, TEST_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cohort_v4  # noqa: E402
from config_validation import validate_config  # noqa: E402
from context_features import feature_names  # noqa: E402
from model import create_model  # noqa: E402
from test_cohort_v4 import build_fixture  # noqa: E402
from train import masked_student_t_nll, train_model  # noqa: E402

CONFIG = TEST_DIR.parent / "configs" / "train_2023_fastf1_season_gnnv5.yaml"


def v5_config():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config["auxiliary"]["future_speed_enabled"] = False
    config["model"]["predict_future_speed"] = False
    return config


def snapshot(gap_weight=None, nodes=4):
    names = feature_names("circuit_context_v4")
    generator = torch.Generator().manual_seed(7)
    edge = gap_weight is not None
    attr = torch.tensor([[0.5, 0.1, 0.2, 1.0, 0.0, gap_weight if edge else 0.0]])
    return Data(x=torch.randn(nodes, len(names), generator=generator),
                edge_index=torch.tensor([[0], [1]]) if edge else torch.empty((2, 0), dtype=torch.long),
                edge_attr=attr if edge else torch.empty((0, 6)), mask=torch.ones(nodes, dtype=torch.bool),
                aero_raw=torch.tensor([[250.0, 0.02, 0.0]] * nodes), position_coverage=1.0)


class AdditiveModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = create_model(v5_config()).eval()
        with torch.no_grad():
            self.model.interaction_mlp[-1].bias.fill_(1.0)

    def test_interaction_zero_without_leader_and_monotone_in_gap(self):
        with torch.no_grad():
            self.model([snapshot(None)] * 10)
            self.assertEqual(float(self.model.last_components["interaction"].abs().max()), 0.0)
            effects = []
            for gap in (0.2, 0.5, 1.0, 2.0):
                self.model([snapshot(float(np.exp(-gap / 0.5)))] * 10)
                effects.append(float(self.model.last_components["interaction"][0, 1]))
        self.assertTrue(all(a > b for a, b in zip(effects, effects[1:])))
        self.assertTrue(all(value > 0 for value in effects))

    def test_pace_branch_ignores_other_cars(self):
        with torch.no_grad():
            self.model([snapshot(None)] * 10)
            without = self.model.last_components["pace"].clone()
            self.model([snapshot(0.8)] * 10)
            torch.testing.assert_close(self.model.last_components["pace"], without)

    def test_batched_equals_single(self):
        window = [snapshot(0.6)] * 10
        with torch.no_grad():
            batched = self.model([window, window])
            single = self.model(window)
        torch.testing.assert_close(batched[0], single)
        self.assertEqual(tuple(self.model.last_log_scale.shape), (4,))

    def test_student_t_nll_matches_scipy(self):
        preds = torch.tensor([[0.1, 0.0]])
        log_scale = torch.log(torch.tensor([[0.2, 0.3]]))
        targets = torch.tensor([[0.3, -0.1]])
        masks = torch.tensor([[True, True]])
        value = float(masked_student_t_nll(preds, log_scale, targets, masks, 4.0))
        expected = -np.mean([stats.t.logpdf(0.3, 4, 0.1, 0.2), stats.t.logpdf(-0.1, 4, 0.0, 0.3)])
        self.assertAlmostEqual(value, expected, places=5)

    def test_validation_rules(self):
        config = v5_config()
        validate_config(copy.deepcopy(config))
        bad = copy.deepcopy(config)
        bad["model"]["architecture"] = "stgnn"
        with self.assertRaisesRegex(ValueError, "student_t"):
            validate_config(bad)


class AdditiveTrainingTests(unittest.TestCase):
    def test_fixture_training_with_nll_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = v5_config()
            config["graph"]["num_nodes"] = 4
            config["track"]["lap_length_m"] = 1000.0
            config["train"].update({"batch_size": 4, "max_epochs": 2, "grad_accum_steps": 1,
                                    "lr_scheduler": "none",
                                    "checkpoint_path": str(root / "t" / "best.pt"),
                                    "history_path": str(root / "t" / "h.csv")})
            specs, records, paths, labels = build_fixture(root, config)
            cohort_v4.build_compact_cohort_from_tables(specs, records, paths, labels, "f", config,
                                                       root / "cohort", headroom_fraction=0.0)
            cohort = cohort_v4.CompactCohort(root / "cohort")
            train, val, _, _ = cohort_v4.create_compact_dataloaders(cohort, config)
            score, history = train_model(create_model(config), train, val, config, torch.device("cpu"))
            self.assertTrue(np.isfinite(score))
            self.assertIn("val_nll", history[0])
            checkpoint = torch.load(root / "t" / "best.pt", weights_only=False)
            self.assertEqual(checkpoint["selection_metric"], "val_nll")


if __name__ == "__main__":
    unittest.main()
