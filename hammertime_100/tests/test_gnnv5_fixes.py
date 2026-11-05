"""Contracts for the GNNv5 audit fixes (synthetic fixtures only)."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cohort_v4  # noqa: E402
from context_features import CONTEXT_V4_FEATURES, add_target_sector_features, feature_names  # noqa: E402
from graph import aero_raw_columns  # noqa: E402
from model import HammerTimeSTGNN  # noqa: E402


def _gat_model(mode):
    torch.manual_seed(0)
    return HammerTimeSTGNN(in_dim=4, hidden_dim=8, gat_heads=2, edge_dim=5, edge_feature_schema="physical_v2",
                           gat_type="gatv2", residual=True, self_loop_mode=mode).eval()


def _window(edge=True):
    generator = torch.Generator().manual_seed(1)
    return [Data(x=torch.randn(3, 4, generator=generator),
                 edge_index=torch.tensor([[0], [1]]) if edge else torch.empty((2, 0), dtype=torch.long),
                 edge_attr=torch.tensor([[0.8, 0.1, 0.2, 1.0, 0.0]]) if edge else torch.empty((0, 5)),
                 mask=torch.ones(3, dtype=torch.bool), position_coverage=1.0) for _ in range(10)]


class SelfLoopModeTests(unittest.TestCase):
    def test_default_is_legacy(self):
        model = HammerTimeSTGNN(in_dim=4, hidden_dim=8, gat_heads=2, edge_dim=5,
                                edge_feature_schema="physical_v2")
        self.assertEqual(model.self_loop_mode, "legacy")
        index, attr = model._ensure_self_loops(3, None, None, "cpu", 1.0)
        self.assertEqual(float(attr[0, 0]), 1.0)

    def test_no_proximity_marks_no_leader(self):
        model = _gat_model("no_proximity")
        _, attr = model._ensure_self_loops(3, None, None, "cpu", 0.7)
        torch.testing.assert_close(attr[:, 0], torch.zeros(3))
        torch.testing.assert_close(attr[:, 3], torch.full((3,), 0.7))
        torch.testing.assert_close(attr[:, 4], torch.zeros(3))

    def test_modes_change_attention_input_and_run(self):
        window = _window()
        legacy, no_proximity, none = (_gat_model(mode) for mode in ("legacy", "no_proximity", "none"))
        no_proximity.load_state_dict(legacy.state_dict())
        none.load_state_dict(legacy.state_dict())
        with torch.no_grad():
            outputs = [model(window) for model in (legacy, no_proximity, none)]
        self.assertFalse(torch.allclose(outputs[0], outputs[1]))
        self.assertTrue(all(torch.isfinite(output).all() for output in outputs))
        index, _ = none._ensure_self_loops(3, window[0].edge_index, window[0].edge_attr, "cpu", 1.0)
        self.assertEqual(index.size(1), 1)

    def test_none_requires_residual(self):
        with self.assertRaisesRegex(ValueError, "residual"):
            HammerTimeSTGNN(in_dim=4, edge_dim=5, edge_feature_schema="physical_v2", self_loop_mode="none")


class TargetSectorFeatureTests(unittest.TestCase):
    def _frame(self):
        rows = []
        for lap in (1, 2):
            for step in range(40):
                distance = step * 25.0
                rows.append({"RaceId": "R", "Driver": "A", "TimeSec": (lap - 1) * 40 * 0.25 + step * 0.25,
                             "LapNumber": lap, "Distance": distance, "Speed": 360.0,
                             "MiniSector": int(distance // 50.0), "lap_length_m": 1000.0,
                             "abs_curvature": 0.02 if int(distance // 50.0) == 5 else 0.0,
                             "IsValid": True, "IsPitLap": False, "IsSafetyCar": False})
        return pd.DataFrame(rows)

    def test_projection_and_causal_references(self):
        result = add_target_sector_features(self._frame(), mini_sectors=20, horizon_sec=1.0)
        # 100 m/s for 1 s projects 100 m (= 2 sectors of 50 m) ahead.
        row = result.iloc[4]  # distance 100 m -> projected 200 m -> sector 4
        expected = 2 * np.pi * (4 + 0.5) / 20
        self.assertAlmostEqual(float(row["TargetSectorSin"]), np.sin(expected), places=5)
        lap1 = result["LapNumber"] == 1
        self.assertTrue((result.loc[lap1 & (result["TimeSec"] < 0.5), "TargetSectorRefAvailable"] == 0).all())
        lap2_sector5 = result[(result["LapNumber"] == 2) & (result["Distance"] == 150.0)]
        self.assertEqual(float(lap2_sector5["TargetSectorRefAvailable"].iloc[0]), 1.0)
        self.assertAlmostEqual(float(lap2_sector5["TargetSectorCurvature"].iloc[0]), 0.02, places=6)

    def test_schema_width_and_aero_column(self):
        names = feature_names("circuit_context_v4")
        self.assertEqual(len(names), 9 + len(CONTEXT_V4_FEATURES))
        self.assertEqual(names[aero_raw_columns(names)[1]], "TargetSectorCurvature")
        self.assertEqual(feature_names("circuit_context_v3")[aero_raw_columns(feature_names("circuit_context_v3"))[1]],
                         "abs_curvature")


class BuildLockTests(unittest.TestCase):
    def test_live_lock_blocks_and_stale_lock_is_cleaned(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "abc"
            lock = cohort_v4.acquire_build_lock(target)
            with self.assertRaises(cohort_v4.CohortBuildInProgress):
                cohort_v4.acquire_build_lock(target)
            lock.unlink()
            stale_staging = Path(temporary) / ".abc.staging-old"
            stale_staging.mkdir()
            lock.write_text(json.dumps({"pid": 2 ** 22 + 12345, "host": os.uname().nodename}), encoding="utf-8")
            new_lock = cohort_v4.acquire_build_lock(target)
            self.assertTrue(new_lock.exists())
            self.assertFalse(stale_staging.exists())
            self.assertEqual(json.loads(new_lock.read_text())["pid"], os.getpid())


if __name__ == "__main__":
    unittest.main()
