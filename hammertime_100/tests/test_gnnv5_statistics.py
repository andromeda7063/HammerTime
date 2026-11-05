"""Contracts for the GNNv5 statistical redesign (synthetic fixtures only; not race data)."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate, stats

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tools", ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import evaluation_protocol as ep  # noqa: E402
from following_regimes import FollowingRegimes  # noqa: E402
from interaction_model import CensoredPaceModel, MonotoneTrafficModel, gap_chain  # noqa: E402
from pace_model import PaceModel, pace_residual_labels  # noqa: E402
from simulate_recovery import recovery_report, simulate_season  # noqa: E402
from speed_deficit import frame_time_loss, speed_deficit_labels  # noqa: E402
from traffic_events import find_events, lap_states, summarize_events  # noqa: E402
from wake_priors import empirical_bayes, predict_prior  # noqa: E402


class PaceAndRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table, cls.truth = simulate_season(races=4, drivers=12, laps=40, seed=3)
        cls.report = recovery_report(cls.table, cls.truth)

    def test_pace_model_recovers_injected_traffic_and_trends(self):
        np.testing.assert_allclose(self.report["pace_traffic_bins"], self.report["true_traffic_bins"], atol=0.004)
        self.assertAlmostEqual(self.report["fuel_slope"], -0.02, delta=0.004)
        for slope in self.report["tyre_slope"].values():
            self.assertAlmostEqual(slope, 0.0008, delta=0.0002)

    def test_event_study_recovers_release_effect(self):
        estimate = self.report["release_event_effect"]
        low, high = estimate["ci95_relative"]
        truth = self.report["release_true_effect"]
        self.assertLess(abs(estimate["mean_relative"] - truth), 0.006)
        self.assertGreater(estimate["events"], 10)
        self.assertLess(low, high)

    def test_expected_clean_has_no_traffic_and_causal_uses_past(self):
        model = PaceModel().fit(self.table)
        clean = self.table["EntryGap"] >= 3
        expected = model.expected_clean(self.table, "in_session")
        residual = self.table["Duration"] - expected
        self.assertLess(abs(float(residual[clean].mean())), 0.005)
        causal = model.expected_clean(self.table, "causal")
        self.assertTrue(np.isnan(causal[self.table["LapNumber"].to_numpy() < 2]).all())
        later = self.table.copy()
        later.loc[later["LapNumber"] >= 30, "Duration"] *= 1.5
        np.testing.assert_allclose(model.expected_clean(later, "causal")[self.table["LapNumber"] < 27],
                                   causal[self.table["LapNumber"] < 27], equal_nan=True)

    def test_pace_residual_labels_schema(self):
        model = PaceModel().fit(self.table)
        labels = self.table.assign(SectorExitTimeSec=0.0, AvgGap=self.table["EntryGap"], Team=None,
                                   Baseline=0.0, DeltaT_Sector=0.0)
        result = pace_residual_labels(labels, self.table, model.expected_clean(self.table))
        self.assertTrue((result["Estimand"] == "pace_residual_v1").all())
        self.assertFalse(result["DeltaT_Sector"].isna().any())


class CensoredAndMonotoneTests(unittest.TestCase):
    def test_censored_model_recovers_parameters(self):
        rng = np.random.default_rng(1)
        n = 8000
        p = rng.normal(0, 0.01, n)
        gap = rng.uniform(0.2, 2.0, n)
        lead = p + rng.normal(0.006, 0.01, n)
        z = np.maximum(p + rng.normal(0, 0.015, n), lead - 0.004) + 0.012 * np.exp(-gap / 0.6) \
            + rng.normal(0, 0.005, n)
        model = CensoredPaceModel(nu=None).fit(z, p, lead, gap)  # Gaussian data -> exact Gaussian likelihood
        self.assertAlmostEqual(model.params["kappa"], 0.004, delta=0.002)
        self.assertAlmostEqual(model.params["wake_a"], 0.012, delta=0.003)
        self.assertAlmostEqual(model.params["sigma_potential"], 0.015, delta=0.002)
        parts = model.decompose(p, lead, gap)
        self.assertTrue((parts["blocking"] >= -1e-12).all() and (parts["aero"] >= 0).all())

    def test_monotone_model_is_non_increasing_in_gap(self):
        rng = np.random.default_rng(2)
        n = 6000
        table = pd.DataFrame({"EntryGap": rng.uniform(0.1, 5, n), "Gap2": rng.uniform(1, 6, n),
                              "ClosingSpeed": rng.normal(0, 2, n), "DRSActive": rng.integers(0, 2, n),
                              "SectorRefSpeed": rng.uniform(2, 6, n), "MiniSector": rng.integers(0, 20, n)})
        residual = 0.03 * np.exp(-table["EntryGap"] / 0.7) + rng.normal(0, 0.02, n)
        model = MonotoneTrafficModel(max_iter=100).fit(table, residual.to_numpy())
        curve = model.curve(table)["relative_effect"]
        self.assertTrue(all(a >= b - 1e-9 for a, b in zip(curve, curve[1:])))
        self.assertGreater(curve[0], curve[-1])

    def test_gap_chain_is_circular(self):
        aligned = pd.DataFrame({"TimeSec": [0.0] * 3, "Driver": ["A", "B", "C"], "Distance": [10.0, 50.0, 990.0],
                                "Speed": [180.0] * 3, "IsValid": True, "IsPitLap": False})
        chain = gap_chain(aligned, 1000.0).set_index("Driver")
        self.assertEqual(chain.loc["A", "Leader"], "B")
        self.assertEqual(chain.loc["C", "Leader"], "A")
        self.assertAlmostEqual(chain.loc["C", "gap"], 20.0 / 50.0)
        self.assertAlmostEqual(chain.loc["C", "Gap2"], 60.0 / 50.0)


class EvaluationProtocolTests(unittest.TestCase):
    def test_folds_never_share_a_race(self):
        races = [f"R{i}" for i in range(22)]
        folds = ep.race_folds(races, 7)
        held = [race for _, test in folds for race in test]
        self.assertEqual(sorted(held), sorted(races))
        for train, test in folds:
            self.assertFalse(set(train) & set(test))

    def test_scores_match_closed_forms(self):
        y, mu, s = np.array([0.3]), np.array([0.1]), np.array([0.2])
        numeric = integrate.quad(lambda x: (stats.norm.cdf(x, 0.1, 0.2) - (x >= 0.3)) ** 2, -5, 5, points=[0.3])[0]
        self.assertAlmostEqual(ep.crps_gaussian(y, mu, s), numeric, places=5)
        numeric_t = integrate.quad(lambda x: (stats.t.cdf(x, 4, 0.1, 0.2) - (x >= 0.3)) ** 2, -60, 60,
                                   points=[0.3], limit=200)[0]
        self.assertAlmostEqual(ep.crps_student_t(y, mu, s, 4.0), numeric_t, places=4)
        self.assertAlmostEqual(ep.student_t_nll(y, mu, s, 4.0), -stats.t.logpdf(0.3, 4, 0.1, 0.2))

    def test_bootstrap_is_seeded_and_conformal_covers(self):
        rng = np.random.default_rng(0)
        records = pd.DataFrame({"RaceId": np.repeat([f"R{i}" for i in range(8)], 400),
                                "Driver": np.tile(np.repeat(["A", "B"], 200), 8),
                                "LapNumber": np.tile(np.arange(200) // 20, 16),
                                "y_true": rng.normal(0, 0.1, 3200)})
        records["y_pred"] = records["y_true"] + rng.normal(0, 0.05, 3200)
        records["gap_sec"] = rng.uniform(0, 5, 3200)
        metric = lambda frame: float(np.mean(np.abs(frame["y_true"] - frame["y_pred"])))  # noqa: E731
        self.assertEqual(ep.race_bootstrap(records, metric, 50, seed=1), ep.race_bootstrap(records, metric, 50, seed=1))
        coverages = []
        for seed in range(30):  # coverage is a guarantee in expectation, so average over draws
            noisy = records.assign(y_pred=records["y_true"] + np.random.default_rng(seed).normal(0, 0.05, 3200))
            coverages.append(ep.race_grouped_conformal(noisy, ["R0", "R1", "R2", "R3"], 0.1, "lap")["test_coverage"])
        self.assertAlmostEqual(float(np.mean(coverages)), 0.9, delta=0.03)
        report = ep.evaluation_report(records, records["y_true"].to_numpy(), ["R0", "R1", "R2", "R3"], draws=30)
        self.assertIn("noise_ceiling_r2", report)
        self.assertIn("lap_level", report)


class NovelComponentTests(unittest.TestCase):
    def test_regime_mixture_recovers_components(self):
        rng = np.random.default_rng(4)
        gap = rng.uniform(0.1, 2.0, 20000)
        constrained = rng.random(20000) < 1 / (1 + np.exp(3 * (gap - 0.8)))
        residual = np.where(constrained, rng.normal(0.05, 0.02, 20000), rng.normal(0.0, 0.01, 20000))
        params = FollowingRegimes().fit(residual, gap).params
        self.assertAlmostEqual(params["mu_constrained"], 0.05, delta=0.005)
        self.assertAlmostEqual(params["mu_managing"], 0.0, delta=0.003)
        self.assertLess(params["logit_gap_slope"], 0)

    def test_empirical_bayes_recovers_slope_and_predicts_prior(self):
        rng = np.random.default_rng(5)
        x = rng.uniform(0, 1, 60)
        se = np.full(60, 0.005)
        theta = 0.01 + 0.03 * x + rng.normal(0, 0.004, 60) + rng.normal(0, 0.005, 60)
        fit = empirical_bayes(theta, se, x)
        self.assertAlmostEqual(fit["beta"][1], 0.03, delta=0.01)
        self.assertGreater(fit["tau2"], 0)
        mean, variance = predict_prior(fit, np.array([0.5]))
        self.assertAlmostEqual(float(mean[0]), 0.025, delta=0.006)
        self.assertGreater(float(variance[0]), fit["tau2"])

    def test_kinematic_integration_constant_deficit(self):
        rows = []
        for lap in range(1, 9):
            for step in range(40):
                speed = 200.0 if lap < 8 else 180.0  # 10% slower on the last lap
                rows.append({"TimeSec": lap * 100 + step * 0.25, "Driver": "1", "LapNumber": lap,
                             "Distance": step * 25.0, "Speed": speed, "MiniSector": step // 2,
                             "IsValid": True, "IsPitLap": False, "IsSafetyCar": False, "DeltaT": 99.0})
        frames = frame_time_loss(pd.DataFrame(rows))
        last = frames[frames["LapNumber"] == 8]
        np.testing.assert_allclose(last["frame_loss"], 0.25 * 0.1, rtol=1e-6)
        labels, report = speed_deficit_labels(pd.DataFrame(rows), "R")
        lap8 = labels[labels["LapNumber"] == 8]
        np.testing.assert_allclose(lap8["DeltaT_Sector"], 2 * 0.25 * 0.1, rtol=1e-6)
        self.assertTrue((labels[labels["LapNumber"].between(3, 7)]["DeltaT_Sector"].abs() < 1e-9).all())

    def test_event_detector_finds_injected_release(self):
        rows = []
        for lap in range(1, 12):
            gap = 0.5 if lap <= 5 else 4.0
            for s in range(20):
                rows.append({"RaceId": "R", "Driver": "A", "LapNumber": lap, "EntryGap": gap, "Excluded": False,
                             "Leader": "B", "Stint": 1.0})
        table = pd.DataFrame(rows)
        pace = np.where(table["LapNumber"] <= 5, 0.02, 0.0)
        events = find_events(lap_states(table, pace), "release")
        self.assertEqual(events["LapNumber"].tolist(), [6])
        self.assertAlmostEqual(float(events["traffic_effect"].iloc[0]), 0.02)
        self.assertEqual(summarize_events(events, draws=20)["events"], 1)



class TrafficStudyTests(unittest.TestCase):
    def test_study_runs_on_simulated_tables(self):
        from traffic_study import study
        table, _ = simulate_season(races=5, drivers=10, laps=30, seed=6)
        table["Leader"] = "0"
        tables = {race: frame.reset_index(drop=True) for race, frame in table.groupby("RaceId")}
        report = study(tables, sorted(tables), bootstrap=3)
        self.assertEqual(len(report["train_races"]), 3)
        self.assertIn("seconds_per_sector", report["pace_traffic_curve"])
        self.assertIn("release_traffic_loss_seconds_per_lap", report["gate_proposals"])
        self.assertGreater(report["pace_traffic_curve"]["relative"][0], report["pace_traffic_curve"]["relative"][-1])



class TrafficStudyRegressionTests(unittest.TestCase):
    """Value checks through the real merge path (the first study run silently lost the leader chain)."""

    def _tables(self):
        from test_cohort_v4 import race_tables
        from pace_model import build_sector_table
        tables = {}
        for index in range(5):
            aligned, labels = race_tables(index, seconds=200.0)
            chain = gap_chain(aligned, 1000.0)
            tables[f"R{index}"] = build_sector_table(labels, None, chain)
        return tables

    def test_sector_table_carries_leader_chain(self):
        table = self._tables()["R0"]
        for column in ("Leader", "Gap2", "ClosingSpeed", "DRSActive", "EntryGap"):
            self.assertIn(column, table)
        self.assertGreater(table["Leader"].notna().mean(), 0.9)
        self.assertTrue(np.isfinite(table["Gap2"]).all())
        self.assertTrue((table["EntryGap"] <= table["Gap2"] + 1e-9).all())

    def test_study_fits_censored_model_and_reports_leader_coverage(self):
        from traffic_study import study
        tables = self._tables()
        report = study(tables, sorted(tables), bootstrap=2)
        self.assertGreater(report["leader_coverage"], 0.9)
        self.assertGreater(report["censored"]["rows"], 0)
        self.assertIsNotNone(report["censored"]["sigma_potential"])

    def test_leader_pit_cause_uses_raw_pit_laps(self):
        rows = []
        for lap in range(1, 12):
            for s in range(20):
                rows.append({"RaceId": "R", "Driver": "A", "LapNumber": lap, "EntryGap": 0.5 if lap <= 5 else 4.0,
                             "Excluded": False, "Leader": "B" if lap <= 5 else "C", "Stint": 1.0})
        table = pd.DataFrame(rows)
        laps = lap_states(table, np.zeros(len(table)))
        self.assertEqual(find_events(laps, "release")["cause"].tolist(), ["leader_changed"])
        pitted = find_events(laps, "release", pit_laps={("R", "B", 6)})
        self.assertEqual(pitted["cause"].tolist(), ["leader_pitted"])

    def test_wake_prior_effect_is_free_of_driver_pace_confounding(self):
        from wake_priors import per_race_effect
        rng = np.random.default_rng(9)
        rows = []
        # Zero true traffic effect; the slow driver is close behind far more often,
        # so a naive close-vs-clean comparison picks up pace, not traffic.
        for driver, (pace, close_share) in {"slow": (0.03, 0.8), "fast": (0.0, 0.2)}.items():
            for lap in range(2, 60):
                gap = 0.5 if rng.random() < close_share else 5.0
                for s in range(20):
                    rows.append({"RaceId": "R", "Driver": driver, "LapNumber": lap, "MiniSector": s,
                                 "Duration": 4.0 * (1 + pace + rng.normal(0, 0.01)), "TimeSec": 0.0,
                                 "EntryGap": gap, "Compound": "SOFT", "TyreLife": 1.0, "Excluded": False,
                                 "RaceProgress": lap / 60})
        table = pd.DataFrame(rows)
        ref = table.groupby(["RaceId", "MiniSector"])["Duration"].transform("median").to_numpy()
        naive = per_race_effect(table, table["Duration"].to_numpy() / ref - 1.0)
        model = PaceModel().fit(table)
        residual = (table["Duration"].to_numpy() - model.expected_clean(table)) / ref
        adjusted = per_race_effect(table, residual)
        self.assertGreater(abs(float(naive["theta"].iloc[0])), 0.012)  # pace confounding in the naive version
        self.assertLess(abs(float(adjusted["theta"].iloc[0])), 0.003)



class StudyFollowUpTests(unittest.TestCase):
    def test_per_cause_cis_and_primary_causal(self):
        rng = np.random.default_rng(11)
        events = pd.DataFrame({"RaceId": np.repeat([f"R{i}" for i in range(6)], 10),
                               "cause": np.tile(["leader_pitted"] * 4 + ["leader_changed"] * 6, 6),
                               "traffic_effect": 0.0})
        events.loc[events["cause"] == "leader_pitted", "traffic_effect"] = rng.normal(0.004, 0.001, 24)
        events.loc[events["cause"] == "leader_changed", "traffic_effect"] = rng.normal(-0.001, 0.001, 36)
        summary = summarize_events(events, lap_time_sec=80.0, draws=200)
        causal = summary["primary_causal"]
        self.assertEqual(causal["n"], 24)
        low, high = causal["ci95_relative"]
        self.assertLess(low, 0.004)
        self.assertGreater(high, 0.004)
        self.assertGreater(low, 0.0)
        self.assertAlmostEqual(causal["mean_seconds_per_lap"], 80 * causal["mean_relative"])
        self.assertIn("ci95_relative", summary["by_cause"]["leader_changed"])

    def test_student_t_censored_model_handles_heavy_tails(self):
        rng = np.random.default_rng(1)
        n = 12000
        p = rng.normal(0, 0.01, n)
        gap = rng.uniform(0.2, 2.0, n)
        lead = p + rng.normal(0.006, 0.01, n)
        z = (np.maximum(p + 0.015 * rng.standard_t(4, n), lead - 0.004) + 0.012 * np.exp(-gap / 0.6)
             + 0.005 * rng.standard_t(4, n))
        params = CensoredPaceModel().fit(z, p, lead, gap).params
        self.assertEqual(params["noise"], "student_t(nu=4)")
        self.assertFalse(params["degenerate"])
        self.assertAlmostEqual(params["sigma_potential"], 0.015, delta=0.003)
        self.assertAlmostEqual(params["wake_a"], 0.012, delta=0.003)
        gaussian = CensoredPaceModel(nu=None).fit(z, p, lead, gap).params
        self.assertGreater(abs(gaussian["sigma_potential"] - 0.015), abs(params["sigma_potential"] - 0.015))

    def test_student_t_expected_max_matches_monte_carlo(self):
        model = CensoredPaceModel()
        model.params = {"sigma_potential": 0.02, "kappa": 0.0, "wake_a": 0.0, "wake_tau_s": 0.5}
        p, lead = np.array([0.0]), np.array([0.01])
        draws = 0.02 * np.random.default_rng(3).standard_t(4, 400000)
        expected = float(np.mean(np.maximum(draws, 0.01)))
        self.assertAlmostEqual(float(model.decompose(p, lead, np.array([0.5]))["blocking"][0]), expected, places=4)

    def test_telemetry_descriptors_and_meta_regression(self):
        from wake_priors import standardized_meta_regression, telemetry_descriptors
        aligned = pd.DataFrame({"Speed": [100.0, 200.0, 300.0, 320.0], "Throttle": [20.0, 99.0, 100.0, 100.0],
                                "DRSActive": [0.0, 0.0, 1.0, 1.0], "IsValid": True, "IsPitLap": False})
        values = telemetry_descriptors(aligned)
        self.assertAlmostEqual(values["full_throttle_share"], 0.75)
        self.assertAlmostEqual(values["slow_corner_share"], 0.25)
        self.assertAlmostEqual(values["drs_open_share"], 0.5)
        rng = np.random.default_rng(12)
        races = [f"R{i}" for i in range(40)]
        descriptors = pd.DataFrame({"slow_corner_share": rng.uniform(0.1, 0.5, 40),
                                    "drs_open_share": rng.uniform(0.05, 0.2, 40)}, index=races)
        theta = 0.005 + 0.04 * descriptors["slow_corner_share"] + rng.normal(0, 0.002, 40)
        effects = pd.DataFrame({"theta": theta, "se": 0.001}, index=races)
        fit = standardized_meta_regression(effects, descriptors, ["slow_corner_share", "drs_open_share"])
        self.assertGreater(fit["coefficients"]["slow_corner_share"]["z"], 5)
        self.assertLess(abs(fit["coefficients"]["drs_open_share"]["z"]), 3)


if __name__ == "__main__":
    unittest.main()
