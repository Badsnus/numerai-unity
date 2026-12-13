"""Offline checks for the public project artifacts."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
METRICS = ["NCORR", "CORR", "IC"]


class ResultsTest(unittest.TestCase):
    def test_weekly_results(self):
        spec = json.loads((RESULTS / "selection.json").read_text())
        self.assertAlmostEqual(sum(spec["weights"].values()), 1)
        self.assertLess(max(spec["validation"]), min(spec["test"]))
        for split, weeks in [("validation", 104), ("test", 35)]:
            df = pd.read_csv(RESULTS / f"{split}_weekly.csv")
            self.assertEqual(sorted(df.date.unique()), spec[split])
            self.assertFalse(df.duplicated(["model", "date"]).any())
            self.assertTrue(df.groupby("model").size().eq(weeks).all())
            self.assertTrue(np.isfinite(df[METRICS]).all().all())
            actual = df.groupby("model")[METRICS].mean()
            expected = pd.read_csv(RESULTS / f"{split}.csv", index_col="model")
            pd.testing.assert_frame_equal(
                actual, expected[METRICS].sort_index(), atol=1e-10
            )
            if split == "validation":
                candidates = actual.loc[actual.index.str.startswith("Ансамбль")]
                self.assertEqual(candidates.NCORR.idxmax(), spec["winner"])

    def test_independent_scoring(self):
        mapping = {
            "base": "Baseline small",
            "stage3": "Этап 3 · веса команды",
            "final": "Ансамбль · остаток 25%",
            "benchmark": "lgbm_jupiter_60",
        }
        actual = pd.read_csv(RESULTS / "diagnostics/components_weekly.csv")
        actual["model"] = actual.model.map(mapping)
        expected = pd.read_csv(RESULTS / "test_weekly.csv")

        def align(df):
            return df.set_index(["date", "model"])[METRICS].sort_index()

        pd.testing.assert_frame_equal(
            align(actual.dropna(subset=["model"])), align(expected), atol=1e-8, rtol=0
        )

    def test_submissions(self):
        for number, count in [(1417, 7016), (1418, 7011), (1419, 7010)]:
            df = pd.read_csv(RESULTS / f"submission_round_{number}.csv")
            self.assertEqual(len(df), count)
            self.assertTrue(
                df.numerai_ticker.notna().all() and df.numerai_ticker.is_unique
            )
            (signal,) = df.drop(columns="numerai_ticker").columns
            self.assertIn(signal, ["signal", "prediction"])
            self.assertTrue(df[signal].between(0, 1).all())
            self.assertGreater(df[signal].nunique(), 1)

    def test_shap(self):
        df = pd.read_csv(RESULTS / "diagnostics/group_effects.csv")
        self.assertEqual(df.loc[df["sample"], "idx"].nunique(), 280)
        grouped = df.groupby(["idx", "model"])
        self.assertTrue(grouped.size().eq(6).all())
        np.testing.assert_allclose(
            grouped.SHAP.sum(), grouped.end.first() - grouped.start.first(), atol=1e-9
        )


class InferenceTest(unittest.TestCase):
    def setUp(self):
        self.live = pd.DataFrame(
            {
                "numerai_ticker": ["A", "B", "C"],
                "feature_country": ["US", "JP", "FR"],
                "date": ["2026-01-02"] * 3,
            }
        )
        self.template = pd.DataFrame({"numerai_ticker": ["C", "A", "B"], "signal": 0.0})
        self.state = {
            "model": {"mapping": {"US": 0}, "ticker": {"A": 1, "C": -1}},
            "weights": {"ticker": 1.0},
        }

    def test_orders_predictions_by_template(self):
        from predict_live import predict_round

        output = predict_round(self.live, self.template, self.state)
        np.testing.assert_allclose(output.signal, [1 / 3, 1, 2 / 3])

    def test_rejects_mixed_dates_and_wrong_tickers(self):
        from predict_live import predict_round

        with self.assertRaises(ValueError):
            predict_round(self.live, self.template.iloc[:2], self.state)
        self.live.loc[1, "date"] = "2026-01-09"
        with self.assertRaises(ValueError):
            predict_round(self.live, self.template, self.state)
