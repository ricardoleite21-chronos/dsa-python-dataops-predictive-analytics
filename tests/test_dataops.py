import hashlib
import json
import os
import sqlite3
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from dataops.classify import evaluate, threshold_f2
from dataops.dataset import (
    FEATURES,
    OUTCOME,
    TARGET,
    generate,
    temporal_split,
    validate,
)
from dataops.forecast import errors
from dataops.rl import assess, train, transition

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("DATAOPS_OUTPUT", ROOT / "examples/run"))


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate(180, 2023)

    def test_deterministic(self):
        pd.testing.assert_frame_equal(self.df, generate(180, 2023))

    def test_count(self):
        self.assertEqual(len(self.df), 180 * 18)

    def test_validate(self):
        validate(self.df)

    def test_bad_id(self):
        bad = self.df.copy()
        bad.loc[1, "run_id"] = bad.loc[0, "run_id"]
        with self.assertRaises(ValueError):
            validate(bad)

    def test_wrong_label(self):
        bad = self.df.copy()
        bad.loc[0, TARGET] = 1 - bad.loc[0, TARGET]
        with self.assertRaises(ValueError):
            validate(bad)

    def test_null(self):
        bad = self.df.copy()
        bad.loc[0, "family"] = None
        with self.assertRaises(ValueError):
            validate(bad)

    def test_nonfinite(self):
        bad = self.df.copy()
        bad.loc[0, "cluster_load"] = np.inf
        with self.assertRaises(ValueError):
            validate(bad)

    def test_temporal_order(self):
        a, b, c = temporal_split(self.df)
        self.assertLess(a.started_at.max(), b.started_at.min())
        self.assertLess(b.started_at.max(), c.started_at.min())

    def test_split_reconciliation(self):
        self.assertEqual(sum(map(len, temporal_split(self.df))), len(self.df))

    def test_no_outcome_features(self):
        self.assertFalse(set(FEATURES) & set(OUTCOME))
        self.assertNotIn("run_id", FEATURES)

    def test_days_guard(self):
        with self.assertRaises(ValueError):
            generate(10)


class TestMetrics(unittest.TestCase):
    def test_classification_perfect(self):
        result = evaluate(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.1, 0.9]), 0.5)
        self.assertEqual(result["f1"], 1.0)
        self.assertEqual(result["confusion_matrix"], [[2, 0], [0, 2]])

    def test_threshold_range(self):
        self.assertTrue(
            0.1
            <= threshold_f2(np.array([0, 1, 1, 0]), np.array([0.2, 0.7, 0.8, 0.1]))
            <= 0.91
        )

    def test_forecast_errors(self):
        self.assertEqual(errors([10, 20], [10, 20])["mae_minutes"], 0.0)
        self.assertEqual(errors([10, 20], [8, 24])["mae_minutes"], 3.0)

    def test_rl_deterministic(self):
        np.testing.assert_array_equal(train(3, 1000), train(3, 1000))

    def test_rl_transition(self):
        rng = np.random.default_rng(4)
        for s in range(4):
            for a in range(2):
                nxt, reward, breach = transition(s, a, rng)
                self.assertIn(nxt, range(4))
                self.assertIn(breach, [0, 1])
                self.assertLessEqual(reward, 0.0)

    def test_rl_eval_rate(self):
        r = assess(lambda s: 0, 2024, 10, 20)
        self.assertEqual(r["priority_rate"], 0.0)
        self.assertTrue(0 <= r["breach_rate"] <= 1)


class TestArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = json.loads((OUT / "metrics.json").read_text())
        cls.df = pd.read_csv(OUT / "pipeline_runs.csv")
        cls.pred = pd.read_csv(OUT / "test_predictions.csv")

    def test_real_data(self):
        validate(self.df)
        self.assertEqual(self.m["analysis"]["rows"], len(self.df))
        self.assertTrue(self.m["synthetic"])

    def test_hash(self):
        self.assertEqual(
            hashlib.sha256((OUT / "pipeline_runs.csv").read_bytes()).hexdigest(),
            self.m["dataset_sha256"],
        )

    def test_split_count(self):
        self.assertEqual(
            sum(x["rows"] for x in self.m["classification"]["splits"].values()),
            len(self.df),
        )

    def test_selected_by_validation(self):
        c = self.m["classification"]
        candidates = {
            name: v for name, v in c["models"].items() if name != "Prevalence baseline"
        }
        self.assertEqual(
            c["selected"],
            max(
                candidates,
                key=lambda n: candidates[n]["validation"]["average_precision"],
            ),
        )

    def test_threshold_locked(self):
        for v in self.m["classification"]["models"].values():
            self.assertEqual(v["test"]["threshold"], v["validation"]["threshold"])

    def test_priority_policy(self):
        p = self.m["classification"]["priority_policy"]
        self.assertEqual(p["test"]["threshold"], p["validation"]["threshold"])
        self.assertEqual(int(self.pred.priority.sum()), p["test"]["alerts"])
        self.assertTrue(
            (
                (self.pred.risk_probability >= p["test"]["threshold"]).astype(int)
                == self.pred.priority
            ).all()
        )

    def test_prediction_ids_disjoint(self):
        _, _, test = temporal_split(self.df)
        self.assertSetEqual(set(test.run_id), set(self.pred.run_id))

    def test_probabilities(self):
        self.assertTrue(self.pred.risk_probability.between(0, 1).all())

    def test_prediction_reproduction(self):
        c = self.m["classification"]
        selected = c["models"][c["selected"]]["test"]
        result = evaluate(
            self.pred[TARGET].to_numpy(),
            self.pred.risk_probability.to_numpy(),
            selected["threshold"],
        )
        self.assertAlmostEqual(
            result["average_precision"], selected["average_precision"], places=6
        )
        self.assertEqual(result["confusion_matrix"], selected["confusion_matrix"])

    def test_sql_reconciliation(self):
        with sqlite3.connect(OUT / "analytics.sqlite") as db:
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            count, breaches = db.execute(
                "SELECT COUNT(*),SUM(sla_breach) FROM pipeline_runs"
            ).fetchone()
        self.assertEqual(count, len(self.df))
        self.assertEqual(breaches, int(self.df.sla_breach.sum()))

    def test_forecast_holdout(self):
        f = pd.read_csv(OUT / "forecast_holdout.csv")
        self.assertEqual(len(f), self.m["forecast"]["horizon_days"])
        self.assertEqual(f.date.min(), self.m["forecast"]["test_start"])
        self.assertTrue((f.holt_winters >= 0).all())
        self.assertAlmostEqual(
            errors(f.actual, f.holt_winters)["mae_minutes"],
            self.m["forecast"]["holt_winters"]["mae_minutes"],
        )

    def test_ols_intervals(self):
        df = pd.read_csv(OUT / "ols_summary.csv")
        self.assertTrue(
            (df.ci_low <= df.coefficient).all() and (df.coefficient <= df.ci_high).all()
        )

    def test_rl_artifact(self):
        df = pd.read_csv(OUT / "rl_policy.csv")
        self.assertEqual(len(df), 4)
        self.assertTrue(df.action.isin([0, 1]).all())

    def test_cert(self):
        self.assertTrue((ROOT / "docs/assets/certificado-dsa.png").is_file())


if __name__ == "__main__":
    unittest.main()
