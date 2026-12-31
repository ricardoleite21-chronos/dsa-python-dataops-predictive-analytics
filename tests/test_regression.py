"""Regression checks for CLI reproduction and defensive input handling."""
import contextlib
import hashlib
import io
import json
import os
import runpy
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from dataops.dataset import generate, temporal_split, validate
from dataops.forecast import run_forecast

ROOT = Path(__file__).resolve().parents[1]


class RegressionTests(unittest.TestCase):
    def test_schema_and_temporal_guards(self):
        df = generate(180, 2024)
        with self.assertRaisesRegex(ValueError, "Esquema"):
            validate(df.drop(columns=["family"]))
        with self.assertRaisesRegex(ValueError, "Dias insuficientes"):
            temporal_split(df.iloc[:18])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Calendário diário incompleto"):
                run_forecast(df.iloc[:18], tmp)

    def test_cli_deep_end_to_end(self):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
        os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
        try:
            import tensorflow as tf
        except ImportError:
            self.skipTest("TensorFlow is required for the full integration job")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            args = ["dataops", "--days", "180", "--seed", "2030", "--output", str(out)]
            with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()):
                runpy.run_module("dataops", run_name="__main__")
            m = json.loads((out / "metrics.json").read_text())
            self.assertEqual(m["classification"]["tensorflow_version"], tf.__version__)
            self.assertEqual(m["analysis"]["rows"], 3240)
            self.assertEqual(m["dataset_sha256"], hashlib.sha256((out / "pipeline_runs.csv").read_bytes()).hexdigest())
            models = m["classification"]["models"]
            self.assertIn("TensorFlow MLP", models)
            for model in models.values():
                self.assertEqual(model["validation"]["threshold"], model["test"]["threshold"])
                self.assertTrue(0 <= model["test"]["average_precision"] <= 1)
            pred = pd.read_csv(out / "test_predictions.csv")
            self.assertTrue(pred.risk_probability.between(0, 1).all())
            self.assertEqual(len(pred), m["classification"]["splits"]["test"]["rows"])
            with sqlite3.connect(out / "analytics.sqlite") as db:
                self.assertEqual(db.execute("SELECT count(*) FROM pipeline_runs").fetchone()[0], 3240)
            self.assertEqual(len(pd.read_csv(out / "forecast_holdout.csv")), 28)
            self.assertTrue(np.isfinite(pd.read_csv(out / "rl_policy.csv").monitor_q).all())

    def test_dashboard_missing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"DATAOPS_OUTPUT": str(Path(tmp) / "absent")}):
                app = AppTest.from_file(str(ROOT / "app.py")).run()
                self.assertFalse(app.exception)
                self.assertIn("Resultados ausentes", app.error[0].value)

    def test_dashboard_empty_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "snapshot"
            shutil.copytree(ROOT / "examples/run", out)
            pred = pd.read_csv(out / "test_predictions.csv")
            pred["alert"] = 0
            pred.to_csv(out / "test_predictions.csv", index=False)
            with patch.dict(os.environ, {"DATAOPS_OUTPUT": str(out)}):
                app = AppTest.from_file(str(ROOT / "app.py")).run()
                app.checkbox[0].check().run()
                self.assertFalse(app.exception)
                self.assertTrue(any("Nenhuma execução" in x.value for x in app.info))
                self.assertTrue(any(x.label == "Execuções" and x.value == "0" for x in app.metric))
