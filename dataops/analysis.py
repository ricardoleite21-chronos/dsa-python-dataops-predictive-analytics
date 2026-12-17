"""SQL, perfil e regressão descritiva com Statsmodels."""

import sqlite3
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]


def analyze(df, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(out / "analytics.sqlite") as db:
        df.to_sql("pipeline_runs", db, if_exists="replace", index=False)
        db.execute("CREATE UNIQUE INDEX idx_run ON pipeline_runs(run_id)")
        db.execute("CREATE INDEX idx_started ON pipeline_runs(started_at)")
        statements = [
            x.strip()
            for x in (ROOT / "sql/analytics.sql").read_text().split(";")
            if x.strip()
        ]
        for i, stmt in enumerate(statements, 1):
            pd.read_sql_query(stmt, db).to_csv(out / f"query_{i:02}.csv", index=False)
    fit = smf.ols(
        "duration_min ~ rows_millions + predecessor_delay_min + queue_depth + cluster_load + C(family)",
        data=df,
    ).fit(cov_type="HC3")
    ci = fit.conf_int()
    pd.DataFrame(
        {
            "term": fit.params.index,
            "coefficient": fit.params.values,
            "ci_low": ci.iloc[:, 0].values,
            "ci_high": ci.iloc[:, 1].values,
            "p_value": fit.pvalues.values,
        }
    ).to_csv(out / "ols_summary.csv", index=False)
    return {
        "rows": len(df),
        "unique_runs": int(df.run_id.nunique()),
        "missing_cells": int(df.isna().sum().sum()),
        "sla_breaches": int(df.sla_breach.sum()),
        "failed": int(df.failed.sum()),
        "mean_duration_min": float(df.duration_min.mean()),
        "ols_r_squared": float(fit.rsquared),
        "sql_queries": len(statements),
        "ols_note": "descriptive association, HC3, full synthetic sample; not predictive validation",
    }
