"""Previsão de volume diário de minutos de execução; holdout de 28 dias."""

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def errors(actual, forecast):
    diff = np.asarray(actual) - np.asarray(forecast)
    return {
        "mae_minutes": float(np.mean(np.abs(diff))),
        "rmse_minutes": float(np.sqrt(np.mean(diff**2))),
        "mape_pct": float(
            100 * np.mean(np.abs(diff) / np.maximum(np.asarray(actual), 1))
        ),
    }


def run_forecast(df, output, horizon=28):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    series = (
        df.assign(date=pd.to_datetime(df.started_at).dt.normalize())
        .groupby("date")
        .duration_min.sum()
        .asfreq("D")
    )
    if series.isna().any() or len(series) < horizon + 35:
        raise ValueError("Calendário diário incompleto")
    history, actual = series.iloc[:-horizon], series.iloc[-horizon:]
    naive = np.resize(history.iloc[-7:].to_numpy(), horizon)
    fit = ExponentialSmoothing(
        history,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=7,
        initialization_method="estimated",
    ).fit()
    hw = np.maximum(0, np.asarray(fit.forecast(horizon)))
    result = pd.DataFrame(
        {
            "date": actual.index,
            "actual": actual.to_numpy(),
            "seasonal_naive": naive,
            "holt_winters": hw,
        }
    )
    result.to_csv(out / "forecast_holdout.csv", index=False)
    series.rename("total_duration_min").to_csv(out / "daily_history.csv")
    return {
        "horizon_days": horizon,
        "train_end": str(history.index[-1].date()),
        "test_start": str(actual.index[0].date()),
        "test_end": str(actual.index[-1].date()),
        "seasonal_naive": errors(actual, naive),
        "holt_winters": errors(actual, hw),
    }
