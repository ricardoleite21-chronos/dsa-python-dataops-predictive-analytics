"""Gerador e validação de histórico sintético sem dados corporativos."""

from pathlib import Path

import numpy as np
import pandas as pd

FAMILIES = ("Captacao", "Financeiro", "Academico", "Relacionamento", "DW", "Integracao")
FEATURES = [
    "family",
    "weekday",
    "month",
    "planned_hour",
    "rows_millions",
    "predecessor_delay_min",
    "queue_depth",
    "cluster_load",
    "sla_min",
]
TARGET = "sla_breach"
OUTCOME = ["duration_min", "sla_breach", "failed"]
FIELDS = ["run_id", "started_at", *FEATURES, *OUTCOME]


def generate(days=365, seed=2023):
    if not 180 <= days <= 1500:
        raise ValueError("days deve estar entre 180 e 1500")
    rng = np.random.default_rng(seed)
    records = []
    for day in pd.date_range("2023-01-01", periods=days):
        drift = (day - pd.Timestamp("2023-01-01")).days / days
        for idx, family in enumerate(FAMILIES):
            for slot in range(3):
                hour = 1 + 2 * idx + slot
                start = day + pd.Timedelta(hours=hour, minutes=idx)
                rows = float(rng.lognormal(0.05 + 0.13 * idx + 0.17 * drift, 0.55))
                pred = float(rng.gamma(1.35, 5 + 1.2 * idx))
                queue = int(rng.poisson(2.7 + 1.6 * drift + 0.6 * (day.weekday() == 0)))
                load = float(np.clip(rng.beta(3, 3) + 0.025 * queue, 0.05, 0.99))
                sla = 48 + 7 * idx + 6 * slot
                pressure = (
                    19
                    + 6 * idx
                    + 8.5 * rows
                    + 0.43 * pred
                    + 2.55 * queue
                    + 19 * load
                    + 5 * (day.weekday() < 2)
                    + 4.3 * drift
                )
                duration = round(max(5, pressure + rng.normal(0, 11)), 2)
                failure_prob = 1 / (
                    1 + np.exp(-(-4.3 + 1.7 * load + 0.14 * queue + 0.012 * pred))
                )
                records.append(
                    (
                        f"RUN{len(records) + 1:07d}",
                        start.isoformat(),
                        family,
                        day.weekday(),
                        day.month,
                        hour,
                        round(rows, 4),
                        round(pred, 3),
                        queue,
                        round(load, 4),
                        sla,
                        duration,
                        int(duration > sla),
                        int(rng.random() < failure_prob),
                    )
                )
    return (
        pd.DataFrame(records, columns=FIELDS)
        .sort_values("started_at")
        .reset_index(drop=True)
    )


def validate(frame):
    if list(frame.columns) != FIELDS:
        raise ValueError("Esquema incompatível")
    if frame.empty or frame.isna().any().any() or frame.run_id.duplicated().any():
        raise ValueError("Dados vazios, nulos ou ID duplicado")
    dates = pd.to_datetime(frame.started_at, errors="raise")
    numeric = frame.drop(columns=["run_id", "started_at", "family"]).to_numpy(
        dtype=float
    )
    if not np.isfinite(numeric).all():
        raise ValueError("Valor não finito")
    allowed = (
        frame.family.isin(FAMILIES)
        & frame.cluster_load.between(0, 1)
        & (frame.rows_millions > 0)
        & (frame.predecessor_delay_min >= 0)
        & (frame.queue_depth >= 0)
        & frame.planned_hour.between(0, 23)
        & frame.sla_min.gt(0)
        & frame.duration_min.gt(0)
        & frame.failed.isin([0, 1])
        & frame.sla_breach.isin([0, 1])
        & (frame.weekday == dates.dt.weekday)
        & (frame.month == dates.dt.month)
        & (frame.planned_hour == dates.dt.hour)
    )
    if (
        not allowed.all()
        or not (
            (frame.duration_min > frame.sla_min).astype(int) == frame.sla_breach
        ).all()
    ):
        raise ValueError("Regra de domínio ou rótulo violado")


def temporal_split(frame):
    """Blocos inteiros de datas, em ordem, sem cruzar coortes."""
    dates = pd.to_datetime(frame.started_at).dt.normalize()
    unique = np.sort(dates.unique())
    if len(unique) < 30:
        raise ValueError("Dias insuficientes")
    a, b = unique[int(len(unique) * 0.7)], unique[int(len(unique) * 0.85)]
    return tuple(
        x.copy()
        for x in [
            frame[dates < a],
            frame[(dates >= a) & (dates < b)],
            frame[dates >= b],
        ]
    )


def write_dataset(out, days=365, seed=2023):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df = generate(days, seed)
    validate(df)
    df.to_csv(out / "pipeline_runs.csv", index=False)
    return df
