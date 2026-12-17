"""Relatório gráfico com métricas reais da execução (não screenshot do app)."""

import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "examples/run"
m = json.loads((OUT / "metrics.json").read_text())
c = m["classification"]
metrics = c["models"][c["selected"]]["test"]
priority = c["priority_policy"]["test"]
f = m["forecast"]
series = pd.read_csv(OUT / "forecast_holdout.csv", parse_dates=["date"])
fig = plt.figure(figsize=(15, 9), facecolor="#f3f6fa")
fig.text(
    0.05, 0.945, "DATAOPS PREDICTIVE ANALYTICS", weight="bold", size=15, color="#087F8C"
)
fig.text(
    0.05,
    0.895,
    "Risco de SLA e previsão de carga",
    weight="bold",
    size=28,
    color="#19354C",
)
fig.text(
    0.05,
    0.855,
    f"Dados sintéticos · {m['analysis']['rows']:,} execuções · Avaliação cronológica".replace(
        ",", "."
    ),
    size=12,
    color="#617789",
)
cards = [
    ("AP no teste", f"{metrics['average_precision']:.3f}"),
    ("Recall — alerta F2", f"{metrics['recall']:.1%}"),
    ("Precisão — prioridade", f"{priority['precision']:.1%}"),
    ("MAE — Holt-Winters", f"{f['holt_winters']['mae_minutes']:.1f} min"),
]
for i, (label, val) in enumerate(cards):
    ax = fig.add_axes([0.05 + i * 0.23, 0.681, 0.21, 0.125])
    ax.set_facecolor("white")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(0.06, 0.68, label, transform=ax.transAxes, color="#617789", size=12)
    ax.text(
        0.06,
        0.19,
        val.replace(".", ","),
        transform=ax.transAxes,
        color="#19354C",
        size=25,
        weight="bold",
    )


def style(ax, title):
    ax.set_facecolor("white")
    ax.set_title(title, loc="left", weight="bold", size=15, color="#19354C", pad=16)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, labelsize=10, labelcolor="#536c7d")


a = fig.add_axes([0.15, 0.38, 0.32, 0.24])
style(a, "Average precision no teste")
names = ["Baseline", "Logística", "Random Forest", "TensorFlow MLP"]
vals = [v["test"]["average_precision"] for v in c["models"].values()]
if len(vals) != 4:
    names = names[: len(vals)]
a.barh(
    names[::-1],
    vals[::-1],
    color=["#087f8c" if n == "Logística" else "#497f9b" for n in names[::-1]],
)
a.set_xlim(0, 1.08)
a.xaxis.set_major_formatter(PercentFormatter(1))
a.xaxis.grid(True, color="#e3ebf0")
a.set_axisbelow(True)
for i, v in enumerate(vals[::-1]):
    a.text(v + 0.012, i, f"{v:.3f}", va="center", size=10, color="#19354c")
b = fig.add_axes([0.55, 0.38, 0.39, 0.24])
style(b, "Previsão: referência vs. Holt-Winters")
for key, label, col in [
    ("actual", "Real", "#19354C"),
    ("seasonal_naive", "Sazonal", "#cc893c"),
    ("holt_winters", "Holt-Winters", "#087F8C"),
]:
    b.plot(series.date, series[key], label=label, color=col, linewidth=2)
b.legend(loc="upper left", fontsize=9, frameon=False, ncol=3)
b.tick_params(axis="x", rotation=20)
b.grid(axis="y", color="#e3ebf0")
b.set_axisbelow(True)
ax = fig.add_axes([0.05, 0.115, 0.89, 0.13])
ax.set_facecolor("white")
ax.set_xticks([])
ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
ax.text(
    0.025,
    0.67,
    "Revisão humana: dois níveis de alerta",
    weight="bold",
    size=15,
    color="#19354C",
)
ax.text(
    0.025,
    0.24,
    f"F2: {metrics['alerts']} alertas, recall {metrics['recall']:.1%}  |  Prioridade: {priority['alerts']} alertas, recall {priority['recall']:.1%}  |  Total de teste: {c['splits']['test']['rows']}",
    size=12,
    color="#536c7d",
)
fig.text(
    0.05,
    0.045,
    "Cenário artificial de estresse; não são resultados de produção. O limiar de prioridade não garante uma capacidade fixa.",
    size=11,
    color="#617789",
)
fig.savefig(
    ROOT / "docs/assets/relatorio-executivo.png",
    dpi=130,
    bbox_inches="tight",
    facecolor=fig.get_facecolor(),
)
