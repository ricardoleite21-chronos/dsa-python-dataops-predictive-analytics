"""Dashboard local, exclusivamente para análise de resultados sintéticos."""

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUT = Path(os.getenv("DATAOPS_OUTPUT", ROOT / "examples/run"))
st.set_page_config(
    page_title="DataOps Predictive Analytics", page_icon="📊", layout="wide"
)


@st.cache_data
def load(path):
    p = Path(path)
    return (
        json.loads((p / "metrics.json").read_text()),
        pd.read_csv(p / "test_predictions.csv"),
        pd.read_csv(p / "forecast_holdout.csv"),
        pd.read_csv(p / "query_02.csv"),
        pd.read_csv(p / "precision_recall.csv"),
    )


st.title("DataOps Predictive Analytics")
st.caption("Risco de SLA • previsão de carga • decisões operacionais simuladas")
if not (OUT / "metrics.json").is_file():
    st.error(
        "Resultados ausentes. Execute python -m dataops --output output e ajuste DATAOPS_OUTPUT."
    )
    st.stop()
m, pred, forecast, family, pr = load(str(OUT))
cls = m["classification"]
chosen = cls["selected"]
score = cls["models"][chosen]["test"]
st.sidebar.header("Filtros da avaliação")
options = ["Todos", *sorted(pred.family.unique())]
selection = st.sidebar.selectbox("Família de pipeline", options)
only_alerts = st.sidebar.checkbox("Somente alertas de SLA")
only_priority = st.sidebar.checkbox("Somente prioridade de revisão")
frame = pred if selection == "Todos" else pred[pred.family == selection]
if only_alerts:
    frame = frame[frame.alert == 1]
if only_priority:
    frame = frame[frame.priority == 1]
st.sidebar.caption(
    "Seleção do modelo e limiar feitos na validação cronológica. Teste mantido separado."
)
tab1, tab2, tab3 = st.tabs(["Risco de SLA", "Previsão de carga", "Políticas simuladas"])
with tab1:
    left, right = st.columns([3, 1])
    with left:
        st.subheader("Avaliação fora da amostra")
        st.caption(
            f"Modelo escolhido: {chosen} · Período de teste: {cls['splits']['test']['start'][:10]} a {cls['splits']['test']['end'][:10]}"
        )
    with right:
        st.metric("Average precision (teste)", f"{score['average_precision']:.3f}")
    a, b, c, d = st.columns(4)
    a.metric("Execuções", f"{len(frame):,}".replace(",", "."))
    b.metric("Violações reais", int(frame.sla_breach.sum()))
    c.metric("Alertas", int(frame.alert.sum()))
    d.metric(
        "Risco médio", f"{frame.risk_probability.mean():.1%}" if len(frame) else "—"
    )
    st.subheader("Comparação de modelos — teste completo")
    metrics = pd.DataFrame(
        [
            {
                "Modelo": name,
                "AP": v["test"]["average_precision"],
                "ROC AUC": v["test"]["roc_auc"],
                "Precisão": v["test"]["precision"],
                "Recall": v["test"]["recall"],
                "Brier": v["test"]["brier"],
            }
            for name, v in cls["models"].items()
        ]
    ).set_index("Modelo")
    st.dataframe(metrics.style.format("{:.3f}"), width="stretch")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Risco por família — recorte filtrado**")
        if len(frame):
            st.bar_chart(
                frame.groupby("family")[["risk_probability", "sla_breach"]].mean()
            )
        else:
            st.info("Nenhuma execução no recorte.")
    with col2:
        st.markdown("**Matriz de confusão — teste completo**")
        cm = pd.DataFrame(
            score["confusion_matrix"],
            index=["Dentro do SLA", "Violação"],
            columns=["Sem alerta", "Alerta"],
        )
        st.dataframe(cm, width="stretch")
    st.subheader("Fila para revisão humana")
    triage = cls["priority_policy"]["test"]
    st.caption(
        f"Política de prioridade: {triage['alerts']} de {cls['splits']['test']['rows']} execuções sinalizadas no teste. Limiar calculado no percentil 70 da validação. Esta faixa não garante capacidade fixa em caso de drift."
    )
    st.caption(
        "O limiar F2 privilegia recall e pode gerar excesso de alertas; nenhuma ação é automática."
    )
    st.dataframe(
        frame.sort_values("risk_probability", ascending=False)[
            [
                "run_id",
                "started_at",
                "family",
                "risk_probability",
                "alert",
                "priority",
                "sla_breach",
            ]
        ].head(100),
        width="stretch",
        hide_index=True,
    )
with tab2:
    st.subheader("Previsão diária de minutos acumulados")
    f = m["forecast"]
    c1, c2 = st.columns(2)
    c1.metric(
        "MAE — referência semanal", f"{f['seasonal_naive']['mae_minutes']:.1f} min"
    )
    c2.metric("MAE — Holt-Winters", f"{f['holt_winters']['mae_minutes']:.1f} min")
    st.line_chart(
        forecast.set_index("date")[["actual", "seasonal_naive", "holt_winters"]]
    )
    st.caption(
        "Horizonte fixo de 28 dias. Minutos acumulados de execução não equivalem a horas de relógio."
    )
with tab3:
    st.subheader("Aprendizado por reforço — simulador isolado")
    r = pd.DataFrame(m["reinforcement_learning"]["policies"]).T
    st.bar_chart(r["mean_episode_reward"])
    st.dataframe(r.style.format("{:.3f}"), width="stretch")
    st.warning(
        "As políticas são avaliadas em um MDP fictício. Nenhuma ação é executada em infraestrutura; não use o resultado como autorização de Repair Run."
    )
st.caption(
    "Laboratório independente · Certificação DSA 2023 (72 h/a, nível intermediário) · Dados aleatórios sintéticos"
)
