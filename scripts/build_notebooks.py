"""Gera notebooks e verifica células. Default: Python direto; opcional --kernel."""

import argparse
import ast
import base64
import contextlib
import io
from pathlib import Path

import matplotlib
import nbformat as nbf

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def execute_in_process(nb):
    """Execute code cells directly; capture original stdout, final expression and figures."""
    scope = {}
    number = 0
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        number += 1
        outputs = []
        buffer = io.StringIO()

        def show(*args, outputs=outputs, **kwargs):
            for num in plt.get_fignums():
                img = io.BytesIO()
                plt.figure(num).savefig(img, format="png", bbox_inches="tight", dpi=110)
                outputs.append(
                    nbf.v4.new_output(
                        "display_data",
                        data={"image/png": base64.b64encode(img.getvalue()).decode()},
                    )
                )
            plt.close("all")

        tree = ast.parse(cell.source)
        original_show = plt.show
        plt.show = show
        try:
            with contextlib.redirect_stdout(buffer):
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    pre = ast.Module(body=tree.body[:-1], type_ignores=[])
                    exec(compile(pre, "<notebook>", "exec"), scope)  # noqa: S102 - cells authored in this script
                    final = eval(
                        compile(
                            ast.Expression(tree.body[-1].value), "<notebook>", "eval"
                        ),
                        scope,
                    )
                else:
                    exec(compile(tree, "<notebook>", "exec"), scope)  # noqa: S102 - cells authored in this script
                    final = None
            if buffer.getvalue():
                outputs.insert(
                    0,
                    nbf.v4.new_output("stream", name="stdout", text=buffer.getvalue()),
                )
            if final is not None:
                data = {"text/plain": repr(final)}
                if hasattr(final, "_repr_html_"):
                    data["text/html"] = final._repr_html_()
                outputs.append(
                    nbf.v4.new_output(
                        "execute_result", execution_count=number, data=data
                    )
                )
            cell.execution_count = number
            cell.outputs = outputs
        finally:
            plt.show = original_show
            plt.close("all")
    return nb


ROOT = Path(__file__).resolve().parents[1]
setup = """from pathlib import Path
import sys
ROOT = Path.cwd() if (Path.cwd() / 'dataops').exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
import pandas as pd
import numpy as np
import json
OUT = ROOT / 'examples/run'
df = pd.read_csv(OUT / 'pipeline_runs.csv')
metrics = json.loads((OUT / 'metrics.json').read_text())
"""
books = [
    (
        "01-python-numpy-pandas",
        "Fundamentos e inspeção de dados",
        "Dados sintéticos, estruturas Python, funções, NumPy e Pandas. O arquivo foi gerado por dataops.dataset.",
        [
            """from dataops.dataset import generate, validate, FEATURES
validate(df)
print(f'Execuções: {len(df):,}; colunas: {len(df.columns)}')
print('Features disponíveis antes do resultado:', FEATURES)
df.head(3)""",
            """from dataclasses import dataclass
@dataclass(frozen=True)
class RunSummary:
    runs: int
    breaches: int
    @property
    def rate(self):
        return self.breaches / self.runs if self.runs else 0
summary = RunSummary(len(df), int(df.sla_breach.sum()))
print(summary, f'taxa de violações: {summary.rate:.1%}')
durations = df.duration_min.to_numpy()
print('Mediana:', np.median(durations), 'P95:', np.quantile(durations, .95))
df.groupby('family').duration_min.agg(['count','mean','median']).round(2)""",
        ],
    ),
    (
        "02-eda-sql",
        "Análise exploratória e SQL",
        "Agrupamentos, visualização e SQL em SQLite. O cenário é de estresse sintético, não produção.",
        [
            """import sqlite3
with sqlite3.connect(OUT/'analytics.sqlite') as db:
    view = pd.read_sql_query('SELECT family, COUNT(*) runs, AVG(sla_breach) breach_rate FROM pipeline_runs GROUP BY family ORDER BY breach_rate DESC', db)
view""",
            """import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style='whitegrid')
ax = sns.boxplot(data=df, x='family', y='duration_min', hue='family', legend=False)
ax.tick_params(axis='x', rotation=25)
ax.set(title='Duração por família', ylabel='Minutos', xlabel='')
plt.tight_layout()
plt.show()""",
        ],
    ),
    (
        "03-estatistica",
        "Modelagem estatística descritiva",
        "OLS com erro-padrão robusto HC3. Associação sintética não implica causalidade nem validade preditiva.",
        [
            """import statsmodels.formula.api as smf
fit = smf.ols('duration_min ~ rows_millions + predecessor_delay_min + queue_depth + cluster_load + C(family)', data=df).fit(cov_type='HC3')
print(f'R² descritivo: {fit.rsquared:.3f}')
pd.read_csv(OUT/'ols_summary.csv').round(4)""",
            """residuals = fit.resid
print('Quantis de resíduos (min):',np.quantile(residuals,[.05,.5,.95]).round(2))
print('Interpretação: coeficientes condicionais ao modelo, não efeito causal.')""",
        ],
    ),
    (
        "04-machine-learning",
        "Classificação de violação de SLA",
        "Separação cronológica, seleção exclusivamente na validação, teste final. Comparam-se baseline, regressão logística, Random Forest e TensorFlow.",
        [
            """from dataops.dataset import temporal_split, FEATURES, TARGET, OUTCOME
train,val,test = temporal_split(df)
assert not (set(FEATURES)&set(OUTCOME))
pd.DataFrame(metrics['classification']['splits']).T""",
            """cls = metrics['classification']
print('Modelo selecionado pela validação:',cls['selected'])
comparison = pd.DataFrame([{'model':k,'AP validation':v['validation']['average_precision'],'AP test':v['test']['average_precision'],'recall':v['test']['recall'],'precision':v['test']['precision'],'threshold':v['test']['threshold']} for k,v in cls['models'].items()])
comparison.round(4)""",
            """p=pd.read_csv(OUT/'test_predictions.csv')
print('Prioridade (limiar derivado da validação):', int(p.priority.sum()), 'de',len(p))
p.sort_values('risk_probability',ascending=False).head(8)""",
        ],
    ),
    (
        "05-series-temporais",
        "Forecast de carga diária",
        "Previsão de 28 dias com referência sazonal semanal e Holt-Winters. O histórico é anterior ao teste.",
        [
            """import matplotlib.pyplot as plt
f=pd.read_csv(OUT/'forecast_holdout.csv',parse_dates=['date']).set_index('date')
f.plot(figsize=(12,4),title='Holdout temporal de 28 dias',ylabel='Minutos agregados')
plt.tight_layout()
plt.show()
pd.DataFrame({k:metrics['forecast'][k] for k in ['seasonal_naive','holt_winters']}).T.round(3)"""
        ],
    ),
    (
        "06-reinforcement-learning",
        "Q-learning em simulador isolado",
        "Exemplo didático de estado, ação, transição e recompensa. Nenhum comando real é executado.",
        [
            """from dataops.rl import train
q=train(2023)
pd.DataFrame(q,columns=['monitorar','priorizar']).round(3)""",
            """pd.DataFrame(metrics['reinforcement_learning']['policies']).T.round(4)""",
        ],
    ),
]
parser = argparse.ArgumentParser()
parser.add_argument(
    "--kernel",
    action="store_true",
    help="Execute via um kernel Jupyter padrão; requer sockets locais autorizados",
)
opts = parser.parse_args()
for name, title, description, cells in books:
    nb = nbf.v4.new_notebook(
        cells=[
            nbf.v4.new_markdown_cell("# " + title + "\n\n" + description),
            nbf.v4.new_code_cell(setup),
            *[nbf.v4.new_code_cell(c) for c in cells],
        ]
    )
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    if opts.kernel:
        from nbclient import NotebookClient

        executed = NotebookClient(
            nb,
            timeout=150,
            kernel_name="python3",
            resources={"metadata": {"path": str(ROOT)}},
        ).execute()
    else:
        executed = execute_in_process(nb)
    nbf.validate(executed)
    nbf.write(executed, ROOT / "notebooks" / (name + ".ipynb"))
    print(name, "OK")
