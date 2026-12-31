<div align="center">

# DataOps Predictive Analytics

**Python, Ciência de Dados e Machine Learning aplicados à previsão de risco de SLA em pipelines**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.2-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-2.3-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Statsmodels](https://img.shields.io/badge/Statsmodels-Forecast-2769A7?style=flat-square)](https://www.statsmodels.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](app.py)
[![Jupyter](https://img.shields.io/badge/Jupyter-6_Notebooks-F37626?style=flat-square&logo=jupyter&logoColor=white)](notebooks/)
[![Tests](https://img.shields.io/badge/Testes_locais-36%2F36-2EA44F?style=flat-square)](examples/validation-2026-12-30.txt)
[![Coverage](https://img.shields.io/badge/Cobertura-100%25-2EA44F?style=flat-square)](examples/validation-2026-12-30.txt)
[![Quality](https://github.com/ricardoleite21-chronos/dsa-python-dataops-predictive-analytics/actions/workflows/quality.yml/badge.svg)](https://github.com/ricardoleite21-chronos/dsa-python-dataops-predictive-analytics/actions/workflows/quality.yml)
[![DSA](https://img.shields.io/badge/DSA-72h%2Fa_%7C_97%25-2454CF?style=flat-square)](docs/01-certificacao.md)
[![MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

**Ricardo Oliveira Junqueira Leite**

</div>

## Visão geral

Laboratório independente que materializa a formação **Fundamentos de Linguagem Python para Análise de Dados e Data Science — nível intermediário**, da Data Science Academy, em um caso de uso de Engenharia de Dados: estimativa de risco de violação de SLA, previsão de carga diária e simulação didática de prioridades operacionais.

Um conjunto original e reproduzível de 6.570 execuções fictícias sustenta análise exploratória, consultas SQL, estatística, classificação, séries temporais e aprendizado por reforço. As métricas e outputs estão incluídos para auditoria, sem dependência de cloud. Não há dados reais de empregadores nem execução de comandos operacionais.

![Relatório executivo calculado a partir da execução efetiva do laboratório](docs/assets/relatorio-executivo.png)

*Relatório Matplotlib gerado a partir dos resultados reais em dados artificiais; não é captura do Streamlit.*

## Formação e certificação

| Campo | Informação |
|---|---|
| Instituição | Data Science Academy (DSA) |
| Curso | Fundamentos de Linguagem Python para Análise de Dados e Data Science |
| Nível | Intermediário |
| Carga horária | 72 horas/aula |
| Conclusão | 15/10/2023 |
| Aproveitamento | **97%** |
| Credencial | [Certificado e matriz de competências](docs/01-certificacao.md) |

[Imagem do certificado](docs/assets/certificado-dsa.png) · [Anúncio oficial da edição de 2023](https://blog.dsacademy.com.br/fundamentos-de-linguagem-python-para-analise-de-dados-e-data_science/)

O projeto é posterior à formação de 2023, desenvolvido em 2026 como portfólio independente. A autoria e conclusão informadas constam do certificado fornecido, sem verificação independente; não é material oficial da DSA.

## Arquitetura

```mermaid
flowchart TD
    A[Dataset sintético] --> B[Validação e EDA]
    B --> C[SQLite e OLS]
    B --> D[Split temporal]
    D --> E[Baseline / Logística / Random Forest / TensorFlow]
    E --> F[Seleção e limiar na validação]
    F --> G[Predições no teste]
    B --> H[Forecast de 28 dias]
    I[MDP sintético] --> J[Q-learning]
    G --> K[Dashboard e relatório]
    H --> K
    J --> K
```

[Modelo e decisões](docs/02-arquitetura.md) · [Dicionário de dados](docs/03-dicionario.md)

## Como executar

### 1. Preparar ambiente e reproduzir a avaliação

Python 3.12. A versão completa inclui TensorFlow CPU (download grande); no Windows e macOS verifique disponibilidade de wheels da plataforma. O exemplo foi executado no Linux.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-deep.txt
python -m dataops --output output
```

Alternativa sem TensorFlow: `python -m pip install -r requirements.txt` e `python -m dataops --skip-deep --output output`.

Parâmetros: `--seed 2023`, `--days 365`, `--output output`. Os diretórios de saída devem ser dedicados ao projeto, pois os arquivos gerados são sobrescritos.

### 2. Dashboard

```bash
streamlit run app.py
```

Abra http://127.0.0.1:8501. Por padrão, o dashboard lê resultados já incluídos em [examples/run](examples/run/). Não exige treinar modelos para explorar os resultados. Para usar o experimento recém-gerado, defina `DATAOPS_OUTPUT=output` no shell antes de iniciar o aplicativo. No PowerShell, use `$env:DATAOPS_OUTPUT="output"`.

O painel contém três áreas: risco de SLA, forecast e políticas simuladas. Filtre a fila de teste por família/alertas/prioridade. Nenhum comando, reprocessamento ou ação externa é executado. O app analisa predições já calculadas; não é uma API de inferência online.

### 3. Notebooks

| Notebook | Conteúdo |
|---|---|
| [01](notebooks/01-python-numpy-pandas.ipynb) | Fundamentos, estruturas, NumPy e Pandas |
| [02](notebooks/02-eda-sql.ipynb) | EDA, SQL e visualização |
| [03](notebooks/03-estatistica.ipynb) | OLS e intervalos robustos |
| [04](notebooks/04-machine-learning.ipynb) | Validação, classificação e TensorFlow |
| [05](notebooks/05-series-temporais.ipynb) | Forecast de séries temporais |
| [06](notebooks/06-reinforcement-learning.ipynb) | Q-learning em simulador |

```bash
python -m pip install -r requirements-notebooks.txt
jupyter lab
```

Os outputs dos notebooks foram gerados executando as células com Python diretamente, sem kernel Jupyter por bloqueio de sockets. O formato foi validado. Para reproduzir outputs: `python scripts/build_notebooks.py`; opcionalmente com kernel em ambiente habilitado: `python scripts/build_notebooks.py --kernel`.

### 4. Docker (opcional)

```bash
docker build -t dataops-predictive .
docker run --rm -p 127.0.0.1:8501:8501 dataops-predictive
```

A imagem configurada demonstra o painel sobre os resultados inclusos, sem necessidade de instalar TensorFlow no container. O build/run não foram executados neste laboratório.

## Resultados e avaliação

### Classificação de violação do SLA

| Modelo | AP na validação | AP no teste |
|---|---:|---:|
| Baseline de prevalência | 0,7071 | 0,7465 |
| Regressão logística | **0,9369** | **0,9538** |
| Random Forest | 0,9295 | 0,9383 |
| TensorFlow MLP | 0,9366 | 0,9515 |

O modelo escolhido foi a **regressão logística**, por AP na validação, não por melhor métricas do teste. Train/validation/test: 4.590 / 990 / 990 registros em datas não sobrepostas. AP não é accuracy; ela depende da prevalência.

| Política no teste | Precisão | Recall | Alertas |
|---|---:|---:|---:|
| Alerta amplo (F2) | 77,9% | 99,5% | 943/990 |
| Prioridade P70 | 98,1% | 48,6% | 366/990 |

A faixa de prioridade foi acrescentada para ilustrar custo operacional e trade-off. O limiar foi derivado na validação e não é quota garantida. O cenário sintético de estresse tem prevalência muito alta e foi criado para demonstrar os métodos, não para estimar desempenho real.

### Séries temporais

Holt-Winters: MAE de 88,93 minutos acumulados, contra 101,90 da referência semanal, no holdout específico de 28 dias. Não representa redução de tempo de execução de processos reais.

### Qualidade

- 6.570 registros sintéticos, sem nulos ou IDs duplicados
- 5 consultas SQL executadas
- 4 classificadores, incluindo baseline e TensorFlow
- 2 previsões temporais e 4 políticas de simulação
- 36/36 testes automatizados, incluindo treinamento real TensorFlow, contrato temporal e filtros do Streamlit
- 100% de cobertura de instruções Python (322/322, pacote dataops e app.py), não acurácia preditiva
- GitHub Actions restaurado e limiar de cobertura 100% configurado; execução remota pendente
- 6 notebooks com células executadas diretamente em Python

[Relatório de qualidade](docs/04-avaliacao.md) · [Métricas JSON](examples/run/metrics.json) · [Testes históricos](examples/test-results.txt) · [Validação atual](examples/validation-2026-12-30.txt) · [Notebooks](examples/notebook-results.txt)

```bash
python -m unittest discover -s tests -v
# Para testar a reexecução, configure DATAOPS_OUTPUT=output.
```

## Estrutura do repositório

```text
.
├── .github/workflows/      # CI configurado
├── .streamlit/             # Tema e configuração local
├── dataops/                # Dataset, EDA, estatística, ML, forecast, RL
├── notebooks/              # Seis estudos originais com outputs
├── sql/                    # Consultas SQLite
├── docs/                   # Certificação, arquitetura, dicionário, avaliação
├── examples/run/           # CSV, SQLite e métricas da execução local
├── examples/               # Logs de testes
├── tests/                  # Testes unitários e integração
├── scripts/                # Gerar notebooks e visualização
├── app.py                  # Dashboard Streamlit
├── Dockerfile
├── requirements*.txt
└── LICENSE
```

## Limitações

O dataset é artificial e não representa a realidade de empresas. O processo gerador favorece padrões previsíveis, as taxas de violações são elevadas, há drift simulado e a probabilidade não foi calibrada para produção. Não houve validação em infraestrutura real, serviço de inferência online, validação visual em navegador ou execução de Docker/GitHub Actions. A política RL opera em um MDP fictício, jamais executa Repair Run ou priorização real.

Requisitos para evolução: validação com dados autorizados, backtesting em múltiplas janelas, calibração, orçamento de alertas, monitoramento de drift, avaliação humana e governança.

## Autoria e referências

Ricardo Oliveira Junqueira Leite. Projeto original, inspirado no curso de 2023 e em problemas genéricos de DataOps. [Referências e proveniência](docs/05-referencias.md). Licença [MIT](LICENSE) para código e documentação próprios; marcas e certificado permanecem de seus titulares.
