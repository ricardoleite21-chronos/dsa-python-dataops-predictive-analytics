# Relatório de qualidade e interpretação

## Execução real local

Python 3.12, NumPy 2.3.5, Pandas 2.2.3, Scikit-Learn 1.8.0, Statsmodels 0.14.6, TensorFlow CPU 2.21.0 e Streamlit 1.68.0.

| Evidência | Resultado |
|---|---:|
| Dataset | 6.570 registros sintéticos, 365 dias |
| IDs únicos / nulos | 6.570 / 0 |
| Consultas SQL | 5/5 |
| Classificadores | 4/4 |
| Modelos de forecast | 2/2 |
| Políticas no MDP | 4 |
| Testes unitários / integração (incl. AppTest) | 32/32 |
| Notebooks originais | 6/6 células verificadas em Python direto |

## Classificação (teste, 990 execuções)

| Modelo | AP validação | AP teste |
|---|---:|---:|
| Prevalência | 0,7071 | 0,7465 |
| Logística (selecionado) | 0,9369 | 0,9538 |
| Random Forest | 0,9295 | 0,9383 |
| TensorFlow MLP | 0,9366 | 0,9515 |

AP (average precision) resume a curva precisão-recall e depende da prevalência; não é accuracy. Foi usada para escolher o modelo na validação. O teste tem 739 violações e 251 não violações, com prevalência de 74,6%. Logística: ROC AUC de 0,8751 e Brier 0,1194. A rede neural não foi selecionada; complexidade não garante melhoria.

### Política de alertas

| Indicador | F2 amplo (validação) | Prioridade (P70 na validação) |
|---|---:|---:|
| Limiar | 0,200 | 0,923 |
| Alertas no teste | 943/990 | 366/990 |
| Precisão | 77,9% | 98,1% |
| Recall | 99,5% | 48,6% |
| Falsos negativos | 4 | 380 |
| Falsos positivos | 208 | 7 |

Prioridade não substitui a cobertura ampla; o número total de alertas é muito alto e o limite P70 não garante quota no teste. A segunda política foi acrescentada após a primeira avaliação para demonstrar o trade-off; não constitui validação independente de business policy. As métricas vêm de um processo artificial e não garantem generalização.

## Forecast (28 dias)

| Modelo | MAE (min) | MAPE |
|---|---:|---:|
| Referência sazonal semanal | 101,90 | 6,53% |
| Holt-Winters | 88,93 | 5,72% |

Redução observada de MAE de aproximadamente 12,7% no holdout específico, não uma melhoria de desempenho operacional. Nenhum dos modelos foi otimizado com o holdout.

## Q-learning

Ambiente de quatro estados (fila e risco binários), ações monitorar/priorizar, custo sintético de prioridade de 0,65 e penalidade de violação de 4. Políticas avaliadas em 200 episódios de 40 decisões, seeds distintas de treino. Recompensa média por episódio: monitorar -53,10; priorizar tudo -42,92; regra de risco -42,06; Q-learning -38,09. Recompensa maior é melhor conforme função artificial; não é retorno financeiro nem política pronta para implantação.

## Evidências

[metrics.json](../examples/run/metrics.json) · [resultado dos testes](../examples/test-results.txt) · [verificação dos notebooks](../examples/notebook-results.txt) · [predições](../examples/run/test_predictions.csv) · [forecast](../examples/run/forecast_holdout.csv).

O Streamlit passou por AppTest de carregamento e filtros; não foi conferido visualmente em navegador. A execução do kernel Jupyter foi bloqueada pela infraestrutura (sockets); as seis sequências de células foram executadas diretamente com Python, capturando outputs reais e validando o formato nbformat. Docker e GitHub Actions foram configurados, não executados. Pequenas diferenças de ponto flutuante em TensorFlow e hardware podem alterar métricas. Métricas tabulares representam uma execução específica.

Análise estática Ruff e formatação do código Python executadas; veja [lint](../examples/lint-results.txt). O executor direto dos notebooks roda apenas as células originais definidas no próprio script; nunca execute notebooks de origem não confiável.
