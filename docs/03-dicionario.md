# Dicionário de dados

A granularidade é uma linha por execução sintética. Todo o ano de 2023 é fictício, com 18 execuções por dia em seis famílias genéricas e horários planejados.

| Campo | Tipo | Disponível no início? |
|---|---|---|
| run_id | string | Identificador, não utilizado como feature |
| started_at | datetime ISO | Sim, data de corte |
| family | categoria | Sim |
| weekday, month, planned_hour | inteiros | Sim |
| rows_millions | decimal | Estimativa simulada de volume planejado, não contagem pós-execução |
| predecessor_delay_min | decimal | Atraso conhecido anterior ao início |
| queue_depth | inteiro | Fila simulada no início |
| cluster_load | decimal | Carga simulada no início, de 0 a 1 |
| sla_min | inteiro | Limite conhecido |
| duration_min | decimal | **Não**; resultado |
| sla_breach | binário | **Não**; alvo, duration_min > sla_min |
| failed | binário | **Não**; resultado separado, não é o alvo |

O gerador usa distribuições e regras arbitrárias de duração, ruído, crescimento gradual de pressão e sazonalidade semanal. A prevalência de violações é intencionalmente alta em um cenário de estresse: 59,9% treino, 70,7% validação, 74,6% teste. Isso não representa taxa típica de incidentes reais. O processo gerador favorece associações previsíveis; métricas não se transferem para produção.

## Produtos

- `pipeline_runs.csv`: base de 6.570 execuções.
- `analytics.sqlite`: tabela analítica e índices.
- `test_predictions.csv`: predições fora da amostra, rótulo real, alert e priority.
- `forecast_holdout.csv`: valores observados e duas previsões fixas.
- `ols_summary.csv`: associações, intervalos de confiança e p-valores (não causais).
- `rl_policy.csv`: tabela Q e política em quatro estados.
- `metrics.json`: relatório, divisões, hash, métricas e versões.

O campo risk_probability é estimativa de modelo, não uma probabilidade necessariamente calibrada para dados reais.
