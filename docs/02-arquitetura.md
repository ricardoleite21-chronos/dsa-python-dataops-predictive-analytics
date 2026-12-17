# Arquitetura e escopo

```mermaid
flowchart LR
    A[Gerador sintético] --> B[Validação de esquema e regras]
    B --> C[Pandas / SQLite / EDA]
    C --> D[OLS descritivo]
    B --> E[Divisão temporal]
    E --> F[Fit em treino]
    F --> G[Seleção e limiares na validação]
    G --> H[Teste cronológico]
    B --> I[Forecast diário]
    J[MDP fictício] --> K[Q-learning]
    H --> L[JSON, CSV e dashboard Streamlit]
    I --> L
    K --> L
```

## Problema

Estimar, no início de uma execução, a possibilidade de duração acima do SLA definido. O assistente é de análise e não tem conectores, autenticação ou permissões de execução. O foco é explicar o risco e ordenar registros já pontuados para revisão humana. O indicador de falha é apenas descritivo, não é o alvo da classificação. Minutos acumulados do forecast não são tempo de relógio e não equivalem à disponibilidade do cluster.

## Separação cronológica

Treino: primeiros 255 dias. Validação: 55 dias. Teste: 55 dias. A transformação (OneHotEncoder e StandardScaler) é ajustada exclusivamente no treino. Variáveis de resultado e IDs são excluídos das features. Os candidatos são baseline de prevalência, logística, Random Forest e MLP. Escolha por AP da validação; limiar F2 também na validação. A previsão usa histórico anterior ao holdout de 28 dias e nenhuma exógena futura. O estudo OLS usa amostra completa por ser descritivo e não tem pretensão de previsão.

MLP utiliza 2 camadas ocultas densas (24/12 neurônios, ReLU), sigmoid, Adam, 12 épocas com mini-batches. A regressão logística foi selecionada na execução apresentada. Não persistimos pesos ou pickles: a avaliação é reproduzível executando o CLI. O dashboard lê somente artefatos CSV/JSON, não fornece pontuação online para novos dados.

## Dois níveis de decisão

O limiar F2 prioriza recall, podendo produzir muitos alertas. Como alternativa de análise, o percentil 70 da distribuição de probabilidades na validação produz uma faixa de prioridade. Sua inclusão após a primeira execução deve ser entendida como análise exploratória de política; o limiar e os modelos não são ajustados ao teste. O volume em teste pode variar devido ao drift, e nenhum alerta é reparo automático.

Produção exigiria validação com dados autorizados, histórico de disponibilidade de cada feature, backtesting por período, calibração, limites de alertas, monitoramento de drift, revisão de falsos negativos e aprovações operacionais. Não houve integração com PowerCenter, Databricks ou qualquer infra real.
