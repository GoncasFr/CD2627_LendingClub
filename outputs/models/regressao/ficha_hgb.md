# Ficha técnica: hgb (regressao)

- **Alvo:** int_rate (taxa de juro, p.p.)
- **Momento da previsão:** Pré-precificação: candidatura submetida, antes de a LendingClub atribuir grau e taxa de juro.
- **Treino:** 1 669 524 empréstimos emitidos de 2013-01 a 2017-12
- **Teste:** 495 242 empréstimos emitidos de 2018-01 a 2018-12
- **Hiperparâmetros:** `{"l2_regularization": 7.413766946115141, "learning_rate": 0.028531163841435895, "max_iter": 800, "max_leaf_nodes": 63, "min_samples_leaf": 200}`

## Desempenho no teste (IC 95% por bootstrap)

| Métrica | Valor | IC 95% |
|---|---|---|
| mae | 2,8659 | 2,8583–2,8726 |
| rmse | 3,8327 | 3,8222–3,8418 |
| r2 | 0,4462 | 0,4440–0,4482 |

- **Validação cruzada temporal** (rmse; folds 1, 2, 3, 4, 5, 6; amostra de 299 999 linhas): 3,3486 ± 0,3691 (média ± desvio-padrão entre folds)

## Entradas

- **Obrigatórias (7):** `loan_amnt`, `term`, `annual_inc`, `dti`, `purpose`, `home_ownership`, `fico_range_low`
- **Opcionais (57):** imputadas como no treino se faltarem.
- **Proibidas (44):** o pedido é recusado se as trouxer. Entre elas: `grade`, `installment`, `int_rate`, `sub_grade`, `verification_status`, `verification_status_joint`, `loan_status`, `collection_recovery_fee`, `debt_settlement_flag`, `debt_settlement_flag_date`, ...

## Pré-processamento gravado

- **features:** FeatureEngineer (rácios e flags determinísticos, ver feature_catalog.csv)
- **omissos de nunca ocorreu:** mths_since_last_delinq, mths_since_last_record, mths_since_last_major_derog, mths_since_recent_bc_dlq, mths_since_recent_revol_delinq, mths_since_recent_inq
- **montantes:** log1p -> mediana -> corte nos quantis 0,5%/99,5% -> padronização
- **contagens:** log1p -> mediana -> padronização
- **continuas:** mediana -> corte nos quantis -> padronização
- **categorias:** omisso = 'Desconhecido' -> one-hot (categorias com < 0,5% agrupadas)
- **indicadores de omisso:** uma coluna 0/1 por variável numérica com omissos no treino
- **aprendido em:** treino completo da tarefa (gravado em preprocessador.joblib)

## Limites

- Explica cerca de 45% da variação da taxa (R² 0,446 em 2018): o resto é a política de preços da LendingClub, que não está nos dados do candidato.
- Deriva temporal: no 2.º semestre de 2018 passa a subestimar a taxa (cerca de −0,5 p.p.) e o erro sobe. É preciso monitorizar e retreinar com dados recentes.
- Erra mais nos graus extremos: sobrestima o A e subestima muito o G.
- Válido para pedidos como os de 2013–2017 (mesmo esquema de bureau); não usar para outros produtos ou mercados.
- Viés de seleção: só aprendeu com os pedidos que a LendingClub aceitou (8–15% do total). Fora do domínio dos dados de treino (aviso 'fora_do_dominio') a previsão é uma extrapolação.

## Domínio de validade

O modelo só viu pedidos aceites pela LendingClub. Um pedido fora destes intervalos (onde estão 99,8% dos empréstimos de treino) é pontuado com o aviso `fora_do_dominio`.

| Variável | Mínimo | Máximo |
|---|---|---|
| loan_amnt | 1 000 | 40 000 |
| annual_inc | 10 000 | 600 000 |
| dti | 0,37 | 76,4 |
| fico_range_low | 660 | 830 |
| revol_util | 0 | 102,7 |
- **term:** 36, 60
- **purpose:** car, credit_card, debt_consolidation, educational, home_improvement, house, major_purchase, medical, moving, other, renewable_energy, small_business, vacation, wedding
- **home_ownership:** ANY, MORTGAGE, NONE, OWN, RENT

## Versões

python 3.12.3, numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, joblib 1.6.0

_Gerada em 2026-12-26._
