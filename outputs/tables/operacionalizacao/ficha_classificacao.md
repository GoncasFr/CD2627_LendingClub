# Ficha técnica: logistica (classificacao)

- **Alvo:** desfecho em 3 classes: 0 Good standing, 1 At risk, 2 Default; p_mau = p_1 + p_2
- **Momento da previsão:** Concessão: depois da precificação (grau, sub-grau, taxa e prestação conhecidos) e antes do financiamento.
- **Treino:** 1 036 660 empréstimos emitidos de 2013-01 a 2016-12
- **Teste:** 249 789 empréstimos emitidos de 2017-01 a 2018-12
- **Hiperparâmetros:** `{"C": 7.409352260173368, "class_weight": "balanced"}`

## Desempenho no teste (IC 95% por bootstrap)

| Métrica | Valor | IC 95% |
|---|---|---|
| accuracy | 0,5085 | 0,5066–0,5104 |
| precision_macro | 0,4263 | 0,4244–0,4284 |
| recall_macro | 0,4468 | 0,4440–0,4493 |
| f1_macro | 0,3907 | 0,3886–0,3928 |
| precision_micro | 0,5085 |  |
| recall_micro | 0,5085 |  |
| f1_micro | 0,5085 | 0,5066–0,5104 |
| precision_c0 | 0,8276 |  |
| recall_c0 | 0,5808 |  |
| f1_c0 | 0,6826 |  |
| precision_c1 | 0,1432 |  |
| recall_c1 | 0,5284 | 0,5222–0,5332 |
| f1_c1 | 0,2253 |  |
| precision_c2 | 0,3082 |  |
| recall_c2 | 0,2310 | 0,2273–0,2354 |
| f1_c2 | 0,2641 |  |
| auc_macro | 0,6587 | 0,6569–0,6608 |

- **Validação cruzada temporal** (f1_macro; folds 1, 2, 3, 4; amostra de 299 999 linhas): 0,3872 ± 0,0239 (média ± desvio-padrão entre folds)

- **auc bom vs mau teste:** 0,6974
- **taxa mau teste:** 0,2890
- **auc coorte madura:** 0,7019

## Entradas

- **Obrigatórias (11):** `loan_amnt`, `term`, `annual_inc`, `dti`, `purpose`, `home_ownership`, `fico_range_low`, `grade`, `sub_grade`, `int_rate`, `installment`
- **Opcionais (61):** imputadas como no treino se faltarem.
- **Proibidas (38):** o pedido é recusado se as trouxer. Entre elas: `loan_status`, `collection_recovery_fee`, `debt_settlement_flag`, `debt_settlement_flag_date`, `deferral_term`, `hardship_amount`, `hardship_dpd`, `hardship_end_date`, `hardship_flag`, `hardship_last_payment_amount`, ...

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

- Separa bons de maus com AUC ≈ 0,70 (da mesma ordem na coorte madura), mas quase não distingue At risk de Default.
- As probabilidades estão descalibradas e as proporções das classes mudam com o tempo: recalibrar com dados recentes antes de usar limiares absolutos.
- Treinado só com empréstimos já resolvidos em março de 2019; a exclusão dos Current não é neutra (análise de sensibilidade B).
- Equidade: por região sem diferenças relevantes; os arrendatários bons são marcados como maus mais vezes (efeito da taxa base). Não há atributos protegidos para uma auditoria completa.
- Viés de seleção: só aprendeu com empréstimos aceites (8–15% dos pedidos); não há desfechos dos recusados. Não usar para aprovar pedidos fora do domínio dos dados de treino (aviso 'fora_do_dominio') nem para avaliar um alargamento da política sem uma experiência controlada.
- É um apoio à decisão, não uma decisão automática.

## Domínio de validade

O modelo só viu pedidos aceites pela LendingClub. Um pedido fora destes intervalos (onde estão 99,8% dos empréstimos de treino) é pontuado com o aviso `fora_do_dominio`.

| Variável | Mínimo | Máximo |
|---|---|---|
| loan_amnt | 1 000 | 40 000 |
| annual_inc | 10 673 | 550 000 |
| dti | 0,43 | 46,14 |
| fico_range_low | 660 | 825 |
| revol_util | 0 | 103 |
| int_rate | 5,32 | 29,49 |
| installment | 33,21 | 1 336 |
- **term:** 36, 60
- **purpose:** car, credit_card, debt_consolidation, educational, home_improvement, house, major_purchase, medical, moving, other, renewable_energy, small_business, vacation, wedding
- **home_ownership:** ANY, MORTGAGE, OWN, RENT

## Versões

python 3.12.3, numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, joblib 1.6.0

_Gerada em 2026-12-26._
