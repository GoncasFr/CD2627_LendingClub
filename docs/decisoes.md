# Registo de Decisões Metodológicas

Este ficheiro regista cada decisão analítica do projeto, a evidência que a
sustenta e as alternativas rejeitadas. Serve de fonte para o relatório final
(o enunciado exige "justify all analytical choices").

Evidência: tabelas em `outputs/profiling/` geradas por `src/profiling.py`.

---

## D0. Factos de base apurados no profiling (20/12/2026)

| Facto | Valor | Fonte |
|---|---|---|
| Linhas do ficheiro accepted | 2 260 701 (33 linhas de rodapé sem dados) | `profiling_report.txt` |
| Empréstimos válidos | 2 260 668, emitidos de 2007-06 a 2018-12 | idem |
| Data da fotografia (snapshot) do `loan_status` | **março de 2019** (moda de `last_pymnt_d` e `last_credit_pull_d` nos Current = 2019-03; `next_pymnt_d` = 2019-04) | idem |
| IDs duplicados / linhas duplicadas | 0 / 0 | idem |
| `member_id` | 100% omisso → mutuários repetidos não identificáveis (limitação) | idem |
| FICO mínimo | 610 no ficheiro completo, mas só em 2007–2008 (489 empréstimos, 487 deles fora da política de crédito). **Na coorte 2013–2018 o mínimo é 660 e não há nenhum abaixo** (truncatura estrita; revisto em 26/12/2026, ver nota abaixo) | `accepted_column_profile.csv` e verificação de 26/12/2026 |
| Bloco de ~25 colunas de bureau (`tot_cur_bal`, `mo_sin_*`, `num_*`, ...) | 100% omisso 2007–2011, 52% em 2012, 0% desde 2013 | `accepted_missing_by_year.csv` |
| Bloco B (14 colunas: `all_util`, `il_util`, `inq_last_12m`, ...) | existe apenas desde 2016 | idem |
| `sec_app_*` | existe apenas desde 2017 | idem |
| Classe "At risk" (Late/Grace) em vintages maduras | ≈ 0% (estado transitório) | `accepted_maturity_by_vintage.csv` |
| Ficheiro rejected | 27 648 741 linhas; Risk_Score omisso em 66,9% + 86 754 zeros | `profiling_report.txt` |


**Revisão do FICO mínimo (26/12/2026).** A nota inicial ("610, não existe
truncatura estrita em 660") vinha do perfil do ficheiro completo. A figura
A3 mostrou que, na coorte, o FICO começa exatamente em 660. Verificação:
mínimo = 660 e zero empréstimos abaixo de 660 em regressao_treino,
regressao_teste, classificacao_treino e classificacao_teste. No ficheiro
completo, os 489 empréstimos com FICO < 660 são todos de 2007 (2 dentro e
160 fora da política de crédito) e de 2008 (327, todos fora da política).
Consequências: o FICO é truncado à esquerda na coorte (os testes de
hipóteses já usavam postos); os modelos nunca viram FICO < 660, pelo que
esses candidatos ficam fora do domínio de validade (Fase 6);
fico_margin_over_cutoff seria exatamente fico − 660.

---

## D1. Início da coorte de modelação: janeiro de 2013

- **Decisão:** usar apenas empréstimos emitidos a partir de 2013-01-01.
- **Razão:** antes de 2013 cerca de 25 colunas de bureau não eram recolhidas
  (omissos estruturais). Imputá-las equivaleria a inventar dados.
- **Custo:** perdem-se ≈ 96 mil empréstimos (4,2%).
- **Limitação a declarar:** o treino não inclui a recessão de 2007–2009; o
  modelo foi treinado num período de expansão económica.
- **Rejeitado:** imputar com flag de "não recolhido" (a flag confunde-se com a
  época) e eliminar as colunas (perda de variáveis muito informativas).

## D2. Bloco B e `sec_app_*` excluídos dos modelos

- **Decisão:** excluir as 14 colunas do Bloco B e os campos `sec_app_*`.
- **Razão:** não existem antes de 2016/2017; incluí-los obrigaria a cortar a
  coorte em 2016, eliminando a análise de classificação madura.
- **Opcional (Parte 2):** experiência de "regressão alargada" (2016+) para medir
  o ganho de informação face à perda de histórico.

## D3. Coortes e cortes temporais por tarefa (snapshot 2019-03-31)

| Tarefa | Coorte | Treino/desenvolvimento | Teste final |
|---|---|---|---|
| Regressão (`int_rate`) | 2013-01 a 2018-12, **inclui Current** | 2013–2017 | 2018 |
| Classificação principal (3 classes) | 2013-01 a 2018-12, sem Current | 2013–2016 | 2017–2018 |
| Classificação complementar (binária, madura) | prazo terminado até 2018-12 (36 m emitidos até 2015-12; 60 m até 2013-12); Fully Paid vs Charged Off/Default | 2013–2014 | 2015 |
| Clustering de mutuários | treino da classificação | amostra | — |
| Clustering de estados | accepted + rejected agregados por estado, 2013–2018 | — | — |

- **Validação cruzada:** folds por **semestre** em janela crescente dentro do
  treino (6 folds na regressão, 4 na classificação, 2 na madura). Com anos, a
  classificação teria só 2 folds, pouco para reportar média e variação.
- **Revisão (21/12/2026): margem de 3 meses na coorte madura.** Sem margem,
  6 889 empréstimos com a última prestação no mês da fotografia eram
  excluídos por ainda estarem "Current" (sobretudo bons pagadores), o que
  inflacionava o default (teste: 15,18% → 14,89%). Com margem, só 157 ficam
  de fora. Nota: o treino maduro tem 60 m (2013) e o teste só 36 m (2015);
  comparar também só 36 m na Fase 5.
- **Enquadramento honesto:** a classificação principal é uma "validação
  out-of-time numa fotografia única", não um backtest histórico (os rótulos
  de treino só são observados em 2019-03). O enviesamento por acompanhamento
  desigual é quantificado pela análise complementar madura.
- **Exclusões:** 33 linhas de rodapé; 2 749 "Does not meet the credit policy"
  (aprovados fora da política de crédito normal).

## D4. Geografia e profissão fora dos modelos

- **Decisão:** `addr_state`, `zip_code` e `emp_title` não entram nos modelos.
  Cria-se a flag `has_emp_title`.
- **Razão:** o enunciado pede que a geografia seja tratada como questão de
  equidade separada (proxies de etnia/rendimento); `emp_title` tem 512 mil
  valores de texto livre.
- **Usos de `addr_state`:** análise de equidade (Fase 5) e clustering de estados.

## D5. `verification_status` apenas na classificação

- **Decisão:** excluído na regressão (pré-precificação), incluído na
  classificação (originação).
- **Razão:** não é demonstrável que a verificação de rendimento exista antes da
  atribuição da taxa; em caso de dúvida o enunciado manda excluir.

## D6. Limpeza determinística (aplicável antes da partição)

- `dti` ∈ {−1, 999} → omisso (137 casos); `annual_inc` = 0 → omisso (1 667).
- 999 em `mo_sin_old_il_acct` / `mo_sin_old_rev_tl_op` → omisso (2 + 1 casos:
  afinal raro, não um código generalizado).
- 9 999 999 em `tot_hi_cred_lim` / `total_rev_hi_lim` → omisso (14 + 3).
- `policy_code` (constante) removida.
- Rejected (2013–2018): Risk_Score = 0 → omisso (34 240); DTI em texto →
  número; DTI = −1 → omisso (1 183 230); montante ≤ 0 → omisso (1 286).
- Transformações aprendidas (imputação, clipping de extremos, escalas,
  codificação) ficam no pipeline e são ajustadas só no treino de cada fold.

---

## Números finais das coortes (execução de 21/12/2026)

| Coorte | Treino | Teste | Alvo treino | Alvo teste |
|---|---|---|---|---|
| Regressão | 1 669 524 (2013–2017) | 495 242 (2018) | int_rate 13,21 ± 4,77 | 12,73 ± 5,15 |
| Classificação | 1 036 660 (2013–2016) | 249 789 (2017–2018) | 79,13 / 0,97 / 19,89 % | 71,10 / 9,67 / 19,23 % |
| Madura | 297 374 (2013–2014) | 283 026 (2015) | default 14,57 % | default 14,89 % |

Fluxo: 2 260 701 linhas → −33 rodapé → −2 749 exceções de política →
2 257 919 → −93 153 anteriores a 2013 → 2 164 766 (regressão) →
−878 317 Current → 1 286 449 (classificação). Rejected 2013–2018: 26 893 250.

## D7. Features novas (versão inicial: 12 + 14; revista em D9)

- Catálogo completo em `outputs/tables/feature_catalog.csv` (origem, fórmula,
  razão, omissos, elegibilidade).
- **Rendimento e DTI efetivos:** nos pedidos conjuntos usa-se o valor
  conjunto; nos individuais, o próprio (nunca zero).
- Definições confirmadas no dicionário da LendingClub: `dti` exclui hipoteca e
  o empréstimo pedido; `total_bal_ex_mort` exclui hipoteca.
- **Mantidas da versão intercalar (corrigidas):** loan_to_income e
  revol_bal_to_income (sem +1 no denominador), open_to_total_acc_ratio,
  credit_history_years (versão por tarefa), avg_revolving_balance (antes
  revol_bal_per_open_acc, agora só contas rotativas).
- **Substituídas:** dti_with_loan → dti_post_loan (unidades misturadas);
  credit_cushion → nonmortgage_debt_to_income + mortgage_debt_share (o total
  incluía hipotecas e tinha escala de milhões).
- **Removidas:** fico_margin_over_cutoff (na coorte é exatamente fico − 660, uma deslocação do FICO sem informação nova),
  revol_util_over_100 (0,4%, árvores encontram o limiar), inq_velocity e
  inq_to_open_acc_ratio (redundantes/fracas), delinq_per_credit_year
  (misturava janela de 2 anos com a carreira toda).
- **Novas:** disposable_income_monthly, nonmortgage_debt_to_income,
  mortgage_debt_share, avg_card_limit, recent_accounts_share,
  adverse_records_total, has_emp_title, installment_to_disposable.
- **Regressão sem installment:** dti_post_loan e installment_to_disposable só
  na classificação (o enunciado proíbe rácios derivados de installment).
- Idade do crédito: regressão = mo_sin_old_rev_tl_op / 12 (sem issue_d);
  classificação = issue_d − earliest_cr_line.

## D8. Pipeline de pré-processamento (transformações aprendidas)

- Tudo dentro de um `Pipeline` sklearn; ajustado só no treino de cada fold.
- Ramos: nunca (mths_since_*: flag + máximo do treino), montantes (log →
  mediana → clipping p0,5/p99,5 → z-score), contagens (log → mediana →
  z-score, **sem clipping**: zero-inflacionadas, p99 = 0 em várias),
  contínuas (mediana → clipping → z-score), flags, indicadores de omisso,
  categorias (one-hot; < 0,5% agrupadas).
- Substituídas por versões derivadas: term → term_60, emp_length →
  emp_length_years, application_type → is_joint, grade/sub_grade → ordinais.
- Descartada: fico_range_high (= fico_range_low + 4).
- Resultado: 115 colunas na regressão, 126 na classificação, 0 omissos.
- Revisão: disposable_income_monthly passou para "montantes" (máximo de
  9,17 M$/mês na regressão: precisa de log).

---

## D9. Revisão das features após o diagnóstico empírico (EDA, figura D2)

- **Critério definido antes de ver os dados:** uma feature com |Spearman| > 0,95
  com uma coluna de origem não acrescenta informação e sai.
- `disposable_income_monthly` sai dos modelos (ρ = 0,974 com annual_inc);
  continua a ser calculada por dentro para installment_to_disposable.
- `credit_history_years` sai da regressão: lá seria mo_sin_old_rev_tl_op / 12,
  mera mudança de escala (ρ idêntico: −0,1501). Fica na classificação
  (calculada a partir de issue_d; ρ = 0,89 com a original).
- Novas: `revol_limit_to_income` (total_rev_hi_lim / rendimento) e
  `loan_to_revol_limit` (loan_amnt / total_rev_hi_lim), a validar no D2.
- Resultado: 12 features na regressão, 15 na classificação.
- Destaques do D2: na classificação, loan_to_income (AUC 0,597) é a melhor
  variável fora das de preço (FICO 0,588; dti 0,577); dti_post_loan (0,595) e
  installment_to_disposable (0,591) superam o dti original. Na regressão,
  loan_to_income (0,257), recent_accounts_share (0,250) e avg_card_limit
  (0,242) estão entre as 10 mais associadas a int_rate.
- Fracas: has_emp_title (ρ = 0,009; AUC 0,510), avg_revolving_balance.

## Resultados da EDA (etapa 3, 21/12/2026)

**Confirmado**
- A1: bloco de bureau completo em 2013, Bloco B em 2016, sec_app em 2017;
  mths_since_* com 50–90% de omissos = "nunca aconteceu".
- B2: **sub_grade explica 96,2% da variância de int_rate (η²)** → prova de
  porque é proibido na regressão.
- E3: teto de loan_to_income 0,45 (2013) → 0,50 (2014–meados 2017) → 0,55 →
  1,2 (fim de 2017); historial mínimo exatamente 3,00 anos (regra da LC).
- E1: política de preços mudou em 2016: graus D–G sobem muito (G 25% → 31%),
  A–C estáveis. O teste da regressão (2018) vem logo depois → deriva esperada.
- C2: relação monótona do default com dti, FICO, loan_to_income, dti_post_loan.

**Descobertas novas**
- **B3: o enviesamento de acompanhamento existe DENTRO do treino.** Default
  sobe de 15,6% (2013S1) para 24% (2016S2) e At risk de 0% para 3,4%, apesar
  de a carteira melhorar (E2: grau A de 13% para 18%). Causa: vintages
  recentes só têm resolvidos os desfechos rápidos. A coorte madura (default
  estável 14,6–14,9%) confirma que é artefacto. Consequência: métricas vão
  variar entre folds da CV.
- C3: efeito do prazo (60 m: 33% vs 36 m: 16% de default) está inflacionado
  pelo mesmo artefacto (60 m menos maduros).
- C4: At risk quase indistinguível de Default em todas as variáveis →
  esperar confusão entre estas classes na Parte 2.
- D1: famílias quase duplicadas (open_acc ≈ num_sats; dti ≈ dti_joint;
  annual_inc ≈ annual_inc_joint; utilização; limites) → problema para kNN.
- F2: a mudança do Risk_Score em 05/11/2013 não aparece como salto nas
  medianas; H4 mantém a janela documentada por rigor.
- F3: estados com menos aprovação tendem a ter mais default → geografia
  associada ao risco (justifica D4 e a análise de equidade).

**Redução de dimensionalidade (G1, G2; amostra estratificada de 50 000)**
- G1 PCA: 83 colunas numéricas, mas 80% da variância em 19 componentes e
  90% em 29 → confirma a redundância da D1.
  PC1 (13,9%) = "dimensão da vida de crédito" (total_rev_hi_lim, num_sats,
  open_acc, num_op_rev_tl, revol_bal); PC2 (10%) = "historial de atrasos"
  (mths_since_* e flags _never). Classes totalmente sobrepostas em PC1×PC2
  (silhueta −0,003): não há separabilidade linear.
- G2 UMAP (sobre 30 componentes do PCA, n_neighbors 15, min_dist 0,1): ilhas
  bem definidas, mas silhuetas ≤ 0 para classe (−0,048), prazo (−0,010) e
  grau (−0,083). **A interpretação do relatório intercalar ("filamentos
  causados pelo prazo") não é suportada.**
- Hipótese testada: as ilhas seguem o nº de eventos "nunca aconteceu" (0–6).
  Silhueta +0,061, a única positiva, e correspondência visual forte (ilha
  grande = 5–6 "nunca"; ilhas inferiores = 0–2). **Parcialmente confirmada:**
  a estrutura não linear organiza-se pelo historial de atrasos; a contagem
  simplifica combinações específicas de flags.

**Hipóteses (Holm; todas significativas, distinguem-se pelo efeito)**
| | Efeito [IC 95%] | Magnitude |
|---|---|---|
| H1 DTI → default | r = 0,161 [0,152; 0,169] | pequeno |
| H2 finalidade → default | V = 0,045 [0,040; 0,052] | desprezável (global; small_business 29% vs car 15% em grupos pequenos) |
| H3 montante aceites vs rejeitados | r = 0,216 [0,200; 0,231] | pequeno; **rejeitados pedem menos** |
| H4 pontuação → rejeição | r = −0,604 [−0,619; −0,588] | grande |
| H5 60 m → taxa | d = 0,92 [0,91; 0,94] | grande (não causal: mais graus de risco) |
| H6 FICO → default | r = 0,180 [0,172; 0,188] | pequeno |

## Pendentes para a Parte 2
Estado no fim da Parte 2: tratados, exceto o treino da regressão só com os
anos recentes, as flags de omisso das colunas com 1–2 omissos e a
"regressão alargada" (opcionais; ficam como trabalho futuro).
- Clustering de estados: usar o período 2013–2016
  (states_aggregates_2013_2016.csv), não o de 2013–2018 da etapa 1.
- kNN: remover duplicados (D1) ou usar componentes do PCA (~20 dimensões
  reais, G1); as 12 colunas do ramo "nunca" dominam a geometria (G2):
  comparar PCA vs. reduzir o peso desse ramo.
- Clustering de mutuários: sobre as mesmas colunas, o algoritmo vai
  "descobrir" as ilhas do historial de atrasos (G2); escolher conscientemente
  as colunas e interpretar os clusters à luz desta figura.
- Regressão: testar treino só com anos recentes (mudança de preços em 2016,
  de tetos em 2017).
- CV da classificação: reportar métricas por fold (B3).

- Flags de omisso para colunas com 1–2 omissos: avaliar se compensam.
- Coorte madura: comparar também só 36 meses.
- Opcional: "regressão alargada" com o Bloco B (2016+).

## D10. Protocolo de avaliação da Parte 2 (22/12/2026)
- Afinação numa amostra do treino (~300 mil linhas), estratificada por
  semestre (e por classe na classificação): mantém as proporções temporais
  e de classes do treino completo (`tuning_sample`).
- Validação cruzada temporal `PeriodExpandingCV` (semestres); modelos caros
  (kNN, MLP) só nos 2 folds mais recentes.
- Pesquisa aleatória (~20 configurações/modelo), reprodutível (semente 42),
  com registo CSV linha a linha e retoma automática; uma configuração com
  erro fica registada e não pára a corrida.
- Critério de seleção fixado antes de ver o teste: **RMSE** na regressão
  (penaliza mais os erros grandes de taxa) e **F1 macro** na classificação
  (dá o mesmo peso à classe rara At risk; a exatidão seria dominada pela
  classe Good standing).
- Teste usado uma única vez por modelo final; IC a 95% por bootstrap
  (200 reamostragens) e bootstrap emparelhado para comparar dois modelos.
- Métricas por classe guardadas (precisão, sensibilidade, F1 por classe),
  além das macro/micro, AUC um-contra-todos e exatidão.

## D11. kNN implementado de raiz (22/12/2026)
- Duas estruturas próprias em NumPy: árvore k-d (em arrays, corte pela
  mediana da dimensão de maior amplitude, poda pela distância ao
  hiperplano) e pesquisa exata por blocos vetorizados
  (‖q−x‖² = ‖q‖² + ‖x‖² − 2q·x, `argpartition`).
- Validadas contra força bruta simples e contra o kNN do scikit-learn
  (só nos testes; o modelo não usa bibliotecas de kNN).
- Medição (200 mil pontos de referência, 2 000 consultas, k = 31):
  d = 3 → árvore k-d 0,5 s vs. blocos 4,0 s; d = 20 → blocos 4,1 s,
  árvore k-d > 2 min (interrompida). Maldição da dimensionalidade: em
  ~20 dimensões a poda deixa de funcionar. **Decisão:** o kNN usa a
  pesquisa por blocos sobre ~20 componentes do PCA; a árvore k-d fica
  documentada como estrutura comparada (tabela de tempos no relatório).
- Pesos "uniform" e "distance" (1/d; um ponto idêntico decide sozinho).

## D12. Modelos, espaços de pesquisa e desequilíbrio de classes (22/12/2026)
- Modelos por tarefa: Dummy (baseline), linear (Ridge / logística),
  árvore de decisão, floresta aleatória (bagging), HistGradientBoosting
  (boosting), kNN próprio (PCA 10/20/30 comp. + pesquisa por blocos,
  200 mil pontos de referência), MLP em PyTorch (BatchNorm, ReLU,
  Dropout, AdamW, paragem antecipada nos 10% mais recentes do treino).
- Configurações: 20 (árvore, HGB), 12 (floresta, kNN, MLP; só os 2 folds
  mais recentes), 10 (linear), 2 (Dummy).
- Folds pré-processados uma vez (`FoldCache`): o pré-processamento é
  aprendido no treino de cada fold e reutilizado por todos os modelos
  (mesmo resultado que um Pipeline, sem repetir cálculos).
- Desequilíbrio: `class_weight` (None vs. balanced) é um hiperparâmetro na
  classificação — a pesquisa decide com o F1 macro. No kNN, pesos de
  classe nos votos; na MLP, pesos na entropia cruzada.
- Teste do pipeline: 91 testes automáticos; corrida completa (piloto,
  pesquisa, final, retoma) verificada em dados sintéticos.

## D13. Clustering (22/12/2026)
- Mutuários: amostra de 100 mil do treino da regressão, 19 variáveis de
  capacidade financeira (sem desfecho, sem preço, sem as 6 colunas
  "meses desde o último atraso" — evitar as "ilhas" do G2). K-Means e
  GMM (completa/diagonal), k = 2..10; silhueta, Calinski-Harabasz,
  Davies-Bouldin, BIC; estabilidade por ARI bootstrap. Validação externa:
  taxa de juro, graus A–B e taxa de default por grupo (variáveis não
  vistas pelo algoritmo).
- Estados: 2013–2016 (só treino), estados com ≥ 1000 aceites; aprovação,
  default, montante médio aceite e rejeitado; K-Means e Ward; ARI entre os
  dois como teste de robustez.
- k escolhido depois de ver os critérios (o script propõe o de maior
  silhueta, provisoriamente).
- `states_aggregates.csv` (2013–2018, incluía o período de teste) deixou
  de ser gerado pelo build_datasets.py.

## Resultados da Fase 4: corrida de 22/12/2026
Pesquisa: amostra de 300 mil linhas; modelos finais treinados no treino
completo (regressão 1 669 524 linhas / 115 colunas; classificação
1 036 660 / 128) e avaliados uma vez no teste (495 242 / 249 789).
Piloto estimou ~2,2 h; a pesquisa e os finais correram durante a noite na RTX 5070.

**Regressão (teste 2018; escolha por RMSE)**

| Modelo | MAE | RMSE | R² | RMSE na VC |
|---|---|---|---|---|
| HGB | 2,866 | 3,833 | 0,446 | 3,349 |
| Floresta | 2,940 | 3,910 | 0,424 | 3,849* |
| Ridge | 2,981 | 3,930 | 0,418 | 3,507 |
| MLP | 3,003 | 3,990 | 0,400 | 3,832* |
| Árvore | 3,070 | 4,080 | 0,373 | 3,743 |
| kNN | 3,298 | 4,355 | 0,285 | 4,358* |
| Dummy (mediana) | 4,129 | 5,150 | 0,000 | 4,869 |
(* só nos 2 folds mais recentes; não comparável diretamente com os
outros valores da VC.)

- Boosting ganha, mas o Ridge fica a 0,1 de RMSE: sem grau/sub-grau, ~45%
  da variação da taxa é explicável pelo perfil; o resto é política de preço.
- Teste pior do que a VC (3,83 vs 3,35): 2018 tem mais dispersão
  (dp 5,15 vs 4,77) e reflete a mudança de preços de 2016 (graus D–G).

**Classificação (teste 2017–2018; escolha por F1 macro)**

| Modelo | F1 macro | AUC macro | Exatidão | Sens. At risk | Sens. Default | F1 macro VC |
|---|---|---|---|---|---|---|
| MLP | 0,417 | 0,662 | 0,546 | 0,257 | 0,475 | 0,403* |
| Floresta | 0,398 | 0,659 | 0,572 | 0,067 | 0,605 | 0,417* |
| Logística | 0,391 | 0,659 | 0,509 | 0,528 | 0,231 | 0,387 |
| kNN | 0,388 | 0,582 | 0,550 | 0,164 | 0,392 | 0,370* |
| HGB | 0,371 | 0,630 | 0,471 | 0,414 | 0,296 | 0,414 |
| Árvore | 0,342 | 0,576 | 0,415 | 0,394 | 0,327 | 0,381 |
| Dummy (estratificado) | 0,321 | 0,500 | 0,602 | 0,009 | 0,200 | 0,332 |

- `class_weight="balanced"` ganhou em TODOS os modelos na pesquisa
  (F1 macro ~0,33 → ~0,39–0,41).
- A ordem mudou entre a VC e o teste: o HGB era o melhor na VC (0,414) e
  caiu para 0,371 no teste. Hipótese: um modelo mais complexo ajusta-se
  melhor a 2013–2016 e sofre mais com a mudança de distribuição (At risk
  1% → 10%; teste com seguimento curto). A confirmar com os IC.
- Os modelos dividem a classe "má" de formas muito diferentes: a logística
  apanha At risk (53%) mas pouco Default (23%), a floresta o contrário
  (7% / 60%). Coerente com a EDA (C4): At risk e Default são quase
  indistinguíveis na originação, por isso o modelo separa sobretudo
  "bom vs. mau" e a divisão entre as duas classes más é quase arbitrária.
  → reforça a análise binária (bom vs. mau) e a coorte madura.
- AUC ~0,66: separação modesta, esperada sem informação posterior à
  originação.

**Incidente:** na 1.ª corrida, o treino final da floresta (classificação)
falhou com um `IndexError` cujo índice era 2⁵⁶ + 882 548, um bit trocado na
memória durante o processamento paralelo, com a memória quase esgotada
(swap cheia). Depois de reiniciar, a mesma configuração treinou sem erro:
falha pontual, não um erro do código.

## D14. Protocolo da análise dos resultados (22/12/2026)
Revisão crítica da proposta inicial, antes de escrever o código:
1. **Escolha do modelo:** escolher "o melhor no teste" seria usar o teste
   para decidir (contra a D10). E a VC não comparava famílias em pé de
   igualdade: os modelos caros só tinham os 2 folds mais recentes. →
   Escolhe-se pela VC **nos folds comuns a todos** (os 2 mais recentes);
   o teste é só descritivo. Se a VC e o teste discordarem, discute-se no
   relatório (lição sobre a mudança de distribuição).
2. **Várias comparações:** bootstrap emparelhado (as mesmas 500
   reamostragens para todos os modelos) contra o escolhido, com valor-p e
   correção de Holm.
3. **Bom vs. mau:** P(mau) = P(At risk) + P(Default). Com class_weight
   balanced, as probabilidades não estão calibradas e escolher um limiar
   a olhar para o teste seria afinar no teste → só métricas sem limiar
   (AUC, precisão média, KS). Calibração e limiares → análise de mudança
   de proporções (complementar).
4. **Importância por permutação:** por VARIÁVEL ORIGINAL (categorias,
   indicador de omisso e flag "nunca" baralhados em conjunto); taxa, grau
   e sub-grau num só grupo ("preço"), porque são quase a mesma informação
   e, baralhadas separadamente, cada uma pareceria pouco importante.
   Medida numa amostra de 50 mil linhas do teste, 3 repetições; métrica
   RMSE (regressão) e AUC bom vs. mau (classificação). kNN excluído (cada
   previsão demora minutos). Importância ≠ causalidade.
5. **Acrescentado:** erro por trimestre de emissão (deriva temporal e
   seguimento mais curto no fim do teste) e AUC dentro de cada grau (o
   modelo acrescenta algo ao grau atribuído pela LendingClub?).
Limitação que esta análise NÃO resolve: o teste da classificação só tem
empréstimos já resolvidos em março de 2019 (seguimento curto) → coorte
madura nas análises complementares.

## Resultados da análise (analyze_results.py, 22/12/2026)
**Escolha pela VC nos folds comuns:** HGB nas duas tarefas.
- Regressão (folds 5–6): HGB 3,754; MLP 3,832; floresta 3,849; Ridge
  3,872. No teste o HGB também é o melhor (3,833); todas as diferenças
  são significativas (Holm), mas pequenas na prática: +0,077 (floresta),
  +0,098 (Ridge), +1,318 (Dummy). Com n = 495 mil, quase tudo é
  significativo → discutir o tamanho do efeito, não só o valor-p.
- Classificação (folds 3–4): HGB 0,4179 ≈ floresta 0,4171 (empate
  prático). No teste o HGB perde significativamente para a MLP (+0,045),
  a floresta (+0,027), a logística (+0,019) e o kNN (+0,017).
**Bom vs. mau (AUC):** logística 0,697; MLP 0,691; floresta 0,688; HGB
  0,687; kNN 0,629; árvore 0,627; Dummy 0,500. Os quatro melhores
  ordenam o risco quase igual → as diferenças no F1 macro vêm da REGRA
  DE DECISÃO (como repartem os maus entre At risk e Default), muito
  sensível à mudança de proporções (At risk 1% → 10%). O modelo mais
  simples (logística) é o melhor a separar bom de mau → argumento para a
  Fase 6 (explicabilidade com desempenho igual).
**Matrizes de confusão (R2):** a logística põe 48% dos Default em At
  risk (só 23% em Default), mas apanha 71% dos Default como "maus"; a
  floresta quase nunca prevê At risk (4–7%); a MLP é a mais equilibrada.
**Por grau (R5):** taxa de maus no teste sobe de ~10% (A) a ~55% (G).
  Dentro de cada grau, os melhores modelos têm AUC 0,59–0,67 (> 0,5):
  acrescentam informação ao grau, sobretudo no A (0,67). Árvore e kNN
  acrescentam pouco (0,52–0,57). Atenção: taxas de maus do teste
  inflacionadas pelo seguimento curto (28,9% no teste, ~21% no treino).
**Importância (R6):**
- Regressão (HGB): term_60 (+0,77 de RMSE), fico_range_low (+0,52),
  dti_joint (+0,18; nos empréstimos individuais é o próprio dti, porque
  foi preenchido com o valor individual → na prática é "o DTI"), purpose,
  percent_bc_gt_75, bc_open_to_buy. Coerente com a lógica de preço.
- Classificação: o grupo "preço" domina (−0,036 de AUC no HGB, −0,038
  na MLP); depois term_60 e várias features criadas na Parte 1
  (loan_to_revol_limit 3.º no HGB, loan_to_income 2.º na MLP,
  dti_post_loan, installment_to_disposable, recent_accounts_share,
  open_to_total_acc_ratio) → validação empírica das D7/D9.
**Viés da regressão por grau (HGB, R4):** previsões de 9,3% (A) a ~18%
  (F, G), contra taxas reais de 7,1% a 30,8% → "comprime" para o centro:
  A +2,20, B +1,09, C −0,62, D −3,88, E −8,79, F −11,15, G −12,97 p.p.
  A mesma forma em TODOS os modelos → falta de informação (grau), não
  escolha do modelo. E–G = 4,6% do teste (MAE global 2,87).
**Deriva temporal no teste da regressão:** viés +0,10 / +0,12 (2018 T1,
  T2) → −0,56 / −0,47 (T3, T4); MAE 2,71 → 2,99; taxa real média 12,42%
  → 12,96%. O modelo treinado até 2017 não acompanha a subida → argumento
  concreto para monitorizar/retreinar (Fase 6).
**Curvas da MLP (R7):** regressão: validação plana (~0,66–0,68) desde a
  1.ª época, melhor época 12/18; classificação: melhor época 1/7 (piora
  depois) → a validação interna (10% mais recentes) difere do resto do
  treino (deriva / mais At risk): paragem antecipada essencial.
**kNN ao vivo (notebook, 50 mil pontos, 300 consultas, k=31):** árvore
  k-d / blocos = 0,52× (d=3), 30× (d=10), 51× (d=20).
**Técnico:** aviso do PyTorch ("array não gravável") na importância da
  MLP: inofensivo (só leitura); corrigido com uma cópia gravável.

## Resultados do clustering (22/12/2026)
**Mutuários** (amostra de 100 001; 19 variáveis de capacidade financeira):
- Estrutura fraca: silhueta K-Means 0,141 (k=2) → 0,074 (k=10), sem
  cotovelo na inércia → os mutuários formam um CONTÍNUO; os grupos são
  segmentos desse contínuo, não tipos naturais (dizê-lo no relatório).
- GMM: o BIC (completa) desce até k=9–10, mas a silhueta fica ≈ 0 →
  descreve a forma da nuvem com gaussianas sobrepostas; não serve como
  segmentação (fica como comparação).
- k=2 (ARI 0,98): corte pelo eixo "dimensão da vida financeira" (= PC1
  da EDA). Estabelecidos (52%; rendimento mediano 84,5 mil, 2 hipotecas,
  FICO 695, taxa 12,8%, default 18,4%) vs. início de vida financeira
  (48%; 50 mil, 0 hipotecas, FICO 680, taxa 13,7%, default 21,9%).
- k=3: o 2.º grupo divide-se pela UTILIZAÇÃO do crédito → estabelecidos
  (40%; default 17,9%, taxa 12,7%), crédito esticado (33%; revol_util
  70%, FICO 675, taxa 14,5%, A–B 34%, default 23,1%), uso moderado (27%;
  revol_util 29%, FICO 700, taxa 12,4% (a mais baixa), A–B 53%, default
  19,2%). Validação externa clara (taxa e default não usados).
- Estabilidade de k=3 na 1.ª medição: ARI médio 0,764 (mín. 0,265). DEFEITO
  encontrado: as reamostragens usavam n_init=3 e a referência n_init=10 →
  parte da "instabilidade" podia ser do método. Corrigido (n_init igual).
- **Regra de decisão fixada ANTES da nova medição:** ARI médio ≥ 0,8 com
  k=3 → k=3 é a segmentação principal; < 0,8 → k=2 principal e k=3
  exploratório, com o aviso da instabilidade.
- **Resultado com n_init igual:** ARI médio 0,699 (mín. 0,265), PIOR do
  que antes (0,764) → a instabilidade é REAL, não um artefacto do método
  (hipótese refutada). Há várias partições em 3 quase equivalentes,
  típico de um contínuo. **Decisão (pela regra): k=2 é a segmentação
  principal** (ARI 0,984, mín. 0,967); k=3 fica como exploratório (eixo
  da utilização do crédito), com o aviso explícito da instabilidade.
- Os ficheiros de saída passam a ter o k no nome (perfil, estabilidade,
  figuras), para as soluções k=2 e k=3 coexistirem.
**Estados** (2013–2016; 50 estados, IA excluído por ter < 1000 aceites):
- Estrutura real: silhueta 0,30–0,34 (k=2–4), K-Means vs. Ward ARI 0,81
  (k=3 e 4).
- k=4 tem um grupo frágil de 2 estados pequenos (ND, WY). **Decisão:
  k=3** (silhueta 0,325 vs. 0,335, a mesma concordância 0,81, sem grupos
  minúsculos): risco baixo (19 estados, sobretudo oeste, nordeste e
  montanha; aprovação 11,9%, default 16,9%), intermédio (9: AK, HI, MA,
  MD, ND, NJ, TX, VA, WY; 11,0% / 19,9%; montantes médios mais altos,
  15,8 mil) e risco alto (22, sobretudo sul e sudeste; 9,2% / 21,5%).
- Entre estados, mais aprovação ↔ menos default: reflete a qualidade dos
  candidatos de cada estado, não uma política mais branda.
- A taxa de aprovação é ESTIMADA (amostra de 1% do rejected × 100).
- Figura K4: rótulos reposicionados automaticamente (sem sobreposições).

## D15. Desenho das análises complementares (22/12/2026)
Revisão crítica antes do código:
1. **Coorte madura.** (a) Os modelos principais NÃO podem ser avaliados
   no teste maduro (2015 faz parte do treino da classificação, 2013–2016)
   → treinam-se modelos novos no treino maduro (2013–2014) com as MESMAS
   especificações (melhores configurações da pesquisa principal; sem nova
   afinação) e comparam-se os resultados. (b) O teste maduro só tem
   empréstimos de 36 meses (os de 60 meses de 2015 só acabam em 2020) e o
   prazo é a 2.ª variável mais importante → treino e teste só com 36
   meses. Modelos: Dummy, logística, floresta, HGB, MLP (kNN fora: lento).
   Métricas: AUC com IC bootstrap, precisão média, KS.
2. **Mudança de proporções.** (a) Usar as proporções reais do teste =
   usar os rótulos (fuga) → estimam-se sem rótulos pelo EM de Saerens et
   al. (2002); as reais só como "oráculo" (limite superior assinalado) e
   para verificar o EM. (b) Com class_weight balanced, as probabilidades
   são convertidas primeiro para a escala do treino. (c) O EM pode
   convergir para uma fronteira e "eliminar" uma classe (visto em dados
   sintéticos) → proporção mínima de 0,1% por classe. (d) Pressuposto
   (só mudam as proporções) discutível: At risk de 2017–2018 = recentes.
   Variantes comparadas: original, escala do treino, EM, oráculo;
   métricas: F1 macro, exatidão, sensibilidades, Brier, perda log.;
   diagrama de fiabilidade de P(mau).
3. **Equidade.** Sem atributos protegidos nos dados → região (Census) e
   tipo de habitação como aproximações. Decisão = a do modelo (previsto
   ≠ Good standing), sem limiares escolhidos no teste. Por grupo: taxa de
   maus, % marcados, sensibilidade e falsos alarmes (IC de Wilson), AUC.
   Com taxas de maus diferentes não é possível igualar a calibração e as
   taxas de erro ao mesmo tempo → ler as diferenças à luz disso.
   Regressão: viés médio da taxa prevista por grupo (IC 95%).

## Resultados das análises complementares (22/12/2026)
**1. Coorte madura (36 meses; treino 2013–2014: 262 992, default 13,19%;
teste 2015: 283 026, default 14,89%).** AUC (IC 95%): MLP 0,705
[0,702; 0,708]; HGB 0,702 [0,700; 0,704]; logística 0,702 [0,699;
0,704]; floresta 0,699 [0,696; 0,701]; Dummy 0,501. KS ≈ 0,29–0,30.
- Da mesma ordem (ligeiramente acima) da AUC bom vs. mau do teste
  principal (0,687–0,697) → não há sinal de que o seguimento curto tenha
  distorcido MUITO a ordenação do risco. NÃO prova ausência de
  distorção (correção da auditoria de 22/12): o "mau" difere (só Default
  vs. At risk + Default), o período difere (2015 vs. 2017–2018) e os
  prazos diferem (36 meses vs. os dois).
- Com desfechos completos, os 4 modelos são equivalentes (diferença
  < 0,006); o HGB empata com a logística → confirma que a sua queda no
  F1 macro do teste principal vinha da regra de decisão At risk/Default.
- Ressalva: populações e períodos diferentes (2015 de 36 meses vs.
  2017–2018 com os dois prazos).

**2. Mudança de proporções.** Proporções do treino: 79,13 / 0,97 / 19,89%.
- O EM NÃO é fiável: estimou At risk em 39,4% (logística), 29,9% (HGB),
  17,8% (árvore), 1,4% (kNN) e 0,1% (floresta, MLP: o mínimo), contra
  9,67% reais → o pressuposto "só mudam as proporções" é violado (os At
  risk de 2017–2018 são empréstimos recentes, com outro perfil).
- Oráculo (proporções reais): melhora as probabilidades (perda log.:
  logística 1,04→0,74; HGB 1,05→0,77; MLP 0,94→0,75), mas PIORA o F1
  macro (MLP 0,417→0,318; logística 0,391→0,348; HGB 0,371→0,362) →
  probabilidades bem calibradas e decisões ótimas para o F1 macro são
  objetivos diferentes (o F1 macro favorece exagerar nas classes raras,
  que é o que class_weight="balanced" faz).
- Calibração de P(mau) (C2): original sobrestima muito (80% previsto ≈
  37% real); escala do treino subestima de forma uniforme (taxa de maus
  ~21% no treino → 28,9% no teste); EM da logística perto da diagonal
  nos riscos baixos (erra a divisão At risk/Default, acerta a soma).
- Implicação (Fase 6): sem rótulos não se corrige → recalibrar
  periodicamente com dados recentes já rotulados (monitorização).

**3. Equidade (decisão do próprio modelo; HGB).**
- Região: sensibilidade 0,734–0,740, falsos alarmes 0,467–0,486, AUC
  0,681–0,692 (taxas de maus 26,5–31,1%) → sem disparidades relevantes.
- Habitação: RENT (maus 34,6%) sensibilidade 0,782 e falsos alarmes
  0,535 vs. MORTGAGE (24,4%) 0,690 e 0,427; AUC igual (0,681 vs. 0,686)
  → um arrendatário BOM tem +11 p.p. de probabilidade de ser marcado.
  Explica-se pela taxa base diferente (dilema calibração vs. taxas de
  erro iguais). home_ownership é variável do modelo e legítima em
  crédito, mas correlaciona com idade/rendimento (possível aproximação
  a atributos protegidos). "Outro" (n=246): IC enormes, sem conclusões.
- Regressão: viés negativo em TODOS os grupos (−0,14 a −0,39 p.p.) →
  deriva temporal (o modelo até 2017 subestima 2018). Nordeste o mais
  subestimado (−0,39 vs. −0,14 no Oeste): diferença pequena (0,25 p.p.),
  via variáveis correlacionadas (a geografia não entra no modelo).
  Habitação: RENT −0,27, MORTGAGE −0,18, OWN −0,16; "Outro" (n=488)
  +1,34 = ruído.

## Auditoria antes da Fase 5 (22/12/2026)
Verificado e correto:
- Sem fuga de informação, confirmado por TESTE: o pré-processamento da
  regressão dá exatamente o mesmo resultado com taxa, prestação, grau e
  sub-grau baralhados; nenhuma tarefa depende do alvo.
- O pré-processamento só aprende com o treino (folds, treino final,
  coorte madura, clustering); o teste foi usado uma vez; as regras foram
  fixadas antes (modelo por tarefa, k do clustering).
- Resultados coerentes: a matriz de confusão do HGB soma 249 789 (= teste)
  e as sensibilidades batem; os trimestres da regressão somam 495 242.
- Repositório: código idêntico ao testado (102 testes), notebooks
  executados por ordem e sem erros, sem ficheiros pesados.
Corrigido:
- A conclusão da coorte madura estava formulada com força a mais (ver os
  resultados das análises complementares).
- Valores-p apresentados como 0,0: com 500 reamostragens, o mínimo
  distinguível é ~2/500 → escrever "p < 0,004" (notebook e relatório).
Notas para o relatório:
- A paragem antecipada interna do HGB usa 10% ALEATÓRIOS do treino (não
  temporais): pequena inconsistência, sem efeito visível.
- R² 0,446 calculado num teste com deriva → "≈45% explicável" é uma
  estimativa conservadora.

## D16. Modelos para produção, Fase 6 (22/12/2026)
- **Regressão: HGB**, que vence na validação e no teste.
- **Classificação: regressão logística** (e não o HGB da regra da Fase 4).
  A Fase 6 tem outro critério, declarado: com desempenho equivalente,
  escolhe-se o modelo mais simples e explicável. A evidência da
  equivalência é a coorte madura (dados de 2013–2015, NÃO o teste): HGB
  0,702 e logística 0,702 de AUC. Num banco, os coeficientes explicam
  uma recusa. O HGB continua a ser o "vencedor da Fase 4"; o relatório
  separa as duas escolhas.

## D17. Análises de sensibilidade: hipóteses registadas ANTES de correr (22/12/2026)
Script: scripts/run_sensitivity.py (corrida longa de ~8–10 h). Princípio:
cada experiência testa UMA suposição do desenho, com hipótese e regra de
interpretação fixadas aqui, antes de qualquer resultado. NENHUMA
experiência muda os modelos finais nem usa o teste para escolher: os
resultados entram no relatório como análise de sensibilidade. Se uma
hipótese falhar, discute-se como limitação; não se trocam modelos a
posteriori.

| # | Suposição | Experiência | Hipótese (regra de interpretação) |
|---|---|---|---|
| A | A divisão temporal é necessária | Divisão aleatória dos mesmos anos (mesma fração de teste); HGB e Ridge (reg.), logística e HGB (class.) | A aleatória dá métricas MELHORES do que a temporal (otimismo). Confirma-se se o RMSE for menor e o F1 macro/AUC maior em todos os modelos. |
| B | Excluir os Current era correto | Treino da classificação + Current de 2013–2016 como Good standing; avaliação no MESMO teste temporal | A sensibilidade de At risk e de Default DESCE. A exatidão pode subir (mais "bons" previstos). |
| F | Os resultados não dependem do acaso | Modelos finais (HGB, MLP, floresta) com 5 sementes | O desvio-padrão entre sementes é MENOR do que a menor diferença relevante entre modelos (reg.: HGB vs. floresta, 0,077 RMSE; class.: as diferenças de F1 macro entre os 4 melhores, ≥ 0,019). |
| G | Não era preciso afinar a coorte madura | Pesquisa própria (HGB 20, logística 10 configurações; escolha pela AUC na VC temporal da coorte madura) | A AUC no teste maduro muda menos de 0,005 face às configurações reaproveitadas. |
| C | Os dados chegam | Curvas de aprendizagem: 2–100% do treino (3 sementes), 4 modelos por tarefa; avaliação no ÚLTIMO SEMESTRE do treino (não no teste); kNN com 50 mil → 1 milhão de pontos de referência | A curva está PLANA: a métrica com 50% fica a menos de 1% (relativo) da métrica com 100%. kNN: 1 milhão de referências melhora < 1% face a 200 mil. |
| D | A amostra de 300 mil chega para afinar | As 5 melhores configurações da pesquisa (HGB, logística; 3 do Ridge) reavaliadas na VC com o treino COMPLETO | A configuração escolhida na amostra fica a menos de 1% (relativo) da melhor das 5 na VC completa. |
| E | 20 configurações chegam | Pesquisa continuada até 3× mais configurações (mesma amostra; só VC) | O melhor valor na VC melhora menos de 1% (relativo). |
| H | A amostra de 100 mil chega para o clustering | K-Means k=2..10 com os 1,67 milhões; estabilidade (10 reamostragens) de k=2 e k=3 | k=2 continua estável (ARI ≥ 0,9), a silhueta continua baixa (≤ 0,2) e as taxas de default dos 2 segmentos mudam menos de 1 p.p. |

Correção posterior (23/12): na linha F, o
valor "≥ 0,019" estava errado. Calculadas a partir da tabela do teste, as
diferenças de F1 macro entre os 4 melhores (MLP, floresta, logística, kNN)
são 0,0186, 0,0072 e 0,0023. A regra mantém-se ("dp < menor diferença
relevante"); o veredicto usa os valores corretos.

## D18. Resultados corrompidos e suspeita de instabilidade do hardware (23/12/2026)
Na corrida das análises de sensibilidade (22/12, 19:01–23:39) surgiram
resultados IMPOSSÍVEIS, todos na regressão ou como erro:
- F: MLP de regressão com RMSE de 1,5×10⁵ a 9,5×10⁵ nas 5 sementes (o mesmo
  modelo deu 3,99 na corrida principal, com os mesmos dados).
- C: HGB, fração 0,25, semente 3: RMSE 1,7×10⁶.
- D: HGB, configurações 1 e 3: RMSE ~10¹⁴ (as configurações 2, 4 e 5, nos
  MESMOS folds, deram valores normais → o erro foi transitório, não dos dados).
- E: HGB de regressão, configurações 26 e 48: RMSE 5,13 e 5,55 (piores do
  que o Dummy, 4,87, o que é impossível para o HGB); classificação,
  configuração 49: IndexError com o índice 72 057 594 037 936 932
  = 2⁵⁶ + 8 996.
- Já tinha acontecido a 22/12: IndexError com o índice 2⁵⁶ + 882 548 no
  treino da floresta, que não se repetiu depois de reiniciar.
Interpretação: duas vezes exatamente o mesmo bit (2⁵⁶) trocado num índice,
e erros que não se repetem com os mesmos dados → muito provavelmente
instabilidade do hardware (memória RAM ou CPU), não um erro do código.
Ação: teste de memória (memtest86+) e verificação do perfil de memória da
BIOS (XMP/EXPO).
Integridade dos resultados principais: as 5 sementes da F reproduzem a
corrida principal (HGB de regressão 3,833–3,836 contra 3,833; floresta
3,909–3,910 contra 3,910; classificação: HGB 0,372–0,378 contra 0,371,
floresta 0,397–0,399 contra 0,398, MLP 0,414–0,420 contra 0,417) → não há
sinal de corrupção nos resultados principais. As análises também foram
reproduzidas exatamente, repetindo os mesmos números.
Proteção acrescentada ao código:
- Regra de plausibilidade: um modelo treinado nunca é pior do que o Dummy
  (prever a média do treino). Um resultado pior é refeito automaticamente;
  se se mantiver, fica com status "suspeito".
- A pesquisa aleatória faz uma nova tentativa quando há um erro.
- `--refazer-suspeitos`: marca os resultados impossíveis já gravados e
  volta a calculá-los, num processo novo e com os dados recarregados.
Limitação: a corrupção só é detetável quando dá valores impossíveis; uma
corrupção pequena passaria despercebida. Por isso, o teste de memória é
importante antes de confiar em mais corridas longas.

Adenda (23/12): diagnóstico confirmado e corrigido.
- memtest86+ v7.00: 12 erros na 1.ª passagem (endereços 4,26–4,53 GB); 413
  erros em 9 passagens (10 h), TODOS entre os 4 e os 5 GB da memória
  física (padrões BadRAM). Nos 12 erros visíveis muda um só bit no byte
  mais alto da palavra de 64 bits, o mesmo byte do bit 56 dos dois
  IndexError → muito provavelmente a mesma avaria: um chip defeituoso num
  módulo de RAM (os erros aparecem em vários núcleos, o que torna o
  processador pouco provável).
- Substituir a memória antes da entrega é irrealista (época festiva). Em
  vez disso, o Linux deixou de usar a zona: parâmetro de arranque
  `memmap=2G$0x100000000` (reserva 4–6 GB, com margem) em
  /etc/default/grub. Verificado em /proc/iomem
  ("100000000-17fffffff : Reserved") e no free -h (31 → 29 GiB).
- --refazer-suspeitos (23/12, 13:07–13:34, já com a zona excluída): 11
  linhas refeitas (C 1, D 2, E 3, F 5), todas com valores normais e
  coerentes com os vizinhos (ex.: MLP de regressão nas 5 sementes
  3,969–3,997, contra 3,990 na corrida principal).
- Corrupção silenciosa encontrada (diagnóstico de folds incoerentes,
  sensitivity_report.fold_outliers, definido DEPOIS de ver os dados, por
  isso só se reporta): 1 configuração do HGB de regressão na pesquisa E
  (l2 0,63, lr 0,026, 400 iterações, 127 folhas) tem o fold 3 = 3,646
  quando o padrão do modelo indica ~3,19 (desvio de 14%). Plausível (abaixo
  do Dummy), por isso a regra da D18 não a apanhou. Não muda nenhuma
  conclusão (não é a melhor configuração).

## D19. Resultados das análises de sensibilidade (23/12/2026)
Script: scripts/analyze_sensitivity.py (aplica as regras da D17; tabelas
em outputs/tables/sensibilidade/resumo/, figuras S1–S4). Notebook 02,
secção 8. Conforme a D17, NENHUM resultado muda os modelos finais.

| # | Veredicto | Números principais |
|---|---|---|
| A | confirmada | Aleatória melhor em 8/8: RMSE HGB 3,833 → 3,234, Ridge 3,930 → 3,449; F1 logística 0,391 → 0,405, HGB 0,371 → 0,431; AUC bom vs. mau 0,697 → 0,714 e 0,687 → 0,729. E escolheria OUTRO modelo (HGB em vez da logística). |
| B | parcial | Sensibilidade At risk desce (logística −1,4, HGB −2,1 p.p.), mas Default SOBE (+1,9 e +0,3 p.p.); F1 +0,004 e +0,013; AUC bom vs. mau +0,007 nos dois. 189 285 Current; Good passa a 82,4% do treino. |
| F | parcial | dp: regressão HGB 0,0010, floresta 0,0006, MLP 0,0113; classificação ≤ 0,0028. Maior do que o ruído: HGB vs. floresta (0,077), MLP vs. floresta (0,019), floresta vs. logística (0,007). Dentro do ruído: logística vs. kNN (0,002). Corrida principal dentro do intervalo das sementes ou a < 0,001 dele. |
| G | confirmada | AUC madura com afinação própria: HGB 0,702 → 0,706 (+0,004), logística 0,702 → 0,702. HGB escolhido pela AUC fica com class_weight=None. |
| C | parcial | 6/10 curvas cumprem a regra. Regressão: as 4 planas (≤ 0,15% entre 50% e 100%). Classificação: logística e floresta planas; HGB −2,2% e MLP +2,7% (F1 oscila com sementes; não é falta de dados). kNN: +1,06% (reg., 200 mil → 1 milhão) e +1,25% (class., → 500 mil), sempre longe dos outros. |
| D | parcial | Ridge e logística: a escolhida na amostra é a melhor na VC completa. HGB reg.: passa a 3.ª de 5, a 0,43% da melhor. HGB class.: 3.ª de 5, a 1,26% (0,409 vs. 0,414). |
| E | confirmada | Melhoria máxima 0,71% (floresta class.); HGB reg. 0%. A escolha entre famílias nos folds comuns não muda (class.: HGB 0,421 vs. floresta 0,420). |
| H | confirmada | k=2 com 1,67 milhões: silhueta 0,141, ARI 0,992 (mín. 0,984), default 18,3% / 21,6% (amostra 18,4% / 21,9%). k=3: ARI médio 0,88, mín. 0,27. |

Interpretação e consequências:
- A: a divisão temporal é indispensável. O modelo mais flexível é o que mais
  ganha com a mistura de períodos (aprende padrões próprios de cada época).
  O F1 macro da aleatória não é diretamente comparável (o teste aleatório
  tem ~2,7% de At risk, contra 9,7%), mas a AUC bom vs. mau, menos sensível
  às proporções, também sobe. Responde à questão dos trabalhos que usam os
  2,26 milhões de linhas sem separar por data.
- B: a hipótese falha para o Default. Explicação possível (NÃO testada): os
  Current de 2013–2016 são sobretudo empréstimos de 60 meses com 2 a 6
  anos de pagamentos em dia; excluí-los deixa no treino sobretudo os
  empréstimos longos com desfecho precoce (enviesamento de seleção). Nem
  excluir nem incluir é neutro → limitação no relatório; trabalho futuro:
  análise de sobrevivência (Current como observações censuradas).
- C, D, F: o F1 macro do HGB de classificação é instável (sementes, frações
  e ordem das configurações). As diferenças entre as suas melhores
  configurações (0,002–0,01) são da ordem do ruído. Não afeta a produção
  (logística, D16).
- G: a equivalência que sustenta a D16 mantém-se (diferença de 0,004 de AUC).
- E, H: a pesquisa e a amostra do clustering chegavam.

## D20. Fase 6: operacionalização (23/12/2026)
Código: src/lendingclub/deployment.py, monitoring.py, scripts/run_deployment.py,
notebooks/03_operacionalizacao.ipynb, app/dashboard.py (Streamlit, opcional).

- Previsão para empréstimos novos (LoanScorer): o mesmo caminho do treino
  (AcceptedLoader.parse → DeterministicCleaner.apply_value_rules → pipeline
  gravado → modelo, em float32). As regras de valor foram separadas da
  limpeza (apply_value_rules) para serem as MESMAS no treino e na produção.
  Verificado: o pacote reproduz exatamente as previsões gravadas no teste.
- Entradas (InputSchema) a partir da matriz de elegibilidade (fonte única):
  obrigatórias (regressão: loan_amnt, term, annual_inc, dti, purpose,
  home_ownership, fico_range_low; classificação: + grade, sub_grade,
  int_rate, installment), opcionais (imputadas como no treino, com aviso) e
  PROIBIDAS (alvo, leakage pós-originação e, na regressão, o preço e a
  verificação). Por omissão um pedido com colunas proibidas é RECUSADO (e
  não descartado em silêncio); strict=False só para pontuar ficheiros
  inteiros da LendingClub.
- Explicação (explain): só para o modelo linear; contribuição = (coef da
  classe − coef de Good standing) × valor padronizado.
- Monitorização: regras com limiares fixados ANTES de ver a demonstração
  (PSI 0,10/0,25, convenção da banca; viés |0,25|/|0,50| p.p.; RMSE +5/+10%;
  AUC −0,02/−0,05; calibração ±20/40%). A calibração mede-se como VARIAÇÃO
  do rácio observado/previsto face à linha de base, porque com
  class_weight="balanced" o p_mau é uma pontuação e não uma probabilidade
  (recalibrar antes de usar limiares absolutos). Demonstração: linha de
  base = 1.º trimestre do teste; cada trimestre é um lote novo. Ressalva
  da fotografia única: no teste da classificação, os trimestres recentes
  têm menos tempo de observação (por isso, na produção, compara-se por
  coorte com a mesma idade).
- Variáveis vigiadas: as 10 mais importantes do HGB (importância por
  permutação, Fase 4), também para a logística (não há importância por
  permutação da logística; o grupo "preço" expande-se em int_rate,
  grade_num, sub_grade_num).
- Pacotes (outputs/deployment/, não versionados): lendingclub_producao.zip
  (2 modelos + pré-processamento + fichas + exemplos + código do pacote +
  requirements com as versões) e lendingclub_modelos_finais.zip (todos os
  modelos finais). Fichas técnicas versionadas em outputs/models/<tarefa>/.
- Dashboard: prever (com validação e explicação), pontuar um lote com PSI,
  explorar resultados, monitorização, treinar numa amostra e comparar com o
  modelo de produção numa amostra do teste. A comparação no teste é só
  exploratória: a troca de modelo segue o plano de retreino, que não
  escolhe pelo teste.
- Revisão depois da 1.ª corrida com os dados reais (23/12):
  - viés da regressão alinhado com a Fase 4: média de (prevista − real),
    negativo = subestima (antes estava com o sinal trocado face ao notebook
    02);
  - explicação por TEMA (preço; montante e prestação; rendimento e
    endividamento; perfil; historial; omissos). Motivo: montante e
    prestação recebiam contribuições de +5,9 e −5,8 que se anulam
    (colinearidade); a soma por tema é uma decomposição exata do log-odds;
  - os omissos de "nunca ocorreu" (mths_since_*) deixam de ser avisos de
    variável em falta (o omisso é informativo);
  - ficha técnica: + validação cruzada (média ± dp entre folds) e métricas
    de referência (AUC bom vs. mau no teste 0,697; coorte madura 0,702);
  - dashboard: o modelo treinado fica na sessão (antes, "Guardar como
    candidato" não guardava nada: o Streamlit volta a correr a página e o
    modelo perdia-se);
  - nova análise da política de preços (taxa média por grau e variação da
    taxa por sub-grau, por trimestre, na coorte da regressão, que tem todos
    os emitidos): para explicar o PSI de int_rate (1,58 em 2017T1, 0,04 em
    2017T2, 0,16–0,20 depois) e a deriva da regressão em 2018T3–T4.
- Interpretação (dados reais): regressão com entradas estáveis (PSI ≤ 0,13)
  e previsões estáveis (PSI ≤ 0,05), mas viés −0,56 / −0,47 p.p. e RMSE
  +11% em 2018T3–T4 → deriva do CONCEITO, só detetável pelo rótulo
  (imediato na regressão). Classificação: AUC 0,69–0,71 até 2018T2;
  rácio observado/previsto varia < 20%; queda de 0,046 em 2018T4 com só
  6 736 resolvidos (≤ 5 meses de observação: seleção, não necessariamente
  o modelo). FICO com PSI 0,10–0,17 desde 2017T4.
- Causa do PSI de int_rate (investigado a 24/12): FALSO ALARME da medida.
  - Excluído erro nos dados: 0% de taxas em falta e 0% com mais de 2 casas
    decimais em 2016–2017; arredondar não muda o PSI.
  - Excluída a seleção dos resolvidos: a coorte da regressão (todos os
    emitidos) dá o mesmo padrão (1,60 em 2017T1).
  - Excluída a mudança de preços: 2017T1 é o trimestre de 2016–2017 com
    MENOR variação por sub-grau (0,068 p.p.).
  - Prova: o alarme dispara DENTRO do treino (2016T3 0,92; 2016T4 1,03,
    trimestres que fazem parte da referência).
  - Mecanismo: taxa fixada por grelha (uma taxa por sub-grau); num
    trimestre com uma só grelha há ~36 valores distintos (65 em 2017T2,
    trimestre de mudança). Os decis foram aprendidos numa mistura de 4
    anos de grelhas e vários limites coincidem com valores da grelha (20%
    dos empréstimos de 2017T1 têm taxa igual a um limite, ex.: 12,74).
    Uma mudança de 0,1 p.p. passa um sub-grau inteiro para a classe
    vizinha: o PSI mede onde caem os valores da grelha face aos limites,
    não quanto o preço mudou.
  - Script de diagnóstico usado só para isto, não versionado (a evidência
    passa a ser produzida pelo run_deployment).
- Correções na monitorização (24/12):
  - A. Verificação do monitor dentro do treino: PSI de cada variável nos
    últimos 4 trimestres do treino (amostra de até 50 000 por trimestre);
    PSI máximo ≥ 0,25 → "não fiável": mostrada (a cinzento na O1), mas fora
    do estado global. Regra geral, não uma exceção para int_rate. Tabelas
    psi_treino_*, fiabilidade_psi_* e psi_classes_<tarefa>_<variável>
    (proporção por classe de valores, para explicar o PSI).
  - B. Deriva de preço: média de |taxa − taxa do mesmo sub-grau na grelha
    de referência|, referência = mediana por sub-grau no ÚLTIMO mês do
    treino (a grelha em vigor quando o modelo entra em produção; a mediana
    ignora os empréstimos que ainda vêm da grelha anterior). Limiares 0,25 /
    0,50 p.p. (os mesmos do viés). Nas duas tarefas: na classificação
    substitui a leitura do PSI da taxa; na regressão explica o viés (a
    grelha é o que o modelo tenta aprender). Conta para o estado global.
    Painel novo na O2 (2×2).
- Política de preços confirmada com os documentos da LendingClub na SEC:
  2016T1 (variação 0,39 p.p.; D–G, 8-K 20/04/2016: +25 p.b. no fim de 2015
  e +32 p.b. em janeiro de 2016); 2017T2–T3 (8-K 04/05/2017: +30 p.b.,
  sobretudo C e D; as taxas mais frequentes de 2017T3 são as da grelha do
  8-K de 07/11/2017: B1 9,44, C1 12,62, C3 14,08, D1 17,09; G1–G5 entre
  30,79 e 30,99, por isso o grau G fica plano); 2018T3 (0,563 p.p., a
  maior de 2015–2018; A–D +0,43 a +0,71, depois das subidas de maio e
  junho de 2018 nos prime) = trimestre em que o viés passa a −0,56 p.p.;
  2018T4 só A (+0,28) e B (+0,19) (subida de 06/11/2018 em A e B).
  2018T1: a taxa média global desce 0,45 p.p. mas a variação por sub-grau é
  0,056 → composição (G de 471 para 116 empréstimos), não preço.
- Resultados com as correções (dados reais, 24/12):
  - Verificação no treino: só int_rate fica não fiável (PSI máximo 1,03);
    todas as outras ≤ 0,12 (regressão) e ≤ 0,05 (classificação). A regra
    não apanhou nada por engano.
  - Tabela por classes de int_rate: a classe [11,53; 12,74[ tem 0% de
    2016T3 a 2017T1 (10,5% na referência: nenhuma taxa entre 11,49 e
    12,74, C1 em 12,79 e depois em 12,74 = limite) e a classe [8,9; 10,49[
    tem 0% em 2017T1 (10,2% na referência: o B1 desceu de 8,99 para 8,24 no
    fim de 2016). As duas classes vazias somam ~1,43 dos 1,58. A grelha de
    maio de 2017, de espaçamento regular, volta a preencher todas.
  - Regressão (grelha de 2017-12): deriva de preço 0,03 / 0,16 / 0,71 /
    0,81 p.p. (alerta em 2018T3–T4, sempre a subir). De 2018T1 para T3 o
    preço sobe 0,68 p.p. pelo mesmo sub-grau e o viés desce 0,66 p.p.: a
    grelha explica quase toda a deriva. Em T4, +0,79 de preço contra −0,57
    de viés (subida concentrada em A e B).
  - Classificação (grelha de 2016-12): 2017T1 passa de alerta a estável
    (deriva de preço 0,002: a mesma grelha). Deriva 0,15 / 0,25 / 0,30 /
    0,34 / 0,42 / 0,72 / 0,78 p.p. de 2017T2 a 2018T4. A média com sinal
    fica entre −0,03 e +0,01 até 2018T1 (a grelha de 2017 sobe uns
    sub-graus e desce outros: por isso o indicador usa o valor absoluto) e
    passa a +0,66 / +0,75 em 2018T3–T4. O alerta de preço (2018T3) chega
    um trimestre antes da atenção na AUC (2018T4).
  - Legenda do painel de preço da O2 com o mês da grelha de referência de
    cada tarefa (são diferentes: fim de cada treino).

## Análises opcionais, a fazer se houver tempo (22/12/2026) → A e B feitas (D17, resultados na D19); C não feita
Análises de sensibilidade (ablação): mudar UMA decisão de cada vez e medir
o efeito. Regras: só com o melhor modelo e as mesmas afinações; cada
variante é avaliada no seu teste, e o teste temporal limpo serve de
referência.
- **A. Divisão aleatória vs. temporal:** treinar e testar com partição
  aleatória dos mesmos anos. Mede o otimismo de testar com empréstimos do
  mesmo período (erro frequente noutros trabalhos). Prioritária.
- **B. `Current` como Good standing:** incluir os 878 mil empréstimos em
  curso como "bons" no treino. Mede o enviesamento de rotular "ainda não
  falhou" como "bom". Prioritária.
- **C. Incluir 2007–2012:** mais 93 mil empréstimos, mas sem ~25 colunas do
  bureau. Mede se mais histórico compensa as colunas em falta. Menos
  prioritária (dá mais trabalho e ensina menos).
Motivação: outros trabalhos usaram os ~2,26 milhões de linhas sem filtrar;
estas variantes explicam porque podem ter métricas mais altas e porque
essas métricas não valem para empréstimos futuros.

## Relatório final (LaTeX): pontos a corrigir face ao intercalar

O relatório final pode reaproveitar o intercalar mas, dada a extensão das
alterações, provavelmente será reescrito. Erros/afirmações a não repetir:
- "881 099 Current ou sem datação" → fluxo de exclusões real (acima).
- "Fotografia em 2018Q4" → março de 2019 (três fontes).
- "Truncatura FICO ≥ 660": afinal **correta para a coorte** (mínimo 660 nas quatro partições). O 610 do profiling vem de 2007–2008. Não é uma correção ao intercalar; é uma correção à nota do D0.
- "Não recolhidas antes de 2012" → completas desde 2013 (52% omisso em 2012).
- "Imputação mediana em dti" (Tabela VI) → não era feita no código.
- "N = 100 000 = totalidade da partição de treino" → era uma amostra.
- Interpretações causais ("prémio de liquidez") e do UMAP sem evidência.
- Tabela VI sem colunas de origem e elegibilidade → usar feature_catalog.csv.
- Referências na bibliografia não citadas (5 de 7).
- Plano de modelos desalinhado com a Parte 2 (kNN, DL, bagging/boosting).

## D21. Análise de sensibilidade I: rótulos observáveis na data do treino (24/12/2026)
Origem: auditoria final ao projeto (24/12). O enunciado exige que "training
labels must also have been observable at the simulated training date (a
model supposedly trained in 2016 cannot use the eventual 2018 outcome of a
loan originated in 2015)". O desenho principal usa o estado de março de
2019 para os empréstimos de treino (2013–2016): o requisito só estava
declarado como limitação. Registado ANTES de correr; como na D17, NÃO troca
os modelos finais.
- Reconstrução do estado numa data (src/lendingclub/label_availability.py),
  com last_pymnt_d (o enunciado permite as colunas posteriores à concessão
  só para derivar o alvo; nunca entra nos modelos). as_of = 1.º dia do mês
  seguinte ao da observação. Fully Paid com último pagamento antes de as_of
  → Good standing. Restantes: D = mês seguinte ao último pagamento (sem
  pagamentos: ao da emissão), k = meses de D até as_of; k ≤ 0 → a decorrer
  (fora, como os Current); 1–4 → At risk; ≥ 5 → Default (perda registada
  por volta dos 150 dias).
- Validação da regra na própria fotografia (as_of = 2019-04-01, todos os
  empréstimos 2013–2018) contra o loan_status real. Critério de aceitação:
  ≥ 95% dos Charged Off/Default reconstruídos como Default E ≥ 80% dos Late
  (16–30 e 31–120) como At risk. Se falhar, a análise pára e reporta-se.
  In Grace Period só se reporta (1–15 dias: a resolução mensal não chega).
- Treino: estado a 2017-01-01 (fim de 2016) dos empréstimos do treino da
  classificação; logística e HGB com os hiperparâmetros da corrida
  principal, sem nova afinação; avaliação no MESMO teste (2017–2018).
- Hipóteses e regras:
  | # | Hipótese | Confirma-se se |
  |---|---|---|
  | I1 | com o estado no fim de 2016, o treino fica mais parecido com o teste | % de At risk no treino sobe face aos 0,97% do desenho principal |
  | I2 | a ordenação do risco não depende do desenho dos rótulos | AUC bom vs. mau no teste muda < 0,01 nos dois modelos |
  | I3 | rótulos gerados como os do teste melhoram as decisões | F1 macro no teste sobe nos dois modelos |
- Limitações declaradas: um atraso que foi recuperado não deixa rasto
  (aparece "a decorrer"); a data da perda é aproximada; resolução mensal.
- Código: run_sensitivity.py --so I (lê id e last_pymnt_d do CSV original
  uma vez e guarda datasets/processed/ultimo_pagamento.parquet);
  analyze_sensitivity.py junta os veredictos I1–I3; notebook 02, secção 8.9.
- Outras correções da auditoria final (24/12): variação da VC
  (média ± dp e valor por fold), métricas micro (+ AUC micro; o Dummy tem
  AUC micro 0,70, por isso não mede discriminação), tabela de comparação do
  clustering com todos os algoritmos, equidade do modelo de produção
  (logística: +7,5 p.p. de falsos alarmes nos arrendatários, contra +11 no
  HGB), frases sobre a coorte madura mais prudentes, PDF sem data de criação.
- Resultados (24/12, 16:51; 1,3 min):
  - Regra ACEITE: Charged Off/Default → Default 97,3%; Late → At risk 84,5%.
    In Grace: 54,6% At risk, 45,4% a decorrer (resolução mensal). 6,0% dos
    Current aparecem At risk NA FOTOGRAFIA: a fotografia é de meados de
    março (há quem ainda não tivesse pago o mês). Não afeta o fim de 2016:
    aí os pagamentos seguintes são conhecidos e quem estava em dia tem
    último pagamento posterior.
  - Treino: 410 124 empréstimos (40% de 1 036 660); 75,77 / 5,81 / 18,42%.
    Por ano (resolvidos no fim de 2016 / treino principal): 2013 121 174 /
    134 808; 2014 127 732 / 223 710; 2015 123 011 / 377 796; 2016 38 207 /
    300 346.
  - I1 CONFIRMADA: At risk 0,97% → 5,81% (teste 9,67%).
  - I2 PARCIAL: AUC bom vs. mau logística 0,697 → 0,679 (−0,018); HGB
    0,687 → 0,696 (+0,009). O estado de 2019 deu à logística ~0,02 de AUC
    que não existiria num treino real em 2016; efeito pequeno e de sinal
    oposto nos dois modelos.
  - I3 CONFIRMADA: F1 macro logística 0,391 → 0,409 (+0,018; 2.º melhor de
    toda a classificação, depois da MLP 0,417); HGB 0,371 → 0,377 (+0,006).
    Logística: sensibilidade Good 58 → 66%, At risk 53 → 29%, Default 23 →
    32% (o peso "balanced" do At risk passa de ~34× para ~6×).
  - Consequência: os modelos finais NÃO mudam (regra D17/D21). Recomendação
    para a produção (notebook 03): retreinar só com rótulos observáveis na
    data do treino. Notebook 02: secção 8.9, tabela de hipóteses, síntese e
    limitações.
- Verificação extra (auditoria): fold_outliers nas pesquisas PRINCIPAIS
  (cv_resultados das duas tarefas, 88 + 88 configurações): nenhum fold
  incoerente; com as 5 sementes da F a reproduzir a corrida principal, não
  há razão para repetir a corrida longa.

## D22. Segunda verificação do projeto (24/12/2026)
Métodos diferentes da auditoria (que comparou o projeto com o enunciado):
- Recálculo independente a partir das tabelas versionadas, sem o código do
  projeto: métricas das 7 matrizes de confusão (0 diferenças), tamanhos das
  coortes = treino + teste, folds encadeados sem sobreposição (12 folds, 3
  coortes), IC que contêm a estimativa, MAE recomposto por grau e por
  trimestre, números da monitorização e da análise I coerentes com as
  tabelas de resultados e de exclusões.
- Revisão linha a linha do núcleo numérico (VC, bootstrap, Holm, treino
  final, kNN, MLP): o teste é usado uma vez; o pré-processamento aprende só
  no treino; a paragem antecipada da MLP usa os 10% mais recentes do treino.
- Testes de sabotagem com o pipeline real: rótulos baralhados → AUC 0,525;
  sinal plantado → 1,000; coluna com fuga plantada (total_pymnt) →
  ignorada; coluna nova sem regra → o código para.
- Comparação com as práticas de risco de crédito. Acrescentado:
  - A. Viés de seleção (só aceites; o enunciado pede-o): discutido nas
    limitações (notebook 02, secção 10) e nos limites (notebook 03 e
    fichas). Sem reject inference: não há desfechos dos recusados e os
    métodos habituais (augmentation, parceling) dependem de suposições não
    verificáveis. Domínio de validade na ficha técnica (quantis 0,1% e
    99,9% do treino das variáveis numéricas da política e categorias
    vistas); o LoanScorer pontua um pedido fora do domínio com o aviso
    fora_do_dominio (não o recusa); o dashboard mostra-o.
  - B. Gini (= 2·AUC − 1) na tabela bom vs. mau e tabela de ganhos por
    decil (taxa de maus, maus capturados acumulados, lift) da logística e
    do HGB (classificacao_ganhos_decil.csv).
  - C. Valores-p do bootstrap: a tabela mostra "< 0,004" (2/500) em vez de
    0,0 (a nota já existia no texto).
  - D. Limitação: o bootstrap reamostra empréstimos como independentes;
    os IC descrevem a incerteza da amostra, não a da mudança no tempo (a
    variação entre trimestres e entre folds dá essa segunda medida).
- Corrigido nos limites da ficha da classificação: "AUC ≈ 0,70 (confirmado
  na coorte madura)" → "da mesma ordem na coorte madura" (como na D15).

## D23. Parte 1 em R (25/12/2026)
O script em R da entrega intercalar seguia o desenho antigo (coorte
2007–2016, três testes, outra variável de FICO, pasta data/) e deixou de
corresponder ao projeto. Substituído por r_scripts/01_parte1.R:
- Lê os mesmos ficheiros processados do Python (treinos e amostra de
  recusados; o teste só para contar a coorte) e refaz o resumo da coorte e
  H1–H6 com os mesmos testes, os mesmos dados de cada hipótese, os mesmos
  tamanhos de efeito (r rank-biserial, V de Cramér, d de Cohen com a média
  das variâncias) e a correção de Holm.
- Implementação independente: testes do R base (wilcox.test, chisq.test,
  t.test, p.adjust); efeitos e bootstrap escritos de raiz. Pacotes só
  data.table e nanoparquet (este lê parquet sem as dependências do arrow).
- Diferença deliberada: o R usa todos os dados em tudo (estatísticas,
  valores-p, efeitos e bootstrap de 500 reamostragens, seed 42); o Python
  usa uma amostra de 100 mil por teste. Uma primeira versão fazia o
  bootstrap do R numa amostra de 100 mil e o efeito com todos os dados: o
  IC não correspondia à estimativa ao lado (na H2 nem a continha, porque o
  V de Cramér é enviesado para cima em amostras menores). Corrigido.
- Duas comparações (notebook 01, secção 6.1):
  1. Mesmos dados: o notebook recalcula os efeitos do Python com todos os
     dados; as diferenças para o R devem ser só de arredondamento.
  2. Amostra do Python vs. todos os dados: diferença em erros-padrão da
     amostra do Python e mesma decisão de Holm a 5%
     (comparacao_python_r.csv). Primeira corrida com os dados reais: mesma
     decisão nas 6; o efeito com todos os dados cai fora do IC95% do
     Python só na H5 (d 0,9075 vs. 0,9224, cerca de 2 erros-padrão), o que
     a amostragem explica (com seis IC a 95%, a probabilidade de pelo
     menos um falhar é de cerca de 26%).
- Resumo da coorte no R igual ao do Python (tamanhos e proporções).
