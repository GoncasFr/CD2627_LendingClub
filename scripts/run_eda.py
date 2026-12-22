"""Etapa 3 (parte 1): gera todas as figuras, tabelas e testes de hipóteses.

Pré-requisitos: scripts/build_datasets.py (parquet) e src/profiling.py
(outputs/profiling/). Só usa partições de TREINO e, para o ficheiro
rejected, o período 2013-2016 (fora dos testes das duas tarefas).

Como correr:
    python scripts/run_eda.py

Saídas:
    outputs/figures/eda/   A1..F3 em PNG (notebook) e PDF (LaTeX)
    outputs/tables/eda/    tabela de evidência de cada figura
    outputs/tables/hypothesis_results.csv   H1..H6 com Holm, efeitos e IC
"""

from __future__ import annotations

import time

import pandas as pd

from lendingclub.config import (REJECTED_SAMPLE_FRAC, RISK_SCORE_CHANGE,
                                Paths, ProjectConfig)
from lendingclub.eda import EDAPlotter, FigureSaver
from lendingclub.eligibility import BLOCK_B, SEC_APP, ColumnEligibility
from lendingclub.features import FeatureEngineer, feature_names
from lendingclub.hypothesis import HypothesisTester
from lendingclub.preprocessing import column_plan

EDA_END = pd.Timestamp("2017-01-01")   # fim comum aos dois treinos


def numeric_columns(task: str):
    plan = column_plan(task)
    return plan["nunca"] + plan["montantes"] + plan["contagens"] + \
        plan["continuas"]


def main() -> None:
    cfg = ProjectConfig()
    paths = cfg.paths
    fig_dir = paths.figures_dir / "eda"
    tab_dir = paths.tables_dir / "eda"
    tab_dir.mkdir(parents=True, exist_ok=True)
    saver = FigureSaver(fig_dir)
    eda = EDAPlotter(sample_size=100_000, random_state=cfg.random_state)
    t0 = time.perf_counter()

    def run(name, result):
        fig, table = result
        saver.save(fig, name)
        table.to_csv(tab_dir / f"{name}.csv")
        print(f"   {name} ({time.perf_counter() - t0:.0f}s)")

    print("-> A carregar dados...")
    train_reg = pd.read_parquet(paths.processed_dir / "regressao_treino.parquet")
    train_clf = pd.read_parquet(
        paths.processed_dir / "classificacao_treino.parquet")
    rejected = pd.read_parquet(paths.processed_dir / "rejected_amostra.parquet")
    rejected = rejected[rejected["application_date"] < EDA_END]
    acc_1316 = train_reg[train_reg["issue_d"] < EDA_END]
    prof = paths.root / "outputs" / "profiling"
    missing = pd.read_csv(prof / "accepted_missing_by_year.csv")
    rej_year = pd.read_csv(prof / "rejected_by_year.csv",
                           index_col=0).iloc[:, 0]

    print("-> A. Qualidade dos dados")
    elig = ColumnEligibility()
    candidates = (elig.features_for("classificacao") + BLOCK_B + SEC_APP)
    run("A1_omissos_por_ano", eda.fig_a1_missing_by_year(missing, candidates))
    run("A2_log_clipping", eda.fig_a2_clipping(train_reg))

    print("-> B. Alvos")
    run("B1_int_rate", eda.fig_b1_int_rate(train_reg))
    run("B2_int_rate_sub_grade", eda.fig_b2_rate_by_subgrade(train_reg))
    run("B3_classes_por_semestre", eda.fig_b3_class_balance(train_clf))

    print("-> C. Relações com os alvos")
    run("C1_taxa_vs_perfil", eda.fig_c1_rate_relations(train_reg))
    run("C2_default_por_decil", eda.fig_c2_default_by_decile(train_clf))
    run("C3_default_por_categoria", eda.fig_c3_default_by_category(train_clf))
    run("C4_distribuicoes_por_classe", eda.fig_c4_class_conditional(train_clf))

    print("-> D. Associações")
    num_clf = numeric_columns("classificacao")
    run("D1_correlacao", eda.fig_d1_correlation(train_clf, num_clf))
    raw_reg = [c for c in numeric_columns("regressao")
               if c not in feature_names("regressao")]
    raw_clf = [c for c in num_clf if c not in feature_names("classificacao")]
    diag = eda.feature_diagnostics(train_reg, train_clf, raw_reg, raw_clf)
    run("D2_diagnostico_features", eda.fig_d2_feature_diagnostics(diag))

    print("-> E. Tempo e composição")
    run("E1_taxa_por_grau_tempo", eda.fig_e1_rate_by_grade_time(train_reg))
    run("E2_composicao", eda.fig_e2_composition(train_reg))
    run("E3_limites_politica", eda.fig_e3_policy_limits(train_reg, train_clf))

    print("-> F. Rejeitados e estados")
    acc_year = acc_1316.groupby(acc_1316["issue_d"].dt.year).size()
    run("F1_volumes", eda.fig_f1_volumes(acc_year, rej_year.loc[2013:2016]))
    run("F2_risk_score", eda.fig_f2_risk_score(rejected, acc_1316,
                                               RISK_SCORE_CHANGE))
    states = acc_1316.groupby("addr_state").agg(
        n_aceites=("id", "size"), montante_medio_aceites=("loan_amnt", "mean"))
    states["taxa_default_pct"] = train_clf.groupby("addr_state")[
        "target_class"].apply(lambda s: 100 * (s == 2).mean())
    rg = rejected.groupby("addr_state")
    states["n_rejeitados_est"] = rg.size() / REJECTED_SAMPLE_FRAC
    states["montante_medio_rejeitados"] = rg["amount_requested"].mean()
    states["taxa_aprovacao_pct"] = 100 * states["n_aceites"] / (
        states["n_aceites"] + states["n_rejeitados_est"])
    run("F3_estados", eda.fig_f3_states(states))
    states.to_csv(paths.tables_dir / "states_aggregates_2013_2016.csv")

    print("-> Testes de hipóteses (H1..H6)")
    ht = HypothesisTester(sample_size=100_000, n_boot=500,
                          random_state=cfg.random_state)
    c0 = train_clf[train_clf["target_class"] == 0]
    c2 = train_clf[train_clf["target_class"] == 2]
    ht.mann_whitney(
        "H1", "Mutuários com DTI mais alto entram mais em default?",
        "A distribuição do DTI é igual em Default e Good standing.",
        "O DTI tende a ser maior em Default.",
        c2["dti"], c0["dti"], ("Default", "Good standing"), "greater",
        data=f"{len(train_clf):,} empréstimos do treino da classificação")
    two = train_clf[train_clf["target_class"] != 1]
    purpose = two["purpose"].astype(str)
    rare = purpose.value_counts(normalize=True) < 0.01
    purpose = purpose.where(~purpose.isin(rare[rare].index), "outras (<1%)")
    ht.chi2("H2", "A finalidade do empréstimo está associada ao default?",
            "Finalidade e desfecho (Default vs Good) são independentes.",
            "Existe associação entre finalidade e desfecho.",
            purpose, two["target_class"].map({0: "Good", 2: "Default"}),
            data="treino da classificação, sem a classe At risk; "
                 "finalidades com <1% agrupadas")
    ht.mann_whitney(
        "H3", "O montante pedido difere entre aceites e rejeitados?",
        "Montantes pedidos têm a mesma distribuição nos dois grupos.",
        "As distribuições diferem.",
        acc_1316["loan_amnt"], rejected["amount_requested"],
        ("Aceites", "Rejeitados"), "two-sided", data="pedidos 2013–2016")
    window = (pd.Timestamp("2013-01-01"), RISK_SCORE_CHANGE)
    rej_w = rejected[(rejected["application_date"] >= window[0])
                     & (rejected["application_date"] < window[1])]
    acc_w = acc_1316[acc_1316["issue_d"] < pd.Timestamp("2013-11-01")]
    ht.mann_whitney(
        "H4", "Candidatos com pontuação mais baixa são mais rejeitados?",
        "A pontuação tem a mesma distribuição em rejeitados e aceites.",
        "A pontuação dos rejeitados tende a ser menor.",
        rej_w["risk_score"],
        (acc_w["fico_range_low"] + acc_w["fico_range_high"]) / 2,
        ("Rejeitados", "Aceites"), "less",
        data="jan–out 2013, onde Risk_Score = FICO (escala comparável)")
    ht.welch_t(
        "H5", "Empréstimos a 60 meses têm taxas mais altas?",
        "A taxa média é igual a 36 e a 60 meses.",
        "A taxa média é maior a 60 meses.",
        train_reg.loc[train_reg["term"] == 60, "int_rate"],
        train_reg.loc[train_reg["term"] == 36, "int_rate"],
        ("60 meses", "36 meses"), "greater",
        data="treino da regressão")
    ht.mann_whitney(
        "H6", "Mutuários em default têm FICO mais baixo?",
        "O FICO tem a mesma distribuição em Good standing e Default.",
        "O FICO tende a ser maior em Good standing.",
        c0["fico_range_low"], c2["fico_range_low"],
        ("Good standing", "Default"), "greater",
        data="treino da classificação")
    ht.apply_holm()
    results = ht.to_frame()
    results.to_csv(paths.tables_dir / "hypothesis_results.csv", index=False)
    for r in ht.results:
        if r.extra is not None:
            r.extra.to_csv(tab_dir / f"{r.code}_detalhe.csv")
    print(results[["codigo", "efeito", "valor_efeito", "ic95_inf", "ic95_sup",
                   "magnitude", "p_holm"]].to_string(index=False))
    print(f"\nConcluído em {time.perf_counter() - t0:.0f}s. Figuras em "
          f"{fig_dir}")


if __name__ == "__main__":
    main()
