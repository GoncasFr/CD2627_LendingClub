"""Etapa 3 (parte 1): gera todas as figuras, tabelas e testes de hipóteses.

Pré-requisitos: scripts/build_datasets.py (parquet) e src/profiling.py
(outputs/profiling/). Só usa partições de TREINO e, para o ficheiro
rejected, o período 2013-2016 (fora dos testes das duas tarefas).

Os cálculos vivem no pacote (lendingclub.eda, lendingclub.analysis); este
script e o notebook 01 chamam as mesmas funções.

Como correr:
    python scripts/run_eda.py

Saídas:
    outputs/figures/eda/   A1..F3 em PNG (notebook) e PDF (LaTeX)
    outputs/tables/eda/    tabela de evidência de cada figura
    outputs/tables/hypothesis_results.csv   H1..H6 com Holm, efeitos e IC
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")  # gera ficheiros sem abrir janelas

from lendingclub.analysis import (load_eda_data, numeric_columns,  # noqa: E402
                                  raw_numeric, run_hypotheses,
                                  states_2013_2016)
from lendingclub.config import RISK_SCORE_CHANGE, ProjectConfig  # noqa: E402
from lendingclub.eda import EDAPlotter, FigureSaver  # noqa: E402
from lendingclub.eligibility import (BLOCK_B, SEC_APP,  # noqa: E402
                                     ColumnEligibility)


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
    d = load_eda_data(paths)

    print("-> A. Qualidade dos dados")
    candidates = (ColumnEligibility().features_for("classificacao")
                  + BLOCK_B + SEC_APP)
    run("A1_omissos_por_ano",
        eda.fig_a1_missing_by_year(d.missing_by_year, candidates))
    run("A2_log_clipping", eda.fig_a2_clipping(d.train_reg))
    run("A3_perfil_mutuario", eda.fig_a3_borrower_profile(d.train_reg))

    print("-> B. Alvos")
    run("B1_int_rate", eda.fig_b1_int_rate(d.train_reg))
    run("B2_int_rate_sub_grade", eda.fig_b2_rate_by_subgrade(d.train_reg))
    run("B3_classes_por_semestre", eda.fig_b3_class_balance(d.train_clf))

    print("-> C. Relações com os alvos")
    run("C1_taxa_vs_perfil", eda.fig_c1_rate_relations(d.train_reg))
    run("C2_default_por_decil", eda.fig_c2_default_by_decile(d.train_clf))
    run("C3_default_por_categoria", eda.fig_c3_default_by_category(d.train_clf))
    run("C4_distribuicoes_por_classe",
        eda.fig_c4_class_conditional(d.train_clf))

    print("-> D. Associações")
    run("D1_correlacao",
        eda.fig_d1_correlation(d.train_clf, numeric_columns("classificacao")))
    diag = eda.feature_diagnostics(d.train_reg, d.train_clf,
                                   raw_numeric("regressao"),
                                   raw_numeric("classificacao"))
    run("D2_diagnostico_features", eda.fig_d2_feature_diagnostics(diag))

    print("-> E. Tempo e composição")
    run("E1_taxa_por_grau_tempo", eda.fig_e1_rate_by_grade_time(d.train_reg))
    run("E2_composicao", eda.fig_e2_composition(d.train_reg))
    run("E3_limites_politica",
        eda.fig_e3_policy_limits(d.train_reg, d.train_clf))

    print("-> F. Rejeitados e estados")
    acc_year = d.acc_1316.groupby(d.acc_1316["issue_d"].dt.year).size()
    run("F1_volumes",
        eda.fig_f1_volumes(acc_year, d.rejected_by_year.loc[2013:2016]))
    run("F2_risk_score",
        eda.fig_f2_risk_score(d.rejected, d.acc_1316, RISK_SCORE_CHANGE))
    states = states_2013_2016(d)
    run("F3_estados", eda.fig_f3_states(states))
    states.to_csv(paths.tables_dir / "states_aggregates_2013_2016.csv")

    print("-> Testes de hipóteses (H1..H6)")
    ht = run_hypotheses(d, random_state=cfg.random_state)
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
