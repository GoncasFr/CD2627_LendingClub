"""Análises de sensibilidade (D17): leitura dos resultados e veredictos.

Não treina modelos: lê outputs/tables/sensibilidade/ (gravado pelo
run_sensitivity.py) e compara com a corrida principal. Para cada hipótese
aplica a regra registada no decisoes.md ANTES de correr. Demora segundos.

Como correr (raiz do projeto, .venv ativo):
    python scripts/analyze_sensitivity.py

Saídas
------
outputs/tables/sensibilidade/resumo/
    veredictos.csv                 uma linha por hipótese (A–H)
    A_otimismo.csv  B_metricas.csv  F_sementes.csv  G_coorte_madura.csv
    C_curvas.csv  C_plano.csv  C_knn.csv  D_amostra_vs_completa.csv
    E_pesquisa.csv  E_curvas.csv  E_escolha_familia.csv  H_clustering.csv
    folds_incoerentes.csv          diagnóstico de corrupção silenciosa
outputs/figures/sensibilidade/
    S1_divisao_aleatoria, S2_curvas_aprendizagem, S3_sementes, S4_pesquisa
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # gera ficheiros sem abrir janelas

import pandas as pd  # noqa: E402

from lendingclub import sensitivity_report as S  # noqa: E402
from lendingclub.config import Paths  # noqa: E402
from lendingclub.eda import FigureSaver  # noqa: E402


def main() -> None:
    paths = Paths()
    sens = paths.tables_dir / "sensibilidade"
    out = sens / "resumo"
    out.mkdir(parents=True, exist_ok=True)
    saver = FigureSaver(paths.root / "outputs" / "figures" / "sensibilidade")

    data = S.load_all(sens)
    ref = S.load_reference(paths.tables_dir)
    verdicts = []

    t, v = S.analyse_a(data["A"], ref)
    t.to_csv(out / "A_otimismo.csv", index=False)
    saver.save(S.fig_a(t), "S1_divisao_aleatoria")
    verdicts.append(v)

    t, v = S.analyse_b(data["B"], ref)
    t.to_csv(out / "B_metricas.csv", index=False)
    verdicts.append(v)

    t, v = S.analyse_f(data["F"], ref)
    t.to_csv(out / "F_sementes.csv", index=False)
    saver.save(S.fig_f(data["F"], t), "S3_sementes")
    verdicts.append(v)

    t, v = S.analyse_g(data["G"], ref)
    t.to_csv(out / "G_coorte_madura.csv", index=False)
    verdicts.append(v)

    curves, plano, knn, v = S.analyse_c(data["C"])
    curves.to_csv(out / "C_curvas.csv", index=False)
    plano.to_csv(out / "C_plano.csv", index=False)
    knn.to_csv(out / "C_knn.csv", index=False)
    saver.save(S.fig_c(curves, knn), "S2_curvas_aprendizagem")
    verdicts.append(v)

    t, v = S.analyse_d(data["D"])
    t.to_csv(out / "D_amostra_vs_completa.csv", index=False)
    verdicts.append(v)

    logs = {"regressao": data["E_regressao"],
            "classificacao": data["E_classificacao"]}
    t, ecurves, fam, v = S.analyse_e(logs)
    t.to_csv(out / "E_pesquisa.csv", index=False)
    ecurves.to_csv(out / "E_curvas.csv", index=False)
    fam.to_csv(out / "E_escolha_familia.csv", index=False)
    saver.save(S.fig_e(ecurves), "S4_pesquisa")
    verdicts.append(v)

    t, v = S.analyse_h(data, ref)
    t.to_csv(out / "H_clustering.csv", index=False)
    verdicts.append(v)

    # I (D21): opcional, só se já correu (run_sensitivity.py --so I)
    data_i = S.load_i(sens)
    if data_i is not None:
        data_i["validacao"].to_csv(out / "I_validacao_regra.csv", index=False)
        data_i["rotulos"] is not None and data_i["rotulos"].to_csv(
            out / "I_rotulos_treino.csv", index=False)
        t, vs = S.analyse_i(data_i, ref)
        t.to_csv(out / "I_metricas.csv", index=False)
        verdicts.extend(vs)
    else:
        print("(Análise I ainda não correu: python scripts/run_sensitivity.py --so I)")

    # Diagnóstico: folds incoerentes nas pesquisas (só se reporta)
    diag = pd.concat([S.fold_outliers(log).assign(tarefa=tarefa)
                      for tarefa, log in logs.items()], ignore_index=True)
    diag.to_csv(out / "folds_incoerentes.csv", index=False)

    vt = pd.DataFrame(verdicts)
    vt.to_csv(out / "veredictos.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 120)
    print("\nVeredictos (regras da D17 e da D21):")
    for r in vt.itertuples():
        print(f"  {r.exp}. {r.suposicao}: {r.veredicto.upper()}\n"
              f"     {r.resultado}")
    print(f"\nFolds incoerentes (diagnóstico, não exclui nada): {len(diag)}")
    if len(diag):
        print(diag[["tarefa", "model", "fold_incoerente", "desvio_pct",
                    "valores"]].round(1).to_string(index=False))
    print(f"\nTabelas: {out}\nFiguras: {saver.out_dir}")


if __name__ == "__main__":
    main()
