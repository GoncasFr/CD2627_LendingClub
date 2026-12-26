"""Fase 4: análise dos resultados (não retreina nenhum modelo).

Lê outputs/models/<tarefa>/ (gravado pelo run_models.py) e produz as
tabelas e figuras da comparação de modelos. Ver o módulo
lendingclub.results para a justificação de cada análise.

Como correr (raiz do projeto, .venv ativo):
    python scripts/analyze_results.py                   # tudo (~10-20 min)
    python scripts/analyze_results.py --sem-importancia # reutiliza a importância gravada

Saídas
------
outputs/tables/resultados/
    <tarefa>_vc_folds_comuns.csv      escolha do modelo pela VC
    <tarefa>_teste.csv                métricas no teste + IC + VC
    <tarefa>_comparacoes.csv          bootstrap emparelhado vs. escolhido
    <tarefa>_por_grau.csv, <tarefa>_por_trimestre.csv
    classificacao_bom_vs_mau.csv
    classificacao_ganhos_decil.csv   taxa de maus por decil da pontuação
    <tarefa>_importancia_<modelo>.csv
outputs/figures/resultados/
    R1_comparacao, R2_confusao, R3_roc_bom_mau, R4_regressao_erros,
    R5_classificacao_por_grau, R6_importancia, R7_mlp_curvas
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")  # gera ficheiros sem abrir janelas

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lendingclub import results as R  # noqa: E402
from lendingclub.config import RANDOM_STATE, Paths  # noqa: E402
from lendingclub.eda import FigureSaver  # noqa: E402
from lendingclub.evaluation import SELECTION  # noqa: E402

TARGET = {"regressao": "int_rate", "classificacao": "target_class"}


def test_table(out_dir, task, cv_table, preds) -> pd.DataFrame:
    """Métricas no teste (teste_resumo) + IC da métrica de seleção + VC.

    Classificação: macro e micro de precisão, sensibilidade, F1 e AUC
    (enunciado). Com uma só classe por empréstimo, a precisão, a
    sensibilidade e o F1 micro são iguais à exatidão (cada erro é ao mesmo
    tempo um falso positivo de uma classe e um falso negativo de outra).
    A AUC micro calcula-se aqui, a partir das probabilidades gravadas.
    """
    metric, _ = SELECTION[task]
    resumo = pd.read_csv(out_dir / "teste_resumo.csv").drop_duplicates(
        "modelo", keep="last").set_index("modelo")
    keep = ([c for c in ("mae", "rmse", "r2") if c in resumo]
            if task == "regression" else
            ["f1_macro", "f1_micro", "precision_macro", "precision_micro",
             "recall_macro", "recall_micro", "auc_macro", "accuracy",
             "recall_c0", "recall_c1", "recall_c2", "precision_c1",
             "precision_c2"])
    t = resumo[keep + ["fit_s", "predict_s"]].copy()
    if task == "classification" and "auc_micro" not in t:
        t.insert(t.columns.get_loc("auc_macro") + 1, "auc_micro", pd.Series(
            {m: R.auc_micro(p["real"], R.model_output(task, p))
             for m, p in preds.items()}))
    cv = cv_table.set_index("modelo")
    t[f"{metric}_ic_inf"] = resumo[f"{metric}_ic_inf"]
    t[f"{metric}_ic_sup"] = resumo[f"{metric}_ic_sup"]
    t[f"{metric}_vc_folds_comuns"] = cv[f"{metric}_vc_folds_comuns"]
    t["escolhido_pela_vc"] = cv["escolhido_pela_vc"]
    return t.loc[R._ordered(t.index)].reset_index()


def importance(paths, tarefa, task, model_name, out_dir, n_sample,
               n_repeats) -> pd.DataFrame:
    if model_name == "knn":
        print("  (kNN saltado: cada previsão demora minutos; a importância "
              "por permutação levaria horas)")
        return pd.DataFrame()
    test = pd.read_parquet(paths.processed_dir / f"{tarefa}_teste.parquet")
    sample = test.sample(min(n_sample, len(test)), random_state=RANDOM_STATE)
    pre = joblib.load(out_dir / "preprocessador.joblib")
    model = joblib.load(out_dir / f"modelo_{model_name}.joblib")
    X = pre.transform(sample).astype(np.float32)
    y = sample[TARGET[tarefa]].to_numpy()
    if task == "classification":
        y = y.astype(int)
    print(f"  importância por permutação: {model_name}, {len(X):,} linhas, "
          f"{len(R.feature_groups(X.columns))} variáveis, "
          f"{n_repeats} repetições", flush=True)
    return R.permutation_importance_grouped(task, model, X, y, n_repeats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=500,
                    help="reamostragens do bootstrap emparelhado que "
                         "compara cada modelo com o escolhido (defeito 500)")
    ap.add_argument("--sem-importancia", action="store_true",
                    help="não recalcula a importância por permutação (o passo "
                         "mais lento); reutiliza as tabelas "
                         "*_importancia_*.csv já gravadas para voltar a "
                         "desenhar a figura R6")
    ap.add_argument("--amostra-importancia", type=int, default=50_000,
                    help="linhas do teste usadas na importância por permutação")
    ap.add_argument("--repeticoes", type=int, default=3,
                    help="repetições da permutação de cada variável")
    args = ap.parse_args()

    paths = Paths()
    models_dir = paths.root / "outputs" / "models"
    tab = paths.tables_dir / "resultados"
    tab.mkdir(parents=True, exist_ok=True)
    saver = FigureSaver(paths.figures_dir / "resultados")

    summaries, chosen, imps, hist = {}, {}, {}, {}
    for tarefa in ("regressao", "classificacao"):
        task = R.TASK_EN[tarefa]
        metric, _ = SELECTION[task]
        out_dir = models_dir / tarefa
        print(f"\n######## {tarefa.upper()} ########", flush=True)
        preds = R.load_predictions(out_dir)

        # 1. escolha pela VC em folds comuns
        cv = R.cv_common_folds(pd.read_csv(out_dir / "cv_resultados.csv"),
                               task)
        cv.to_csv(tab / f"{tarefa}_vc_folds_comuns.csv", index=False)
        chosen[tarefa] = cv.loc[cv["escolhido_pela_vc"], "modelo"].iloc[0]
        print(cv.drop(columns="params").round(4).to_string(index=False))
        print(f"-> Escolhido pela VC (folds {cv['folds_comuns'].iloc[0]}): "
              f"{chosen[tarefa]}")

        # teste: métricas + IC
        t = test_table(out_dir, task, cv, preds)
        t.round(4).to_csv(tab / f"{tarefa}_teste.csv", index=False)
        summaries[tarefa] = pd.DataFrame({
            "modelo": t["modelo"], "valor": t[metric],
            "ic_inf": t[f"{metric}_ic_inf"], "ic_sup": t[f"{metric}_ic_sup"]})

        # 2. bootstrap emparelhado contra o escolhido
        print(f"Bootstrap emparelhado ({args.n_boot} reamostragens) ...",
              flush=True)
        comp = R.paired_comparisons(task, preds, chosen[tarefa], args.n_boot)
        comp.round(5).to_csv(tab / f"{tarefa}_comparacoes.csv", index=False)
        print(comp[["modelo", "valor_modelo", "diferenca", "ic_inf",
                    "ic_sup", "p_holm", "significativo_5pct"]]
              .round(4).to_string(index=False))

        # 4. erros por grau e por trimestre
        meta = pd.read_parquet(paths.processed_dir / f"{tarefa}_teste.parquet",
                               columns=["id", "grade", "issue_d"])
        by_grade = R.errors_by_group(task, preds, meta, "grade")
        by_q = R.errors_by_group(task, preds, meta, "trimestre")
        by_grade.round(4).to_csv(tab / f"{tarefa}_por_grau.csv", index=False)
        by_q.round(4).to_csv(tab / f"{tarefa}_por_trimestre.csv",
                             index=False)

        if task == "regression":
            saver.save(R.fig_regression_errors(preds[chosen[tarefa]],
                                               by_grade, chosen[tarefa]),
                       "R4_regressao_erros")
        else:
            # 3. bom vs. mau
            bm = R.binary_metrics(preds)
            bm.round(4).to_csv(tab / "classificacao_bom_vs_mau.csv",
                               index=False)
            gains = R.gains_table(preds)
            gains.round(4).to_csv(tab / "classificacao_ganhos_decil.csv",
                                  index=False)
            print("\nBom vs. mau:\n" + bm.round(4).to_string(index=False))
            saver.save(R.fig_confusions(preds), "R2_confusao")
            saver.save(R.fig_roc_bad(preds, bm), "R3_roc_bom_mau")
            saver.save(R.fig_classification_by_grade(by_grade),
                       "R5_classificacao_por_grau")

        # 5. importância: escolhido pela VC e melhor no teste, se diferente.
        # Com --sem-importancia, reutiliza a que já está gravada (a figura
        # R6 volta a ser desenhada sem repetir o cálculo lento).
        best_test = summaries[tarefa].sort_values(
            "valor", ascending=(SELECTION[task][1] == "min"))
        best_test = best_test[best_test["modelo"] != "dummy"][
            "modelo"].iloc[0]
        for m in dict.fromkeys([chosen[tarefa], best_test]):
            saved = tab / f"{tarefa}_importancia_{m}.csv"
            if args.sem_importancia:
                if not saved.exists():
                    continue
                imp = pd.read_csv(saved)
            else:
                imp = importance(paths, tarefa, task, m, out_dir,
                                 args.amostra_importancia, args.repeticoes)
                if imp.empty:
                    continue
                imp.round(5).to_csv(saved, index=False)
            unit = ("aumento do RMSE" if task == "regression"
                    else "queda da AUC bom vs. mau")
            imps[f"{R.TASK_TITLE[tarefa]}: {R.MODEL_LABEL[m]} ({unit})"] = imp
            print(imp.head(10).round(4).to_string(index=False))

        h = out_dir / "mlp_historia.csv"
        if h.exists():
            hist[f"MLP — {R.TASK_TITLE[tarefa]}"] = pd.read_csv(h)
        plt.close("all")

    saver.save(R.fig_comparison(summaries, chosen), "R1_comparacao")
    if imps:
        saver.save(R.fig_importance(imps), "R6_importancia")
    if hist:
        saver.save(R.fig_learning_curves(hist), "R7_mlp_curvas")
    plt.close("all")
    print("\nConcluído.")


if __name__ == "__main__":
    main()
