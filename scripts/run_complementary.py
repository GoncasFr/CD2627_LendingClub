"""Fase 4: análises complementares (coorte madura, proporções, equidade).

Ver o módulo lendingclub.complementary para o desenho e as limitações.
Requer que o run_models.py e o analyze_results.py já tenham corrido.

Como correr (raiz do projeto, .venv ativo; < 15 min):
    python scripts/run_complementary.py
    python scripts/run_complementary.py --so madura      # ou proporcoes,
                                                          # equidade
Saídas
------
outputs/tables/complementares/
    madura_coorte.csv, madura_resultados.csv
    proporcoes.csv
    equidade_classificacao_<grupo>.csv, equidade_regressao_<grupo>.csv,
    equidade_diferencas.csv
outputs/figures/complementares/
    C1_madura, C2_calibracao_<modelo>, C3_equidade_classificacao,
    C4_equidade_regressao
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")  # gera ficheiros sem abrir janelas

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from lendingclub import complementary as C  # noqa: E402
from lendingclub import results as R  # noqa: E402
from lendingclub.config import Paths  # noqa: E402
from lendingclub.eda import FigureSaver  # noqa: E402
from lendingclub.evaluation import aligned_proba  # noqa: E402
from lendingclub.models.registry import classification_models  # noqa: E402
from lendingclub.models.torch_mlp import torch_available  # noqa: E402
from lendingclub.preprocessing import build_preprocessor  # noqa: E402

MATURE_MODELS = ["dummy", "logistica", "floresta", "hgb", "mlp"]


def best_params(models_dir, tarefa) -> dict:
    t = pd.read_csv(models_dir / tarefa / "teste_resumo.csv")
    t = t.drop_duplicates("modelo", keep="last")
    return {m: json.loads(p) for m, p in zip(t["modelo"], t["params"])}


def chosen_model(paths, tarefa) -> str:
    f = paths.tables_dir / "resultados" / f"{tarefa}_vc_folds_comuns.csv"
    t = pd.read_csv(f)
    return t.loc[t["escolhido_pela_vc"], "modelo"].iloc[0]


def run_mature(paths, models_dir, tab, saver, n_boot):
    print("=== 1. Coorte madura (36 meses) ===", flush=True)
    load = lambda part: pd.read_parquet(  # noqa: E731
        paths.processed_dir / f"madura_{part}.parquet").sort_values(
        "issue_d", kind="stable").reset_index(drop=True)
    train, test, info = C.mature_36m(load("treino"), load("teste"))
    info.round(3).to_csv(tab / "madura_coorte.csv", index=False)
    print(info.round(2).to_string(index=False))

    pre = build_preprocessor("classificacao").fit(train)
    X_tr = pre.transform(train).astype(np.float32)
    X_te = pre.transform(test).astype(np.float32)
    y_tr = train["target_default"].to_numpy().astype(int)
    y_te = test["target_default"].to_numpy().astype(int)
    params = best_params(models_dir, "classificacao")
    specs = {s.name: s for s in classification_models()}
    rows, curves = [], {}
    for m in MATURE_MODELS:
        if m == "mlp" and not torch_available():
            continue
        p = params.get(m, {})
        print(f"  {m} {p}", flush=True)
        model = specs[m].make(p).fit(X_tr, y_tr)
        score = aligned_proba(model, X_te, [0, 1])[:, 1]
        r = C.binary_eval(y_te, score, n_boot)
        rows.append({"modelo": m, **r})
        fpr, tpr, _ = roc_curve(y_te, score)
        curves[m] = (fpr, tpr)
        print(f"    AUC {r['auc']:.4f} [{r['auc_ic_inf']:.4f}; "
              f"{r['auc_ic_sup']:.4f}]  KS {r['ks']:.3f}", flush=True)
    table = pd.DataFrame(rows)
    table.round(4).to_csv(tab / "madura_resultados.csv", index=False)

    main = paths.tables_dir / "resultados" / "classificacao_bom_vs_mau.csv"
    main_auc = (pd.read_csv(main).set_index("modelo")["auc_mau"]
                if main.exists() else None)
    saver.save(C.fig_mature(curves, table, main_auc), "C1_madura")
    plt.close("all")


def run_prior_shift(paths, models_dir, tab, saver):
    print("\n=== 2. Mudança de proporções ===", flush=True)
    preds = R.load_predictions(models_dir / "classificacao")
    params = best_params(models_dir, "classificacao")
    y_train = pd.read_parquet(
        paths.processed_dir / "classificacao_treino.parquet",
        columns=["target_class"])["target_class"]
    train_prior = C.class_prior(y_train)
    print("Proporções do treino: " + ", ".join(
        f"{C.CLASS_NAMES[c]} {100 * v:.2f}%"
        for c, v in zip(C.LABELS, train_prior)))
    table = C.prior_shift_table(preds, params, train_prior)
    table.round(4).to_csv(tab / "proporcoes.csv", index=False)
    show = ["modelo", "variante", "prop_At risk", "f1_macro", "exatidao",
            "sens_at_risk", "sens_default", "log_loss"]
    print(table[show].round(4).to_string(index=False))
    for m in dict.fromkeys([chosen_model(paths, "classificacao"),
                            "logistica"]):
        if m not in preds:
            continue
        y_bad = (preds[m]["real"].to_numpy() != 0).astype(int)
        variants = C.adjusted_probabilities(preds[m], params.get(m, {}),
                                            train_prior)
        saver.save(C.fig_calibration(
            y_bad, variants, f"{R.MODEL_LABEL[m]}: calibração de P(mau)"),
            f"C2_calibracao_{m}")
    plt.close("all")


def run_fairness(paths, models_dir, tab, saver):
    print("\n=== 3. Equidade ===", flush=True)
    gaps = []
    clf_tables = {}
    preds = R.load_predictions(models_dir / "classificacao")
    preds = {m: p for m, p in preds.items() if m != "dummy"}
    meta = pd.read_parquet(paths.processed_dir / "classificacao_teste.parquet",
                           columns=["id", "addr_state", "home_ownership"])
    for group in ("regiao", "habitacao"):
        t = C.fairness_classification(preds, meta, group)
        t.round(4).to_csv(tab / f"equidade_classificacao_{group}.csv",
                          index=False)
        clf_tables[group] = t
        gaps.append(C.fairness_gaps(t, group, ["sensibilidade",
                                               "falsos_alarmes",
                                               "auc_mau", "taxa_maus_pct"])
                    .assign(tarefa="classificacao"))
        chosen = chosen_model(paths, "classificacao")
        print(f"\nClassificação por {group} ({chosen}):")
        print(t[t["modelo"] == chosen].drop(columns="modelo").round(3)
              .to_string(index=False))
    shown = list(dict.fromkeys([chosen_model(paths, "classificacao"),
                                "logistica", "mlp"]))
    saver.save(C.fig_fairness(clf_tables, [m for m in shown if m in preds]),
               "C3_equidade_classificacao")

    reg_tables = {}
    preds = R.load_predictions(models_dir / "regressao")
    preds = {m: p for m, p in preds.items() if m != "dummy"}
    meta = pd.read_parquet(paths.processed_dir / "regressao_teste.parquet",
                           columns=["id", "addr_state", "home_ownership"])
    chosen = chosen_model(paths, "regressao")
    for group in ("regiao", "habitacao"):
        t = C.fairness_regression(preds, meta, group)
        t.round(4).to_csv(tab / f"equidade_regressao_{group}.csv",
                          index=False)
        reg_tables[group] = t
        gaps.append(C.fairness_gaps(t, group, ["vies", "mae"])
                    .assign(tarefa="regressao"))
        print(f"\nRegressão por {group} ({chosen}):")
        print(t[t["modelo"] == chosen].drop(columns="modelo").round(3)
              .to_string(index=False))
    saver.save(C.fig_regression_fairness(reg_tables, chosen),
               "C4_equidade_regressao")
    pd.concat(gaps, ignore_index=True).round(4).to_csv(
        tab / "equidade_diferencas.csv", index=False)
    plt.close("all")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", choices=["madura", "proporcoes", "equidade"],
                    default=None, help="corre só uma das três análises")
    ap.add_argument("--n-boot", type=int, default=200,
                    help="reamostragens do bootstrap dos IC (defeito 200)")
    args = ap.parse_args()
    paths = Paths()
    models_dir = paths.root / "outputs" / "models"
    tab = paths.tables_dir / "complementares"
    tab.mkdir(parents=True, exist_ok=True)
    saver = FigureSaver(paths.figures_dir / "complementares")
    if args.so in (None, "madura"):
        run_mature(paths, models_dir, tab, saver, args.n_boot)
    if args.so in (None, "proporcoes"):
        run_prior_shift(paths, models_dir, tab, saver)
    if args.so in (None, "equidade"):
        run_fairness(paths, models_dir, tab, saver)
    print("\nConcluído.")


if __name__ == "__main__":
    main()
