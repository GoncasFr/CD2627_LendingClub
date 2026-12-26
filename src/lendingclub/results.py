"""Análise dos resultados da Fase 4 (sem retreinar modelos).

Lê o que o run_models.py gravou em outputs/models/<tarefa>/ e responde:

  1. Qual é o modelo escolhido? Pela regra fixada ANTES de ver o teste
     (D10): a melhor métrica na validação cruzada. Os modelos caros só foram
     avaliados nos 2 folds mais recentes, por isso a comparação ENTRE
     famílias usa só os folds comuns a todos (`cv_common_folds`). O teste
     descreve o desempenho de todos, mas não serve para escolher.
  2. As diferenças no teste são reais? Bootstrap EMPARELHADO (as mesmas
     reamostragens para todos os modelos), com valor-p e correção de Holm
     para as várias comparações (`paired_comparisons`).
  3. Bom vs. mau: At risk + Default contra Good standing, a partir das
     probabilidades gravadas. Só métricas que não dependem de um limiar
     (AUC, precisão média, KS): escolher um limiar a olhar para o teste
     seria usar o teste para afinar.
  4. Onde erram: por grau de risco (A–G) e por trimestre de emissão
     (deriva temporal e seguimento mais curto no fim do teste).
  5. Que variáveis pesam: importância por permutação POR VARIÁVEL ORIGINAL
     (`feature_groups`): as colunas que vêm da mesma variável (categorias
     de uma variável categórica, indicador de omisso, "nunca teve") são
     baralhadas em conjunto; e taxa, grau e sub-grau formam um só grupo,
     porque são quase a mesma informação e, baralhadas uma a uma, cada uma
     pareceria pouco importante (as outras substituem-na).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from .config import CLASS_NAMES, RANDOM_STATE
from .eda import SERIES, TEXT_2, apply_style
from .evaluation import SELECTION, aligned_proba
from .preprocessing import CATEGORICAL, CLF_CATEGORICAL

TASK_EN = {"regressao": "regression", "classificacao": "classification"}
TASK_TITLE = {"regressao": "Regressão", "classificacao": "Classificação"}
LABELS = [0, 1, 2]
MODEL_ORDER = ["dummy", "ridge", "logistica", "arvore", "floresta", "hgb",
               "knn", "mlp"]
MODEL_LABEL = {"dummy": "Dummy", "ridge": "Ridge", "logistica": "Logística",
               "arvore": "Árvore", "floresta": "Floresta", "hgb": "HGB",
               "knn": "kNN", "mlp": "MLP"}
MODEL_COLOR = {"dummy": "#9a9a9a", "ridge": SERIES[0],
               "logistica": SERIES[0], "arvore": SERIES[3],
               "floresta": SERIES[5], "hgb": SERIES[1], "knn": SERIES[4],
               "mlp": SERIES[6]}
PRICE_GROUP = "preço: taxa + grau + sub-grau"
PRICE_COLUMNS = {"int_rate", "grade_num", "sub_grade_num"}


def _ordered(models: Sequence[str]) -> List[str]:
    return sorted(models, key=lambda m: MODEL_ORDER.index(m)
                  if m in MODEL_ORDER else 99)


# ---------------------------------------------------------------------------
# Leitura
# ---------------------------------------------------------------------------

def load_predictions(out_dir: Path) -> Dict[str, pd.DataFrame]:
    preds = {}
    for f in sorted(Path(out_dir).glob("previsoes_*.parquet")):
        preds[f.stem.replace("previsoes_", "")] = pd.read_parquet(f)
    if not preds:
        raise FileNotFoundError(f"Sem previsões em {out_dir}")
    ids = {m: tuple(p["id"].to_numpy()[:5]) for m, p in preds.items()}
    if len(set(ids.values())) != 1:
        raise ValueError("Os ficheiros de previsões não estão alinhados.")
    return {m: preds[m] for m in _ordered(preds)}


def model_output(task: str, pred: pd.DataFrame) -> np.ndarray:
    if task == "regression":
        return pred["previsto"].to_numpy()
    return pred[[f"p_{c}" for c in LABELS]].to_numpy()


# ---------------------------------------------------------------------------
# 1. Escolha pela validação cruzada em folds comuns
# ---------------------------------------------------------------------------

CV_OTHER_METRICS = {
    "regression": ["mae", "r2"],
    "classification": ["accuracy", "precision_macro", "recall_macro",
                       "f1_micro", "auc_macro"],
}


def auc_micro(y_true, proba: np.ndarray, labels=LABELS) -> float:
    """AUC micro: junta os pares (empréstimo, classe) de todas as classes
    numa só curva ROC (indicador 1 se o empréstimo é dessa classe)."""
    y_true = np.asarray(y_true)
    onehot = (y_true[:, None] == np.asarray(labels)[None, :]).astype(int)
    return float(roc_auc_score(onehot.ravel(), np.asarray(proba).ravel()))


def cv_common_folds(cv: pd.DataFrame, task: str) -> pd.DataFrame:
    """Melhor configuração de cada modelo e a sua métrica em folds comuns.

    A melhor configuração é a escolhida pelo run_models.py (média nos folds
    do próprio modelo). Depois recalcula-se a média só nos folds avaliados
    por TODOS os modelos, para comparar famílias em pé de igualdade.
    """
    metric, sense = SELECTION[task]
    ok = cv[cv["status"] == "ok"].copy()
    best = (ok.sort_values(metric, ascending=(sense == "min"))
              .groupby("model", sort=False).head(1).set_index("model"))
    per_fold = {}
    for model, row in best.iterrows():
        folds = [int(f) for f in str(row["folds"]).split(",")]
        vals = [float(v) for v in str(row[f"{metric}_por_fold"]).split(",")]
        per_fold[model] = dict(zip(folds, vals))
    common = sorted(set.intersection(*(set(d) for d in per_fold.values())))
    # outras métricas (média nos folds do próprio modelo; só a de seleção
    # tem o valor de cada fold gravado)
    others = [c for c in (CV_OTHER_METRICS[task]) if c in best.columns]
    rows = []
    for model in _ordered(best.index):
        d = per_fold[model]
        own = np.array(list(d.values()))
        com = np.array([d[f] for f in common])
        rows.append({"modelo": model,
                     f"{metric}_vc_folds_proprios": best.loc[model, metric],
                     # desvio-padrão entre folds (ddof=0, como em
                     # evaluation.evaluate_cv): variação ao longo do tempo
                     f"{metric}_dp_folds_proprios": float(own.std()),
                     "folds_proprios": best.loc[model, "folds"],
                     f"{metric}_por_fold": best.loc[model,
                                                    f"{metric}_por_fold"],
                     f"{metric}_vc_folds_comuns": float(com.mean()),
                     f"{metric}_dp_folds_comuns": float(com.std()),
                     "folds_comuns": ",".join(map(str, common)),
                     **{f"{c}_vc_folds_proprios": best.loc[model, c]
                        for c in others},
                     "params": best.loc[model, "params"]})
    out = pd.DataFrame(rows)
    col = f"{metric}_vc_folds_comuns"
    candidates = out[out["modelo"] != "dummy"]
    pick = (candidates[col].idxmin() if sense == "min"
            else candidates[col].idxmax())
    out["escolhido_pela_vc"] = out.index == pick
    return out


# ---------------------------------------------------------------------------
# 2. Bootstrap emparelhado
# ---------------------------------------------------------------------------

def _fast_metric(task: str, metric: str) -> Callable:
    """Versões rápidas da métrica de seleção (são chamadas milhares de vezes)."""
    if task == "regression":
        if metric == "rmse":
            return lambda y, o: float(np.sqrt(np.mean((o - y) ** 2)))
        if metric == "mae":
            return lambda y, o: float(np.mean(np.abs(o - y)))
        raise ValueError(metric)

    def f1_macro(y, proba):
        pred = proba.argmax(axis=1)
        cm = np.bincount(y * 3 + pred, minlength=9).reshape(3, 3)
        tp = np.diag(cm).astype(float)
        prec = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0) > 0)
        rec = np.divide(tp, cm.sum(1), out=np.zeros(3), where=cm.sum(1) > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3),
                       where=(prec + rec) > 0)
        return float(f1.mean())
    if metric != "f1_macro":
        raise ValueError(metric)
    return f1_macro


def holm(pvalues: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_comparisons(task: str, preds: Dict[str, pd.DataFrame],
                       reference: str, n_boot: int = 500,
                       random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Cada modelo comparado com o de referência, nas MESMAS reamostragens.

    diferenca = métrica(modelo) - métrica(referência). Valor-p bilateral
    do bootstrap: 2 × min(fração de diferenças ≤ 0, fração ≥ 0).
    """
    metric, sense = SELECTION[task]
    fn = _fast_metric(task, metric)
    y = preds[reference]["real"].to_numpy()
    if task == "classification":
        y = y.astype(int)
    outs = {m: model_output(task, p) for m, p in preds.items()}
    rng = np.random.default_rng(random_state)
    n = len(y)
    point = {m: fn(y, o) for m, o in outs.items()}
    diffs = {m: [] for m in outs if m != reference}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ref = fn(y[idx], outs[reference][idx])
        for m in diffs:
            diffs[m].append(fn(y[idx], outs[m][idx]) - ref)
    rows = []
    for m, d in diffs.items():
        d = np.asarray(d)
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        lo, hi = np.percentile(d, [2.5, 97.5])
        better = (point[m] < point[reference]) if sense == "min" \
            else (point[m] > point[reference])
        rows.append({"modelo": m, "referencia": reference, "metrica": metric,
                     "valor_modelo": point[m],
                     "valor_referencia": point[reference],
                     "diferenca": point[m] - point[reference],
                     "ic_inf": lo, "ic_sup": hi, "p_bootstrap": p,
                     "melhor_que_referencia": better})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_bootstrap"])
    out["significativo_5pct"] = out["p_holm"] < 0.05
    return out


# ---------------------------------------------------------------------------
# 3. Bom vs. mau
# ---------------------------------------------------------------------------

def bad_score(pred: pd.DataFrame) -> np.ndarray:
    """Probabilidade de 'mau' = P(At risk) + P(Default).

    Com class_weight="balanced" estas probabilidades NÃO estão calibradas
    (estão inflacionadas para as classes raras), mas a ordem dos
    empréstimos mantém-se, e é só a ordem que estas métricas usam.
    """
    return pred["p_1"].to_numpy() + pred["p_2"].to_numpy()


def binary_metrics(preds: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for m, p in preds.items():
        y = (p["real"].to_numpy() != 0).astype(int)
        s = bad_score(p)
        fpr, tpr, _ = roc_curve(y, s)
        auc = roc_auc_score(y, s)
        rows.append({"modelo": m, "auc_mau": auc,
                     # Gini = 2·AUC − 1: a forma habitual de reportar a
                     # discriminação em risco de crédito
                     "gini": 2 * auc - 1,
                     "precisao_media_mau": average_precision_score(y, s),
                     "ks": float(np.max(tpr - fpr)),
                     "taxa_mau_real": y.mean()})
    return pd.DataFrame(rows)


def gains_table(preds: Dict[str, pd.DataFrame], n_bins: int = 10
                ) -> pd.DataFrame:
    """Tabela de ganhos por decil da pontuação de risco (bom vs. mau).

    Decil 1 = os 10% de empréstimos com MAIS risco segundo o modelo. Para
    cada decil: taxa de maus, % de todos os maus capturados até aí
    (acumulada) e lift (taxa do decil / taxa média). É o formato habitual
    dos relatórios de modelos de crédito: diz, por exemplo, quantos maus se
    evitam recusando os 10% piores.
    """
    rows = []
    for m, p in preds.items():
        y = (p["real"].to_numpy() != 0).astype(int)
        s = bad_score(p)
        # ordem por risco decrescente; empates resolvidos pela posição
        order = np.argsort(-s, kind="stable")
        dec = np.empty(len(s), int)
        dec[order] = np.arange(len(s)) * n_bins // len(s) + 1
        base = y.mean()
        total_bad = y.sum()
        cum = 0
        for d in range(1, n_bins + 1):
            yd = y[dec == d]
            cum += yd.sum()
            rows.append({"modelo": m, "decil": d, "n": len(yd),
                         "pontuacao_min": float(s[dec == d].min()),
                         "taxa_maus_pct": 100 * yd.mean(),
                         "maus_capturados_acum_pct": 100 * cum / total_bad,
                         "lift": yd.mean() / base})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Erro por grupo
# ---------------------------------------------------------------------------

def add_test_context(pred: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Junta grau e trimestre de emissão (do parquet de teste) por id."""
    m = meta.set_index("id")
    out = pred.copy()
    out["grade"] = out["id"].map(m["grade"]).astype(str)
    q = pd.to_datetime(out["id"].map(m["issue_d"])).dt.to_period("Q")
    out["trimestre"] = q.astype(str)
    return out


def errors_by_group(task: str, preds: Dict[str, pd.DataFrame],
                    meta: pd.DataFrame, group: str) -> pd.DataFrame:
    rows = []
    for m, p in preds.items():
        d = add_test_context(p, meta)
        for g, s in d.groupby(group, sort=True):
            row = {"modelo": m, group: g, "n": len(s)}
            if task == "regression":
                res = s["previsto"] - s["real"]
                row.update({"taxa_real_media": s["real"].mean(),
                            "taxa_prevista_media": s["previsto"].mean(),
                            "vies": res.mean(), "mae": res.abs().mean()})
            else:
                y = (s["real"] != 0).astype(int)
                row.update({"taxa_mau_real_pct": 100 * y.mean(),
                            "score_mau_medio": bad_score(s).mean(),
                            "auc_mau": (roc_auc_score(y, bad_score(s))
                                        if 0 < y.sum() < len(y) else np.nan),
                            "f1_macro": _fast_metric(task, "f1_macro")(
                                s["real"].to_numpy().astype(int),
                                model_output(task, s))})
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Importância por permutação, por variável original
# ---------------------------------------------------------------------------

def feature_groups(columns: Sequence[str]) -> Dict[str, List[str]]:
    """Agrupa as colunas do pré-processamento pela variável de origem."""
    cats = sorted(set(CATEGORICAL) | set(CLF_CATEGORICAL), key=len,
                  reverse=True)
    groups: Dict[str, List[str]] = {}
    for col in columns:
        name = col.split("__", 1)[1] if "__" in col else col
        if name.startswith("missingindicator_"):
            name = name[len("missingindicator_"):]
        elif col.startswith("categorias__"):
            name = next((c for c in cats if name.startswith(c + "_")), name)
        elif name.endswith("_never"):
            name = name[:-len("_never")]
        if name in PRICE_COLUMNS:
            name = PRICE_GROUP
        groups.setdefault(name, []).append(col)
    return groups


def permutation_importance_grouped(
        task: str, model, X: pd.DataFrame, y: np.ndarray,
        n_repeats: int = 3, random_state: int = RANDOM_STATE,
        verbose: bool = False) -> pd.DataFrame:
    """Quanto piora o modelo quando se baralha cada variável original.

    Métrica: RMSE (regressão) ou AUC bom vs. mau (classificação, não
    depende de limiar). importancia > 0 = o modelo usa essa variável.
    """
    Xv = X.to_numpy(dtype=np.float32, copy=True)
    cols = list(X.columns)
    pos = {c: i for i, c in enumerate(cols)}

    def score(arr):
        frame = pd.DataFrame(arr, columns=cols)
        if task == "regression":
            o = model.predict(frame)
            return float(np.sqrt(np.mean((o - y) ** 2)))
        p = aligned_proba(model, frame, LABELS)
        return roc_auc_score(y != 0, p[:, 1] + p[:, 2])

    base = score(Xv)
    rng = np.random.default_rng(random_state)
    rows = []
    for name, members in feature_groups(cols).items():
        idx = [pos[c] for c in members]
        drops = []
        for _ in range(n_repeats):
            perm = rng.permutation(len(Xv))
            saved = Xv[:, idx].copy()
            Xv[:, idx] = saved[perm]                 # mesma permutação
            s = score(Xv)
            Xv[:, idx] = saved
            drops.append(s - base if task == "regression" else base - s)
        rows.append({"variavel": name, "n_colunas": len(idx),
                     "importancia": float(np.mean(drops)),
                     "importancia_dp": float(np.std(drops))})
        if verbose:
            print(f"    {name}: {np.mean(drops):+.4f}", flush=True)
    out = pd.DataFrame(rows).sort_values("importancia", ascending=False)
    out["metrica_base"] = base
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def fig_comparison(summary: Dict[str, pd.DataFrame],
                   chosen: Dict[str, str]):
    """R1: métrica de seleção no teste com IC 95%, nas duas tarefas."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (tarefa, df) in zip(axes, summary.items()):
        task = TASK_EN[tarefa]
        metric, sense = SELECTION[task]
        d = df.sort_values("valor", ascending=(sense == "max"))
        y = np.arange(len(d))
        for i, (_, r) in enumerate(d.iterrows()):
            ax.errorbar(r["valor"], i, xerr=[[r["valor"] - r["ic_inf"]],
                                              [r["ic_sup"] - r["valor"]]],
                        fmt="o", ms=6, capsize=3, lw=1.6,
                        color=MODEL_COLOR.get(r["modelo"], TEXT_2))
        ax.set_yticks(y)
        ax.set_yticklabels([MODEL_LABEL.get(m, m) + (" ★" if m == chosen[
            tarefa] else "") for m in d["modelo"]])
        ax.set_xlabel(f"{metric.upper().replace('_', ' ')} no teste "
                      f"({'menor' if sense == 'min' else 'maior'} = melhor)")
        ax.set_title("Regressão (teste 2018)" if task == "regression"
                     else "Classificação (teste 2017–2018)")
        ax.grid(axis="y", visible=False)
    fig.text(0.01, -0.02, "Barras: IC 95% por bootstrap (na regressão, mais "
             "estreitos do que os pontos). ★ = escolhido pela validação "
             "cruzada (regra fixada antes de ver o teste).",
             fontsize=8, color=TEXT_2)
    fig.tight_layout()
    return fig


def fig_confusions(preds: Dict[str, pd.DataFrame]):
    """R2: matrizes de confusão normalizadas por linha (= sensibilidade)."""
    apply_style()
    models = [m for m in preds if m != "dummy"]
    ncol = 3
    nrow = int(np.ceil(len(models) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 3.1 * nrow))
    names = [CLASS_NAMES[c] for c in LABELS]
    for ax, m in zip(np.ravel(axes), models):
        p = preds[m]
        y, yp = p["real"].to_numpy().astype(int), p["previsto"].to_numpy()
        cm = np.bincount(y * 3 + yp.astype(int), minlength=9).reshape(3, 3)
        cmn = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{100 * cmn[i, j]:.0f}%", ha="center",
                        va="center", fontsize=9,
                        color="white" if cmn[i, j] > 0.55 else "#222222")
        ax.set_xticks(range(3))
        ax.set_xticklabels(names, fontsize=7.5)
        ax.set_yticks(range(3))
        ax.set_yticklabels(names, fontsize=7.5)
        ax.set_title(MODEL_LABEL.get(m, m))
        ax.grid(False)
    for ax in np.ravel(axes)[len(models):]:
        ax.axis("off")
    fig.supxlabel("classe prevista", fontsize=9)
    fig.supylabel("classe real", fontsize=9)
    fig.tight_layout()
    return fig


def fig_roc_bad(preds: Dict[str, pd.DataFrame], table: pd.DataFrame):
    """R3: curvas ROC de bom vs. mau."""
    apply_style()
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    auc = table.set_index("modelo")["auc_mau"]
    for m, p in preds.items():
        y = (p["real"].to_numpy() != 0).astype(int)
        fpr, tpr, _ = roc_curve(y, bad_score(p))
        ax.plot(fpr, tpr, lw=1.8, color=MODEL_COLOR.get(m, TEXT_2),
                ls="--" if m == "dummy" else "-",
                label=f"{MODEL_LABEL.get(m, m)} (AUC {auc[m]:.3f})")
    ax.plot([0, 1], [0, 1], color=TEXT_2, lw=0.8, ls=":")
    ax.set(xlabel="falsos alarmes (bons marcados como maus)",
           ylabel="maus detetados",
           title="Bom vs. mau (At risk + Default)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def fig_regression_errors(pred_best: pd.DataFrame, by_grade: pd.DataFrame,
                          best: str):
    """R4: real vs. previsto (modelo escolhido) e viés por grau."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    hb = ax.hexbin(pred_best["real"], pred_best["previsto"], gridsize=60,
                   bins="log", cmap="Blues", mincnt=1)
    lim = [5, 31]
    ax.plot(lim, lim, color=SERIES[1], lw=1.2, ls="--")
    ax.set(xlim=lim, ylim=lim, xlabel="taxa real (%)",
           ylabel="taxa prevista (%)",
           title=f"{MODEL_LABEL.get(best, best)}: real vs. previsto")
    fig.colorbar(hb, ax=ax, label="nº de empréstimos (log)")
    ax.grid(False)
    ax = axes[1]
    for m, d in by_grade.groupby("modelo", sort=False):
        if m == "dummy":
            continue
        ax.plot(d["grade"], d["vies"], "o-", lw=1.6, ms=4,
                color=MODEL_COLOR.get(m, TEXT_2), label=MODEL_LABEL.get(m, m))
    ax.axhline(0, color=TEXT_2, lw=0.8)
    ax.set(xlabel="grau atribuído pela LendingClub",
           ylabel="viés médio (previsto − real, p.p.)",
           title="Viés por grau (teste 2018)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def fig_classification_by_grade(by_grade: pd.DataFrame):
    """R5: taxa de maus por grau e AUC dentro de cada grau."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ref = by_grade.drop_duplicates("grade")
    axes[0].bar(ref["grade"], ref["taxa_mau_real_pct"], color=SERIES[0],
                width=0.65)
    axes[0].set(xlabel="grau", ylabel="% At risk + Default",
                title="Taxa real de maus por grau (teste)")
    ax = axes[1]
    for m, d in by_grade.groupby("modelo", sort=False):
        if m == "dummy":
            continue
        ax.plot(d["grade"], d["auc_mau"], "o-", lw=1.6, ms=4,
                color=MODEL_COLOR.get(m, TEXT_2), label=MODEL_LABEL.get(m, m))
    ax.axhline(0.5, color=TEXT_2, lw=0.8, ls=":")
    ax.set(xlabel="grau", ylabel="AUC bom vs. mau dentro do grau",
           title="O modelo acrescenta algo ao grau?")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def fig_importance(imp: Dict[str, pd.DataFrame], top: int = 15):
    """R6: importância por permutação (variáveis originais)."""
    apply_style()
    ncol = min(2, len(imp))
    nrow = int(np.ceil(len(imp) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 4.8 * nrow),
                             squeeze=False)
    for ax in axes.ravel()[len(imp):]:
        ax.axis("off")
    for ax, (title, d) in zip(axes.ravel(), imp.items()):
        d = d.head(top).iloc[::-1]
        ax.barh(d["variavel"], d["importancia"], xerr=d["importancia_dp"],
                color=SERIES[0], height=0.65, error_kw={"lw": 0.8})
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("aumento do RMSE quando a variável é baralhada (p.p.)"
                      if "RMSE" in title else
                      "queda da AUC bom vs. mau quando a variável é baralhada",
                      fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.axvline(0, color=TEXT_2, lw=0.8)
    fig.tight_layout()
    return fig


def fig_learning_curves(histories: Dict[str, pd.DataFrame]):
    """R7: perda de treino e de validação interna da MLP por época."""
    apply_style()
    fig, axes = plt.subplots(1, len(histories),
                             figsize=(5.4 * len(histories), 3.4))
    axes = np.atleast_1d(axes)
    for ax, (title, h) in zip(axes, histories.items()):
        ep = np.arange(1, len(h) + 1)
        ax.plot(ep, h["train_loss"], "o-", ms=3, lw=1.6, color=SERIES[0],
                label="treino")
        ax.plot(ep, h["val_loss"], "o-", ms=3, lw=1.6, color=SERIES[1],
                label="validação interna (10% mais recente)")
        best = int(np.argmin(h["val_loss"])) + 1
        ax.axvline(best, color=TEXT_2, lw=0.8, ls=":")
        ax.annotate(f"melhor época: {best}", (best, ax.get_ylim()[1]),
                    xytext=(4, -12), textcoords="offset points",
                    fontsize=8, color=TEXT_2)
        ax.set(title=title, xlabel="época", ylabel="perda")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def params_dict(text: str) -> dict:
    return json.loads(text)
