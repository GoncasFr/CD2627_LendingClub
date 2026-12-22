"""Análises complementares da Fase 4 (respondem às limitações do desenho).

1. Coorte madura (seguimento completo)
   O teste principal da classificação (2017–2018) só tem empréstimos já
   resolvidos em março de 2019 → seguimento curto. Aqui usa-se a coorte
   de empréstimos com o prazo terminado (treino 2013–2014, teste 2015),
   SÓ de 36 meses: os de 60 meses emitidos em 2015 só acabam em 2020, por
   isso o teste maduro só tem 36 meses e o treino tem de ser igual.
   Os modelos principais NÃO podem ser avaliados aqui (2015 faz parte do
   seu treino): treinam-se modelos novos com as MESMAS especificações (as
   melhores configurações da pesquisa principal) e comparam-se os
   RESULTADOS. Sem nova afinação: é uma verificação de robustez.

2. Mudança de proporções (label shift)
   Treino: Good 79,1% / At risk 1,0% / Default 19,9%; teste: 71,1 / 9,7
   / 19,2. Passos para cada modelo:
     a) pôr as probabilidades na escala do treino: com class_weight
        "balanced" o modelo aprendeu como se as classes fossem iguais
        (1/3 cada), por isso p ∝ p_modelo × π_treino / (1/3);
     b) estimar as proporções do teste SEM RÓTULOS, pelo algoritmo EM de
        Saerens, Latinne & Decaestecker (2002);
     c) reajustar: p_novo ∝ p_treino × π_estimado / π_treino.
   As proporções reais do teste só entram como "oráculo" (limite
   superior, assinalado) e para verificar a estimativa do EM.
   Pressuposto: só mudam as proporções, não o perfil de cada classe. É
   discutível aqui (At risk de 2017–2018 = empréstimos recentes).

3. Equidade
   Não há atributos protegidos nos dados (etnia, sexo, ...): a região
   (Census) e o tipo de habitação são aproximações. Decisão = a do
   próprio modelo (previsto ≠ Good standing), para não escolher limiares
   no teste. Com taxas de maus diferentes entre grupos, não é possível
   igualar ao mesmo tempo a calibração e as taxas de erro → as diferenças
   leem-se à luz disso. Na regressão: viés médio da taxa por grupo.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from .config import CLASS_NAMES, RANDOM_STATE
from .eda import SERIES, TEXT_2, apply_style, wilson_ci
from .results import MODEL_COLOR, MODEL_LABEL, bad_score

LABELS = [0, 1, 2]

# Regiões do Census Bureau dos EUA
REGIONS = {
    "Nordeste": ["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"],
    "Centro-Oeste": ["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO",
                     "NE", "ND", "SD"],
    "Sul": ["DE", "FL", "GA", "MD", "NC", "SC", "VA", "DC", "WV", "AL",
            "KY", "MS", "TN", "AR", "LA", "OK", "TX"],
    "Oeste": ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "AK", "CA",
              "HI", "OR", "WA"],
}
STATE_REGION = {s: r for r, states in REGIONS.items() for s in states}


def region_of(states: pd.Series) -> pd.Series:
    return states.map(STATE_REGION).fillna("Outro")


# ---------------------------------------------------------------------------
# Métricas binárias
# ---------------------------------------------------------------------------

def ks_stat(y, score) -> float:
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.max(tpr - fpr))


def binary_eval(y, score, n_boot: int = 200,
                random_state: int = RANDOM_STATE) -> Dict[str, float]:
    """AUC (com IC bootstrap), precisão média e KS de um score de 'mau'."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, float)
    rng = np.random.default_rng(random_state)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(idx):
            aucs.append(roc_auc_score(y[idx], score[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return {"auc": roc_auc_score(y, score), "auc_ic_inf": lo,
            "auc_ic_sup": hi, "precisao_media": average_precision_score(
                y, score), "ks": ks_stat(y, score), "taxa_mau": y.mean(),
            "n": len(y)}


# ---------------------------------------------------------------------------
# 1. Coorte madura
# ---------------------------------------------------------------------------

def mature_36m(train: pd.DataFrame, test: pd.DataFrame):
    """Só empréstimos de 36 meses; devolve os dados e um resumo."""
    info = []
    for name, df in (("treino", train), ("teste", test)):
        info.append({"parte": name, "n_total": len(df),
                     "pct_36_meses": 100 * (df["term"] == 36).mean(),
                     "taxa_default_pct_total":
                         100 * df["target_default"].mean()})
    tr, te = train[train["term"] == 36], test[test["term"] == 36]
    for row, df in zip(info, (tr, te)):
        row.update({"n_36_meses": len(df),
                    "taxa_default_pct_36m": 100 * df["target_default"].mean(),
                    "inicio": f"{df['issue_d'].min():%Y-%m}",
                    "fim": f"{df['issue_d'].max():%Y-%m}"})
    return tr, te, pd.DataFrame(info)


# ---------------------------------------------------------------------------
# 2. Mudança de proporções
# ---------------------------------------------------------------------------

def class_prior(y, labels: Sequence[int] = LABELS) -> np.ndarray:
    y = np.asarray(y).astype(int)
    return np.bincount(y, minlength=len(labels))[list(labels)] / len(y)


def effective_prior(params: dict, train_prior: np.ndarray) -> np.ndarray:
    """Proporções 'vistas' pelo modelo: uniformes se usou class_weight."""
    if params.get("class_weight") in ("balanced", "balanced_subsample"):
        return np.full(len(train_prior), 1 / len(train_prior))
    return train_prior


def reweight(P: np.ndarray, prior_from: np.ndarray,
             prior_to: np.ndarray) -> np.ndarray:
    """p_novo ∝ p × prior_to / prior_from (regra de Bayes)."""
    Q = P * (prior_to / prior_from)[None, :]
    return Q / Q.sum(axis=1, keepdims=True)


def em_priors(P_train: np.ndarray, train_prior: np.ndarray,
              tol: float = 1e-7, max_iter: int = 1000,
              floor: float = 1e-3):
    """Estima as proporções do teste sem rótulos (Saerens et al., 2002).

    P_train: probabilidades na escala do treino. Repete: ajusta as
    probabilidades às proporções atuais → as novas proporções são a média
    das probabilidades ajustadas, até estabilizar.
    floor: proporção mínima de cada classe (0,1%). Com probabilidades mal
    calibradas, o EM pode convergir para uma fronteira e "eliminar" uma
    classe (proporção 0), o que é absurdo; o mínimo evita-o. Comparar as
    proporções estimadas com as reais mostra se o EM foi fiável.
    """
    prior = train_prior.copy()
    for it in range(1, max_iter + 1):
        Q = reweight(P_train, train_prior, prior)
        new = np.maximum(Q.mean(axis=0), floor)
        new = new / new.sum()
        if np.max(np.abs(new - prior)) < tol:
            return new, Q, it
        prior = new
    return prior, Q, max_iter


def multiclass_brier(y, P) -> float:
    y = np.asarray(y).astype(int)
    onehot = np.eye(P.shape[1])[y]
    return float(np.mean(np.sum((P - onehot) ** 2, axis=1)))


def log_loss_mc(y, P, eps: float = 1e-12) -> float:
    y = np.asarray(y).astype(int)
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], eps, 1))))


def _decision_metrics(y, P) -> Dict[str, float]:
    from sklearn.metrics import f1_score, recall_score
    pred = np.asarray(LABELS)[P.argmax(axis=1)]
    rec = recall_score(y, pred, labels=LABELS, average=None, zero_division=0)
    return {"f1_macro": f1_score(y, pred, labels=LABELS, average="macro",
                                 zero_division=0),
            "exatidao": float((pred == y).mean()),
            "sens_good": rec[0], "sens_at_risk": rec[1],
            "sens_default": rec[2],
            "pct_previsto_at_risk": 100 * (pred == 1).mean(),
            "brier": multiclass_brier(y, P), "log_loss": log_loss_mc(y, P)}


def prior_shift_table(preds: Dict[str, pd.DataFrame],
                      params: Dict[str, dict],
                      train_prior: np.ndarray) -> pd.DataFrame:
    """Original vs. escala do treino vs. EM vs. oráculo, para cada modelo."""
    rows = []
    for m, p in preds.items():
        y = p["real"].to_numpy().astype(int)
        P = p[[f"p_{c}" for c in LABELS]].to_numpy()
        eff = effective_prior(params.get(m, {}), train_prior)
        P_tr = reweight(P, eff, train_prior)
        est, P_em, n_it = em_priors(P_tr, train_prior)
        true_prior = class_prior(y)
        P_or = reweight(P_tr, train_prior, true_prior)
        for variant, Q, prior in (
                ("original", P, eff),
                ("escala do treino", P_tr, train_prior),
                ("EM (sem rótulos)", P_em, est),
                ("oráculo (usa rótulos)", P_or, true_prior)):
            row = {"modelo": m, "variante": variant,
                   **{f"prop_{CLASS_NAMES[c]}": prior[i]
                      for i, c in enumerate(LABELS)},
                   **_decision_metrics(y, Q)}
            if variant.startswith("EM"):
                row["iteracoes_em"] = n_it
            rows.append(row)
    return pd.DataFrame(rows)


def adjusted_probabilities(pred: pd.DataFrame, params: dict,
                           train_prior: np.ndarray) -> Dict[str, np.ndarray]:
    P = pred[[f"p_{c}" for c in LABELS]].to_numpy()
    eff = effective_prior(params, train_prior)
    P_tr = reweight(P, eff, train_prior)
    _, P_em, _ = em_priors(P_tr, train_prior)
    return {"original": P, "escala do treino": P_tr, "EM (sem rótulos)": P_em}


# ---------------------------------------------------------------------------
# 3. Equidade
# ---------------------------------------------------------------------------

def add_groups(pred: pd.DataFrame, meta: pd.DataFrame,
               min_n: int = 1000) -> pd.DataFrame:
    """Junta região e tipo de habitação; categorias pequenas → 'Outro'."""
    m = meta.set_index("id")
    out = pred.copy()
    out["regiao"] = region_of(out["id"].map(m["addr_state"]))
    home = out["id"].map(m["home_ownership"]).astype(str)
    counts = home.value_counts()
    out["habitacao"] = home.where(home.map(counts) >= min_n, "Outro")
    return out


def fairness_classification(preds: Dict[str, pd.DataFrame],
                            meta: pd.DataFrame, group: str) -> pd.DataFrame:
    """Por grupo: taxa de maus, % marcados, sensibilidade e falsos alarmes.

    Decisão = a do modelo (previsto ≠ Good standing). IC de Wilson.
    sensibilidade = maus marcados / maus; falsos_alarmes = bons marcados /
    bons (as duas taxas da "igualdade de oportunidades" e das "odds iguais").
    """
    rows = []
    for m, p in preds.items():
        d = add_groups(p, meta)
        bad = d["real"].to_numpy() != 0
        flag = d["previsto"].to_numpy() != 0
        for g, idx in d.groupby(group).indices.items():
            b, f = bad[idx], flag[idx]
            tp, nb = int((b & f).sum()), int(b.sum())
            fp, ng = int((~b & f).sum()), int((~b).sum())
            tl, th = wilson_ci(tp, nb)
            fl, fh = wilson_ci(fp, ng)
            score = bad_score(d.iloc[idx])
            rows.append({
                "modelo": m, group: g, "n": len(idx),
                "taxa_maus_pct": 100 * b.mean(),
                "pct_marcados": 100 * f.mean(),
                "sensibilidade": tp / nb if nb else np.nan,
                "sens_ic_inf": float(tl), "sens_ic_sup": float(th),
                "falsos_alarmes": fp / ng if ng else np.nan,
                "fa_ic_inf": float(fl), "fa_ic_sup": float(fh),
                "auc_mau": (roc_auc_score(b, score)
                            if 0 < nb < len(idx) else np.nan)})
    return pd.DataFrame(rows)


def fairness_regression(preds: Dict[str, pd.DataFrame], meta: pd.DataFrame,
                        group: str) -> pd.DataFrame:
    """Por grupo: viés médio (previsto − real) com IC 95% e MAE."""
    rows = []
    for m, p in preds.items():
        d = add_groups(p, meta)
        res = d["previsto"] - d["real"]
        for g, r in res.groupby(d[group]):
            se = r.std(ddof=1) / np.sqrt(len(r))
            rows.append({"modelo": m, group: g, "n": len(r),
                         "taxa_real_media": d.loc[r.index, "real"].mean(),
                         "vies": r.mean(), "vies_ic_inf": r.mean() - 1.96 * se,
                         "vies_ic_sup": r.mean() + 1.96 * se,
                         "mae": r.abs().mean()})
    return pd.DataFrame(rows)


def fairness_gaps(table: pd.DataFrame, group: str,
                  cols: Sequence[str]) -> pd.DataFrame:
    """Maior diferença entre grupos (máximo − mínimo) de cada métrica."""
    out = table.groupby("modelo")[list(cols)].agg(lambda s: s.max() - s.min())
    return out.add_prefix("dif_max_").reset_index().assign(grupo=group)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def fig_mature(curves: Dict[str, tuple], table: pd.DataFrame,
               main_auc: Optional[pd.Series] = None):
    """C1: ROC na coorte madura + AUC madura vs. teste principal."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for m, (fpr, tpr) in curves.items():
        auc = table.set_index("modelo").loc[m, "auc"]
        ax.plot(fpr, tpr, lw=1.8, color=MODEL_COLOR.get(m, TEXT_2),
                ls="--" if m == "dummy" else "-",
                label=f"{MODEL_LABEL.get(m, m)} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=TEXT_2, lw=0.8, ls=":")
    ax.set(xlabel="falsos alarmes", ylabel="defaults detetados",
           title="Coorte madura, 36 meses (teste 2015)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax = axes[1]
    t = table[table["modelo"] != "dummy"].reset_index(drop=True)
    x = np.arange(len(t))
    w = 0.38
    ax.bar(x - w / 2, t["auc"], w, color=SERIES[0],
           yerr=[t["auc"] - t["auc_ic_inf"], t["auc_ic_sup"] - t["auc"]],
           error_kw={"lw": 0.8}, label="madura (seguimento completo)")
    if main_auc is not None:
        ax.bar(x + w / 2, main_auc.reindex(t["modelo"]).to_numpy(), w,
               color=SERIES[1], label="teste principal (bom vs. mau)")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABEL.get(m, m) for m in t["modelo"]])
    ax.set_ylim(0.5, max(0.75, float(t["auc_ic_sup"].max()) + 0.02))
    ax.set(ylabel="AUC", title="Mesma especificação, dois desenhos")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def fig_calibration(y_bad, variants: Dict[str, np.ndarray], title: str,
                    n_bins: int = 10):
    """C2: diagrama de fiabilidade de P(mau) para cada variante."""
    apply_style()
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    colors = [SERIES[0], SERIES[3], SERIES[2], SERIES[6]]
    for (name, P), c in zip(variants.items(), colors):
        s = P[:, 1] + P[:, 2]
        bins = pd.qcut(s, n_bins, duplicates="drop")
        g = pd.DataFrame({"s": s, "y": y_bad}).groupby(bins, observed=True)
        ax.plot(g["s"].mean(), g["y"].mean(), "o-", lw=1.6, ms=4, color=c,
                label=name)
    ax.plot([0, 1], [0, 1], color=TEXT_2, lw=0.8, ls=":")
    ax.set(xlabel="P(mau) prevista (média do decil)",
           ylabel="proporção real de maus", title=title,
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def fig_fairness(tables: Dict[str, pd.DataFrame], models: Sequence[str]):
    """C3: sensibilidade e falsos alarmes por grupo (IC de Wilson)."""
    apply_style()
    fig, axes = plt.subplots(len(tables), 2,
                             figsize=(11, 3.3 * len(tables)), squeeze=False)
    for row, (group, t) in zip(axes, tables.items()):
        cats = sorted(t[group].unique())
        y = np.arange(len(cats))
        for col, (metric, lo, hi, label) in zip(row, (
                ("sensibilidade", "sens_ic_inf", "sens_ic_sup",
                 "maus detetados (sensibilidade)"),
                ("falsos_alarmes", "fa_ic_inf", "fa_ic_sup",
                 "bons marcados como maus"))):
            for k, m in enumerate(models):
                d = t[t["modelo"] == m].set_index(group).reindex(cats)
                off = (k - (len(models) - 1) / 2) * 0.18
                col.errorbar(d[metric], y + off,
                             xerr=[d[metric] - d[lo], d[hi] - d[metric]],
                             fmt="o", ms=4, capsize=2, lw=1.2,
                             color=MODEL_COLOR.get(m, TEXT_2),
                             label=MODEL_LABEL.get(m, m))
            col.set_yticks(y)
            col.set_yticklabels(cats)
            col.set_xlabel(label)
            col.grid(axis="y", visible=False)
        row[0].set_title(f"Por {group.replace('regiao', 'região').replace('habitacao', 'habitação')}",
                         loc="left")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=len(models),
               frameon=False, fontsize=9)
    return fig


def fig_regression_fairness(tables: Dict[str, pd.DataFrame], model: str):
    """C4: viés da taxa prevista por grupo (modelo escolhido)."""
    apply_style()
    fig, axes = plt.subplots(1, len(tables), figsize=(11, 3.2),
                             squeeze=False)
    for ax, (group, t) in zip(axes[0], tables.items()):
        d = t[t["modelo"] == model].sort_values(group)
        y = np.arange(len(d))
        ax.errorbar(d["vies"], y, xerr=[d["vies"] - d["vies_ic_inf"],
                                        d["vies_ic_sup"] - d["vies"]],
                    fmt="o", ms=5, capsize=3, color=MODEL_COLOR.get(
                        model, SERIES[0]))
        ax.axvline(0, color=TEXT_2, lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(d[group])
        ax.set(xlabel="viés médio (previsto − real, p.p.)",
               title=f"{MODEL_LABEL.get(model, model)}: por "
                     f"{group.replace('regiao', 'região').replace('habitacao', 'habitação')}")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig
