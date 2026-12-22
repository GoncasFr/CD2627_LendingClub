"""Clustering (Fase 4): segmentos de mutuários e grupos de estados.

Mutuários (BorrowerClustering)
    Pergunta: há perfis de capacidade financeira distintos entre os
    mutuários aceites? Usa uma amostra do treino da regressão e SÓ variáveis
    de capacidade financeira (rendimento, dívida, crédito disponível,
    utilização, antiguidade, procura de crédito). Ficam de fora:
      - o desfecho (default) e o preço (taxa, grau): servem DEPOIS para
        validar os grupos — se os grupos tiverem taxas e defaults diferentes
        sem os terem visto, captaram algo real;
      - as 6 colunas "meses desde o último atraso": a EDA (G2) mostrou que
        criam "ilhas" artificiais (quem nunca teve um atraso vs. quem teve),
        que o algoritmo encontraria em vez de perfis financeiros.
    Algoritmos: K-Means (k = 2..10) e mistura de gaussianas (GMM, covariância
    completa e diagonal). Critérios: silhueta, Calinski-Harabasz,
    Davies-Bouldin; BIC na GMM. Estabilidade: ARI entre a solução de
    referência e soluções treinadas em reamostragens bootstrap.

Estados (StateClustering)
    Pergunta: há grupos de estados com padrões semelhantes de aprovação,
    risco e montantes? Dados 2013–2016 (só treino), estados com pelo menos
    `min_loans` empréstimos (taxas de estados pequenos são ruído).
    Algoritmos: K-Means e hierárquico de Ward (dendrograma); a concordância
    entre os dois (ARI) é um teste de robustez.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .config import RANDOM_STATE
from .eda import DIV_CMAP, SERIES, TEXT_2, apply_style
from .preprocessing import build_preprocessor

# Variáveis de capacidade financeira (nomes à saída do pré-processamento,
# sem o prefixo do ramo). Já vêm em log quando são montantes/contagens,
# cortadas nos quantis extremos e padronizadas.
BORROWER_FEATURES = [
    "annual_inc", "loan_amnt", "revol_bal", "tot_cur_bal",
    "total_rev_hi_lim", "avg_cur_bal", "bc_open_to_buy",
    "dti", "revol_util", "bc_util", "fico_range_low", "emp_length_years",
    "mo_sin_old_rev_tl_op", "loan_to_income",
    "open_acc", "total_acc", "mort_acc", "inq_last_6mths",
    "acc_open_past_24mths",
]

# Variáveis para descrever os grupos em unidades reais (não entram no ajuste)
PROFILE_RAW = ["annual_inc", "loan_amnt", "dti", "revol_util",
               "fico_range_low", "mort_acc", "tot_cur_bal",
               "mo_sin_old_rev_tl_op", "inq_last_6mths"]

STATE_FEATURES = ["taxa_aprovacao_pct", "taxa_default_pct",
                  "montante_medio_aceites", "montante_medio_rejeitados"]


def _silhouette(Z, labels, n: int = 10_000, seed: int = RANDOM_STATE):
    if len(np.unique(labels)) < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z), min(n, len(Z)), replace=False)
    return float(silhouette_score(Z[idx], labels[idx]))


# ---------------------------------------------------------------------------
# Mutuários
# ---------------------------------------------------------------------------

@dataclass
class BorrowerResult:
    sample: pd.DataFrame                 # amostra com colunas originais
    Z: np.ndarray                        # matriz usada no clustering
    selection: pd.DataFrame = field(default_factory=pd.DataFrame)
    labels: Optional[np.ndarray] = None
    k: Optional[int] = None
    stability: Optional[pd.DataFrame] = None


class BorrowerClustering:
    def __init__(self, k_range=range(2, 11), random_state: int = RANDOM_STATE,
                 n_init: int = 10):
        self.k_range = list(k_range)
        self.random_state = random_state
        self.n_init = n_init

    def prepare(self, sample: pd.DataFrame) -> BorrowerResult:
        """Pré-processa a amostra e fica só com as variáveis financeiras."""
        X = build_preprocessor("regressao").fit_transform(sample)
        short = {c: c.split("__", 1)[1] for c in X.columns}
        X = X.rename(columns=short)
        missing = [c for c in BORROWER_FEATURES if c not in X.columns]
        if missing:
            raise KeyError(f"Variáveis em falta no pré-processamento: {missing}")
        Z = X[BORROWER_FEATURES].to_numpy(dtype=np.float64)
        return BorrowerResult(sample.reset_index(drop=True), Z)

    def select_k(self, res: BorrowerResult, gmm: bool = True) -> pd.DataFrame:
        """Critérios para cada k: K-Means e GMM (completa e diagonal).

        gmm=False: só K-Means (as GMM em milhões de linhas são muito lentas).
        """
        rows = []
        for k in self.k_range:
            km = KMeans(k, n_init=self.n_init, random_state=self.random_state)
            lab = km.fit_predict(res.Z)
            rows.append({
                "algoritmo": "kmeans", "k": k, "inercia": km.inertia_,
                "silhueta": _silhouette(res.Z, lab),
                "calinski_harabasz": calinski_harabasz_score(res.Z, lab),
                "davies_bouldin": davies_bouldin_score(res.Z, lab),
                "menor_grupo_pct": 100 * np.bincount(lab).min() / len(lab)})
            for cov in (("full", "diag") if gmm else ()):
                gm = GaussianMixture(k, covariance_type=cov, n_init=2,
                                     random_state=self.random_state)
                gm.fit(res.Z)
                lab = gm.predict(res.Z)
                rows.append({
                    "algoritmo": f"gmm_{cov}", "k": k,
                    "bic": gm.bic(res.Z), "aic": gm.aic(res.Z),
                    "silhueta": _silhouette(res.Z, lab),
                    "menor_grupo_pct": 100 * np.bincount(
                        lab, minlength=k).min() / len(lab)})
        res.selection = pd.DataFrame(rows)
        return res.selection

    def fit(self, res: BorrowerResult, k: int) -> np.ndarray:
        """Solução final K-Means com k grupos (ordenados por tamanho)."""
        km = KMeans(k, n_init=self.n_init, random_state=self.random_state)
        lab = km.fit_predict(res.Z)
        order = np.argsort(-np.bincount(lab))        # grupo 1 = o maior
        remap = np.empty(k, int)
        remap[order] = np.arange(k)
        res.labels, res.k = remap[lab] + 1, k
        self.model_ = km
        return res.labels

    def stability(self, res: BorrowerResult, n_boot: int = 20
                  ) -> pd.DataFrame:
        """ARI entre a solução final e soluções em reamostragens bootstrap.

        ARI = 1: partições idênticas; ≈ 0: concordância de acaso. Valores
        acima de ~0,8 indicam grupos estáveis.
        """
        rng = np.random.default_rng(self.random_state)
        rows = []
        for b in range(n_boot):
            idx = rng.integers(0, len(res.Z), len(res.Z))
            # mesmo nº de inicializações da solução de referência: com menos,
            # o K-Means cai mais vezes num mínimo local e a "instabilidade"
            # passaria a medir o método, não os dados
            km = KMeans(res.k, n_init=self.n_init,
                        random_state=self.random_state + b)
            km.fit(res.Z[idx])
            rows.append({"reamostragem": b + 1, "ari": adjusted_rand_score(
                res.labels, km.predict(res.Z))})
        res.stability = pd.DataFrame(rows)
        return res.stability

    @staticmethod
    def profile(res: BorrowerResult, outcome: Optional[pd.Series] = None
                ) -> pd.DataFrame:
        """Perfil de cada grupo em unidades reais + validação externa.

        outcome: target_class indexado por id (só empréstimos terminados ou
        em atraso da coorte de classificação); dá a taxa de default por
        grupo, uma variável que o clustering NÃO viu.
        """
        s = res.sample.assign(grupo=res.labels)
        g = s.groupby("grupo")
        out = g[PROFILE_RAW].median().add_prefix("mediana_")
        out.insert(0, "n", g.size())
        out.insert(1, "pct", 100 * out["n"] / len(s))
        out["taxa_juro_media"] = g["int_rate"].mean()
        out["pct_60_meses"] = 100 * g["term"].apply(lambda t: (t == 60).mean())
        grade = pd.crosstab(s["grupo"], s["grade"], normalize="index") * 100
        out["pct_graus_A_B"] = grade.reindex(columns=["A", "B"],
                                             fill_value=0).sum(axis=1)
        if outcome is not None:
            y = s["id"].map(outcome)
            known = y.notna()
            out["n_com_desfecho"] = known.groupby(s["grupo"]).sum()
            out["taxa_default_pct"] = 100 * (y[known] == 2).groupby(
                s.loc[known, "grupo"]).mean()
        return out.round(3)

    # -- figuras -------------------------------------------------------------
    @staticmethod
    def fig_selection(selection: pd.DataFrame):
        apply_style()
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
        km = selection[selection["algoritmo"] == "kmeans"]
        ax = axes[0]
        ax.plot(km["k"], km["inercia"] / 1e3, "o-", color=SERIES[0], lw=2,
                ms=5)
        ax.set(title="K-Means: inércia (cotovelo)", xlabel="k",
               ylabel="inércia (milhares)")
        ax = axes[1]
        for algo, color, label in (("kmeans", SERIES[0], "K-Means"),
                                   ("gmm_full", SERIES[1], "GMM completa"),
                                   ("gmm_diag", SERIES[2], "GMM diagonal")):
            d = selection[selection["algoritmo"] == algo]
            ax.plot(d["k"], d["silhueta"], "o-", color=color, lw=2, ms=5,
                    label=label)
        ax.set(title="Silhueta (maior = melhor)", xlabel="k",
               ylabel="silhueta")
        ax.legend(frameon=False)
        ax = axes[2]
        for algo, color, label in (("gmm_full", SERIES[1], "GMM completa"),
                                   ("gmm_diag", SERIES[2], "GMM diagonal")):
            d = selection[selection["algoritmo"] == algo]
            ax.plot(d["k"], d["bic"] / 1e6, "o-", color=color, lw=2, ms=5,
                    label=label)
        ax.set(title="GMM: BIC (menor = melhor)", xlabel="k",
               ylabel="BIC (milhões)")
        ax.legend(frameon=False)
        fig.tight_layout()
        return fig

    @staticmethod
    def fig_profile(res: BorrowerResult):
        """Média padronizada de cada variável por grupo (mapa de calor)."""
        apply_style()
        Z = pd.DataFrame(res.Z, columns=BORROWER_FEATURES)
        means = Z.groupby(res.labels).mean()
        fig, ax = plt.subplots(figsize=(10, 0.55 * res.k + 1.6))
        lim = float(np.nanmax(np.abs(means.to_numpy()))) or 1.0
        im = ax.imshow(means.to_numpy(), cmap=DIV_CMAP, vmin=-lim, vmax=lim,
                       aspect="auto")
        ax.set_yticks(range(res.k))
        sizes = np.bincount(res.labels)[1:]
        ax.set_yticklabels([f"Grupo {g} ({100 * n / len(res.labels):.0f}%)"
                            for g, n in zip(means.index, sizes)])
        ax.set_xticks(range(len(BORROWER_FEATURES)))
        ax.set_xticklabels(BORROWER_FEATURES, rotation=55, ha="right")
        for i in range(means.shape[0]):
            for j in range(means.shape[1]):
                v = means.iat[i, j]
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center",
                        fontsize=7, color="white" if abs(v) > lim * 0.55
                        else "#222222")
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        cb.set_label("média padronizada (desvios-padrão)")
        ax.set_title("Perfil dos grupos de mutuários "
                     "(0 = média da amostra)")
        ax.grid(False)
        fig.tight_layout()
        return fig


# ---------------------------------------------------------------------------
# Estados
# ---------------------------------------------------------------------------

@dataclass
class StateResult:
    data: pd.DataFrame               # estados usados, variáveis originais
    excluded: pd.DataFrame           # estados com poucos empréstimos
    Z: np.ndarray
    selection: pd.DataFrame = field(default_factory=pd.DataFrame)
    linkage_: Optional[np.ndarray] = None
    labels: Optional[pd.DataFrame] = None


class StateClustering:
    def __init__(self, min_loans: int = 1000, k_range=range(2, 7),
                 random_state: int = RANDOM_STATE):
        self.min_loans = min_loans
        self.k_range = list(k_range)
        self.random_state = random_state

    def prepare(self, states: pd.DataFrame) -> StateResult:
        keep = states["n_aceites"] >= self.min_loans
        data = states.loc[keep, ["n_aceites"] + STATE_FEATURES].dropna()
        Z = StandardScaler().fit_transform(data[STATE_FEATURES])
        return StateResult(data, states.loc[~keep, ["n_aceites"]], Z)

    def select_k(self, res: StateResult) -> pd.DataFrame:
        res.linkage_ = linkage(res.Z, method="ward")
        rows = []
        for k in self.k_range:
            km = KMeans(k, n_init=50, random_state=self.random_state)
            lab_km = km.fit_predict(res.Z)
            lab_w = fcluster(res.linkage_, k, criterion="maxclust")
            rows.append({"k": k,
                         "silhueta_kmeans": silhouette_score(res.Z, lab_km),
                         "silhueta_ward": silhouette_score(res.Z, lab_w),
                         "ari_kmeans_vs_ward": adjusted_rand_score(lab_km,
                                                                   lab_w)})
        res.selection = pd.DataFrame(rows)
        return res.selection

    def fit(self, res: StateResult, k: int) -> pd.DataFrame:
        km = KMeans(k, n_init=50, random_state=self.random_state)
        lab = km.fit_predict(res.Z)
        # numeração pela taxa de default média (1 = menor risco)
        order = pd.Series(res.data["taxa_default_pct"].to_numpy()).groupby(
            lab).mean().sort_values().index
        remap = {old: new + 1 for new, old in enumerate(order)}
        out = res.data.copy()
        out["grupo_kmeans"] = [remap[v] for v in lab]
        out["grupo_ward"] = fcluster(res.linkage_, k, criterion="maxclust")
        res.labels = out
        return out

    @staticmethod
    def summary(res: StateResult) -> pd.DataFrame:
        g = res.labels.groupby("grupo_kmeans")
        out = g[STATE_FEATURES].mean().round(2)
        out.insert(0, "n_estados", g.size())
        out["estados"] = g.apply(lambda d: ", ".join(sorted(d.index)))
        return out

    @staticmethod
    def fig_dendrogram(res: StateResult):
        apply_style()
        fig, ax = plt.subplots(figsize=(11, 3.6))
        dendrogram(res.linkage_, labels=res.data.index.tolist(), ax=ax,
                   leaf_font_size=7, color_threshold=None,
                   above_threshold_color=TEXT_2)
        ax.set(title="Estados: agrupamento hierárquico (Ward)",
               ylabel="distância de fusão")
        ax.grid(False)
        fig.tight_layout()
        return fig

    @staticmethod
    def fig_map(res: StateResult):
        """Aprovação vs. default, cada estado colorido pelo seu grupo."""
        apply_style()
        d = res.labels
        fig, ax = plt.subplots(figsize=(7.5, 5))
        texts = []
        for g in sorted(d["grupo_kmeans"].unique()):
            s = d[d["grupo_kmeans"] == g]
            ax.scatter(s["taxa_aprovacao_pct"], s["taxa_default_pct"],
                       s=18 + 40 * np.sqrt(s["n_aceites"] / d["n_aceites"].max()),
                       color=SERIES[(g - 1) % len(SERIES)], label=f"Grupo {g}",
                       edgecolor="white", linewidth=0.8, zorder=3)
            for st, row in s.iterrows():
                texts.append(ax.annotate(
                    st, (row["taxa_aprovacao_pct"], row["taxa_default_pct"]),
                    xytext=(4, 3), textcoords="offset points", fontsize=6.5,
                    color=TEXT_2, arrowprops=dict(arrowstyle="-", lw=0.4,
                                                  color="#b0b0b0",
                                                  shrinkA=0, shrinkB=2)))
        ax.set(xlabel="taxa de aprovação estimada (%)",
               ylabel="taxa de default (%)",
               title="Grupos de estados (2013–2016; tamanho = nº de aceites)")
        ax.legend(frameon=False)
        fig.tight_layout()
        _repel_labels(fig, texts)
        return fig


def _repel_labels(fig, texts, radii=(4, 8, 12, 17, 23, 30)):
    """Coloca cada rótulo na primeira posição livre à volta do seu ponto.

    Experimenta 8 direções a distâncias crescentes (em pontos tipográficos)
    e escolhe a primeira que não se sobrepõe a rótulos já colocados nem sai
    dos eixos. Os rótulos em zonas mais densas são colocados primeiro.
    Número de tentativas limitado: nunca "foge" para fora da figura.
    """
    if not texts:
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax = texts[0].axes
    frame = ax.get_window_extent(renderer)
    dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1),
            (0, -1)]
    pts = np.array([ax.transData.transform(t.xy) for t in texts])
    dens = [(np.hypot(*(pts - p).T) < 25).sum() for p in pts]
    placed = []

    def box(t):
        return t.get_window_extent(renderer).expanded(1.08, 1.2)

    for i in np.argsort(dens)[::-1]:
        t = texts[i]
        best = None
        for r in radii:
            for dx, dy in dirs:
                t.xyann = (dx * r, dy * r)
                t.set_ha("left" if dx > 0 else "right" if dx < 0
                         else "center")
                t.set_va("bottom" if dy > 0 else "top" if dy < 0
                         else "center")
                b = box(t)
                inside = (b.x0 >= frame.x0 and b.x1 <= frame.x1
                          and b.y0 >= frame.y0 and b.y1 <= frame.y1)
                if inside and not any(b.overlaps(o) for o in placed):
                    best = (dx, dy, r)
                    break
            if best:
                break
        if best is None:                       # sem lugar livre: o mais perto
            dx, dy, r = 1, 1, radii[0]
            t.xyann = (dx * r, dy * r)
            t.set_ha("left")
            t.set_va("bottom")
        elif best[2] <= radii[0]:               # perto: sem linha-guia
            t.arrow_patch.set_visible(False)
        placed.append(box(t))
