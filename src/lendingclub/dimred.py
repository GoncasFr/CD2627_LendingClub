"""Redução de dimensionalidade: PCA (linear) e UMAP (não linear).

O enunciado pede pelo menos um método linear e um não linear. Aqui servem
para responder a duas perguntas, cada uma ligada a uma decisão:

  G1 (PCA)  Quantas dimensões "reais" existem nas colunas numéricas?
            -> informa o kNN da Parte 2 (distâncias com colunas redundantes)
               e confirma as famílias da figura D1.
  G2 (UMAP) A estrutura não linear dos dados organiza-se pela classe, pelo
            prazo ou pelo grau? -> testa, com números, as interpretações do
            relatório intercalar ("filamentos causados pelo prazo").

Para não depender só da leitura visual, cada coloração é acompanhada da
silhueta (silhouette score) dos rótulos no espaço reduzido: perto de 0 =
rótulo misturado; perto de 1 = grupos bem separados.

Dados: amostra estratificada do TREINO da classificação, transformada pelo
pipeline de pré-processamento ajustado nessa mesma amostra (só colunas
numéricas escaladas: sem one-hot nem indicadores 0/1, que distorcem
distâncias euclidianas).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402

from .config import CLASS_NAMES  # noqa: E402
from .eda import (CLASS_COLORS, ORDINAL_7, SERIES, TEXT_2, TRAIN_CLF,  # noqa: E402
                  EDAPlotter, apply_style)
from .preprocessing import NEVER, build_preprocessor  # noqa: E402

NUMERIC_BRANCHES = ("nunca__", "montantes__", "contagens__", "continuas__")


def _opaque_legend(ax, **kwargs):
    """Legenda com amostras de cor opacas (os pontos são transparentes)."""
    leg = ax.legend(markerscale=5, **kwargs)
    handles = getattr(leg, "legend_handles", None) or leg.legendHandles
    for h in handles:
        h.set_alpha(1)
    return leg


@dataclass
class ReducedData:
    """Amostra preparada para a redução de dimensionalidade."""

    X: pd.DataFrame          # colunas numéricas escaladas
    labels: pd.DataFrame     # classe, prazo, grau (para colorir)


class DimensionalityReducer:
    """PCA + UMAP sobre uma amostra estratificada do treino."""

    def __init__(self, sample_size: int = 50_000, random_state: int = 42):
        apply_style()
        self.sample_size = sample_size
        self.random_state = random_state
        self.pca_: Optional[PCA] = None
        self.embedding_: Optional[np.ndarray] = None

    # -- preparação ------------------------------------------------------------
    def prepare(self, train_clf: pd.DataFrame) -> ReducedData:
        sample = EDAPlotter(self.sample_size, self.random_state).sample(
            train_clf, stratify="target_class").reset_index(drop=True)
        X = build_preprocessor("classificacao").fit_transform(sample)
        X = X[[c for c in X.columns if c.startswith(NUMERIC_BRANCHES)]]
        X.columns = [c.split("__", 1)[1] for c in X.columns]
        # nº de eventos "nunca aconteceu" (0 a 6): hipótese para as ilhas
        never = sample[NEVER].isna().sum(axis=1).astype(int)
        labels = pd.DataFrame({
            "classe": sample["target_class"].map(CLASS_NAMES),
            "prazo": sample["term"].astype(int).astype(str) + " meses",
            "grau": sample["grade"].astype(str),
            "historial": never.astype(str) + " de 6 'nunca'",
        })
        return ReducedData(X.reset_index(drop=True), labels)

    # -- silhueta dos rótulos -------------------------------------------------
    def silhouettes(self, Z: np.ndarray, labels: pd.DataFrame,
                    n: int = 5000) -> Dict[str, float]:
        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(len(Z), min(n, len(Z)), replace=False)
        out = {}
        for col in labels.columns:
            lab = labels[col].iloc[idx]
            # a silhueta exige pelo menos 2 grupos distintos
            out[col] = (float(silhouette_score(Z[idx], lab))
                        if lab.nunique() >= 2 else float("nan"))
        return out

    # -- G1: PCA -------------------------------------------------------------
    def fig_g1_pca(self, data: ReducedData, n_top: int = 8):
        """Quantas dimensões reais? O que significam as 2 primeiras?"""
        self.pca_ = PCA(random_state=self.random_state).fit(data.X)
        evr = self.pca_.explained_variance_ratio_
        cum = np.cumsum(evr)
        k80 = int(np.searchsorted(cum, 0.80) + 1)
        k90 = int(np.searchsorted(cum, 0.90) + 1)
        Z = self.pca_.transform(data.X)[:, :2]

        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2),
                                 gridspec_kw={"width_ratios": [1, 1.1, 1.2]})
        ax = axes[0]
        ax.plot(np.arange(1, len(cum) + 1), cum * 100, color=SERIES[0])
        for k, lvl in ((k80, 80), (k90, 90)):
            ax.axhline(lvl, color=TEXT_2, ls="--", lw=1)
            ax.annotate(f"{lvl}%: {k} comp.", (k, lvl), xytext=(6, -12),
                        textcoords="offset points", fontsize=8)
        ax.set_xlabel("nº de componentes")
        ax.set_ylabel("variância explicada acumulada (%)")
        ax.set_title(f"Variância ({data.X.shape[1]} colunas numéricas)")

        load = pd.DataFrame(self.pca_.components_[:2].T, index=data.X.columns,
                            columns=["PC1", "PC2"])
        top = (load.abs().max(axis=1).sort_values(ascending=False)
               .index[:n_top * 2])
        lt = load.loc[top].sort_values("PC1")
        y = np.arange(len(lt))
        axes[1].barh(y - 0.2, lt["PC1"], height=0.38, color=SERIES[0],
                     label=f"PC1 ({evr[0]:.1%})")
        axes[1].barh(y + 0.2, lt["PC2"], height=0.38, color=SERIES[1],
                     label=f"PC2 ({evr[1]:.1%})")
        axes[1].set_yticks(y, lt.index, fontsize=7)
        axes[1].axvline(0, color=TEXT_2, lw=0.8)
        axes[1].legend(fontsize=7.5, loc="lower right")
        axes[1].set_title("Pesos (loadings) mais fortes")
        axes[1].set_xlabel("peso na componente")

        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(len(Z), min(15_000, len(Z)), replace=False)
        for k, name in CLASS_NAMES.items():
            m = (data.labels["classe"].iloc[idx] == name).to_numpy()
            axes[2].scatter(Z[idx][m, 0], Z[idx][m, 1], s=3, alpha=0.35,
                            color=CLASS_COLORS[k], label=name,
                            rasterized=True)
        axes[2].set_xlabel("PC1")
        axes[2].set_ylabel("PC2")
        _opaque_legend(axes[2], fontsize=7.5)
        sil = self.silhouettes(Z, data.labels)
        axes[2].set_title(f"PC1 × PC2 por classe (silhueta "
                          f"{sil['classe']:.3f})")
        fig.suptitle("G1. PCA (método linear)", fontweight="bold")
        fig.tight_layout()
        EDAPlotter.footer(fig, f"{TRAIN_CLF}, amostra estratificada "
                               f"n = {len(data.X):,}")

        table = pd.DataFrame({"componente": np.arange(1, len(evr) + 1),
                              "variancia_pct": evr * 100,
                              "acumulada_pct": cum * 100})
        table.attrs["k80"], table.attrs["k90"] = k80, k90
        self.loadings_ = pd.DataFrame(
            self.pca_.components_[:5].T, index=data.X.columns,
            columns=[f"PC{i}" for i in range(1, 6)])
        self.pca_silhouettes_ = sil
        return fig, table

    # -- G2: UMAP --------------------------------------------------------------
    def fit_umap(self, data: ReducedData, n_components_pca: int = 30,
                 n_neighbors: int = 15, min_dist: float = 0.1) -> np.ndarray:
        """UMAP sobre as primeiras componentes do PCA (reduz ruído e tempo,
        prática habitual). Com random_state fixo o resultado é reprodutível
        (o UMAP fica em modo de um só processo, mais lento)."""
        import umap  # importação local: dependência pesada

        if self.pca_ is None:
            self.pca_ = PCA(random_state=self.random_state).fit(data.X)
        k = min(n_components_pca, data.X.shape[1])
        Zp = self.pca_.transform(data.X)[:, :k]
        t0 = time.perf_counter()
        kwargs = dict(n_neighbors=n_neighbors, min_dist=min_dist,
                      metric="euclidean", random_state=self.random_state,
                      n_jobs=1)  # com semente fixa o UMAP só usa 1 processo
        # Versões recentes do umap-learn vão mudar o algoritmo por defeito;
        # fixamos o atual para o resultado ser reprodutível entre versões.
        import inspect
        if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
            kwargs["compatibility_layout"] = True
        reducer = umap.UMAP(**kwargs)
        self.embedding_ = reducer.fit_transform(Zp)
        self.umap_seconds_ = time.perf_counter() - t0
        return self.embedding_

    def load_embedding(self, emb: pd.DataFrame) -> ReducedData:
        """Recupera o UMAP gravado por scripts/run_dimred.py (evita recalcular
        no notebook). Devolve os rótulos alinhados com as coordenadas."""
        self.embedding_ = emb[["umap_1", "umap_2"]].to_numpy()
        self.umap_seconds_ = float("nan")
        labels = emb.drop(columns=["umap_1", "umap_2"]).reset_index(drop=True)
        return ReducedData(X=pd.DataFrame(), labels=labels)

    def fig_g2_umap(self, data: ReducedData):
        """A estrutura organiza-se pela classe, pelo prazo ou pelo grau?"""
        E = self.embedding_
        sil = self.silhouettes(E, data.labels)
        rng = np.random.default_rng(self.random_state)
        idx = rng.permutation(len(E))[:30_000]
        fig, axes = plt.subplots(2, 2, figsize=(13, 11))
        axes = axes.ravel()

        def scatter(ax, col, palette, order):
            lab = data.labels[col].iloc[idx].to_numpy()
            for name in order:
                m = lab == name
                ax.scatter(E[idx][m, 0], E[idx][m, 1], s=2, alpha=0.4,
                           color=palette[name], label=name, rasterized=True)
            ax.set_title(f"por {col} (silhueta {sil[col]:.3f})")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("UMAP 1 (sem unidades)")
            ax.set_ylabel("UMAP 2 (sem unidades)")
            ax.grid(False)
            _opaque_legend(ax, fontsize=7, loc="best")

        scatter(axes[0], "classe",
                {CLASS_NAMES[k]: CLASS_COLORS[k] for k in CLASS_NAMES},
                [CLASS_NAMES[k] for k in (0, 2, 1)])
        scatter(axes[1], "prazo", {"36 meses": SERIES[0],
                                   "60 meses": SERIES[1]},
                ["36 meses", "60 meses"])
        grades = sorted(data.labels["grau"].unique())
        scatter(axes[2], "grau", dict(zip(grades, ORDINAL_7)), grades)
        hist = sorted(data.labels["historial"].unique())
        scatter(axes[3], "historial", dict(zip(hist, ORDINAL_7)), hist)
        axes[3].set_title(f"por nº de eventos 'nunca aconteceu' (silhueta "
                          f"{sil['historial']:.3f})")
        fig.suptitle("G2. UMAP (método não linear): o mesmo mapa com quatro "
                     "colorações", fontweight="bold")
        fig.tight_layout()
        EDAPlotter.footer(
            fig, f"{TRAIN_CLF}, amostra estratificada n = {len(E):,}; UMAP "
                 "sobre 30 componentes do PCA, n_neighbors = 15, "
                 "min_dist = 0,1"
                 + ("" if np.isnan(self.umap_seconds_)
                    else f" ({self.umap_seconds_:.0f}s)"))
        table = pd.DataFrame({
            "rotulo": list(sil),
            "silhueta_umap": list(sil.values()),
            "silhueta_pca_2d": [getattr(self, "pca_silhouettes_", {}).get(k, np.nan)
                                for k in sil]})
        return fig, table
