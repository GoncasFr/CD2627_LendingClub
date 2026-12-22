"""Etapa 3 (parte 2): redução de dimensionalidade (PCA e UMAP).

Pré-requisito: scripts/build_datasets.py (parquet do treino da classificação).

Como correr:
    python scripts/run_dimred.py

Demora alguns minutos: o UMAP com semente fixa corre num só processo.

Saídas:
    outputs/figures/eda/G1_pca.(png|pdf), G2_umap.(png|pdf)
    outputs/tables/eda/G1_pca_variancia.csv, G1_pca_loadings.csv,
                       G2_silhuetas.csv
    datasets/processed/umap_embedding.parquet  (coordenadas + rótulos, para
                                                o notebook não recalcular)
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")  # gera ficheiros sem abrir janelas

import pandas as pd  # noqa: E402

from lendingclub.config import ProjectConfig  # noqa: E402
from lendingclub.dimred import DimensionalityReducer  # noqa: E402
from lendingclub.eda import FigureSaver  # noqa: E402


def main() -> None:
    cfg = ProjectConfig()
    paths = cfg.paths
    saver = FigureSaver(paths.figures_dir / "eda")
    tab_dir = paths.tables_dir / "eda"
    tab_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("-> A carregar o treino da classificação...")
    train = pd.read_parquet(paths.processed_dir / "classificacao_treino.parquet")
    dr = DimensionalityReducer(sample_size=50_000,
                               random_state=cfg.random_state)
    data = dr.prepare(train)
    del train
    print(f"   amostra {len(data.X):,} x {data.X.shape[1]} colunas numéricas")

    print("-> G1. PCA...")
    fig, table = dr.fig_g1_pca(data)
    saver.save(fig, "G1_pca")
    table.to_csv(tab_dir / "G1_pca_variancia.csv", index=False)
    dr.loadings_.to_csv(tab_dir / "G1_pca_loadings.csv")
    print(f"   80% da variância com {table.attrs['k80']} componentes; "
          f"90% com {table.attrs['k90']}")

    print("-> G2. UMAP (pode demorar alguns minutos)...")
    dr.fit_umap(data)
    fig, sil = dr.fig_g2_umap(data)
    saver.save(fig, "G2_umap")
    sil.to_csv(tab_dir / "G2_silhuetas.csv", index=False)
    emb = data.labels.assign(umap_1=dr.embedding_[:, 0],
                             umap_2=dr.embedding_[:, 1])
    emb.to_parquet(paths.processed_dir / "umap_embedding.parquet", index=False)
    print(f"   UMAP em {dr.umap_seconds_:.0f}s")
    print("\nSilhueta dos rótulos (perto de 0 = misturado, perto de 1 = "
          "separado):")
    print(sil.round(3).to_string(index=False))
    print(f"\nConcluído em {time.perf_counter() - t0:.0f}s.")


if __name__ == "__main__":
    main()
