"""Etapa 2: verifica as features e o pipeline sobre os dados reais.

Pré-requisito: ter corrido scripts/build_datasets.py (gera os parquet).

Para cada tarefa (regressão e classificação):
  1. calcula as features novas no TREINO e grava as estatísticas descritivas
     (substitui a Tabela VII do relatório intercalar);
  2. ajusta o pipeline completo SÓ no treino e aplica-o ao teste,
     confirmando que não sobram omissos e que o número de colunas coincide;
  3. exporta o catálogo de features e o plano de colunas para o relatório.

Como correr:
    python scripts/build_features_report.py

Saídas (outputs/tables/):
    feature_catalog.csv                 origem, fórmula, razão, omissos e
                                        elegibilidade de cada feature
    engineered_features_stats_<tarefa>.csv
    preprocessing_plan_<tarefa>.csv     destino de cada coluna no pipeline
    model_columns_<tarefa>.csv          colunas finais que entram nos modelos
"""

from __future__ import annotations

import time

import pandas as pd

from lendingclub.config import Paths
from lendingclub.features import FeatureEngineer, catalog_frame, feature_names
from lendingclub.preprocessing import build_preprocessor, plan_table

TASKS = {"regressao": "regressao", "classificacao": "classificacao"}


def main() -> None:
    paths = Paths()
    paths.ensure()
    t0 = time.perf_counter()

    catalog_frame().to_csv(paths.tables_dir / "feature_catalog.csv",
                           index=False)
    print(f"-> Catálogo: {len(catalog_frame())} features gravadas")

    for task, cohort in TASKS.items():
        print(f"\n=== {task.upper()} ===")
        train = pd.read_parquet(paths.processed_dir / f"{cohort}_treino.parquet")
        test = pd.read_parquet(paths.processed_dir / f"{cohort}_teste.parquet")
        print(f"   treino {len(train):,} | teste {len(test):,}")

        # 1. Estatísticas das features novas (só treino)
        feats = FeatureEngineer(task).fit_transform(train)[feature_names(task)]
        stats = feats.describe(percentiles=[0.01, 0.5, 0.99]).T
        stats["pct_omissos"] = feats.isna().mean() * 100
        stats.round(4).to_csv(
            paths.tables_dir / f"engineered_features_stats_{task}.csv")
        print(f"   {len(feature_names(task))} features novas calculadas")

        # 2. Pipeline: fit no treino, transform no teste
        t1 = time.perf_counter()
        pipe = build_preprocessor(task)
        X_train = pipe.fit_transform(train)
        X_test = pipe.transform(test)
        print(f"   pipeline ajustado em {time.perf_counter() - t1:.0f}s")
        print(f"   colunas finais: treino {X_train.shape[1]} | "
              f"teste {X_test.shape[1]}")
        n_nan = int(X_train.isna().sum().sum() + X_test.isna().sum().sum())
        print(f"   omissos após o pipeline: {n_nan}")
        assert X_train.shape[1] == X_test.shape[1], "Colunas diferentes!"
        assert n_nan == 0, "Ficaram omissos depois do pipeline!"

        # 3. Tabelas para o relatório
        plan_table(task).to_csv(
            paths.tables_dir / f"preprocessing_plan_{task}.csv", index=False)
        pd.DataFrame({"coluna": X_train.columns}).to_csv(
            paths.tables_dir / f"model_columns_{task}.csv", index=False)
        del train, test, feats, X_train, X_test

    print(f"\nConcluído em {time.perf_counter() - t0:.0f}s. "
          f"Tabelas em: {paths.tables_dir}")


if __name__ == "__main__":
    main()
