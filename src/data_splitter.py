from pathlib import Path
from typing import Tuple
from data_loader import LendingClubDataLoader
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


class TemporalDataSplitter:
  """Responsável pela segmentação cronológica estrita da coorte (Train / Test)

  e pela extração de amostras representativas para a Fase 1 (EDA e Hipóteses).
  """

  def __init__(self, cohort_df: pd.DataFrame):
    self.df = cohort_df.copy()
    if not pd.api.types.is_datetime64_any_dtype(self.df["issue_d"]):
      self.df["issue_d"] = pd.to_datetime(self.df["issue_d"], format="%b-%Y")

  def inspect_temporal_distribution(self) -> pd.DataFrame:
    """Analisa o volume de empréstimos e a distribuição das classes de risco por ano.

    Gera os dados para fundamentar a escolha da data de corte no relatório IEEE.
    """
    df_temp = self.df.copy()
    df_temp["issue_year"] = df_temp["issue_d"].dt.year

    summary = df_temp.groupby("issue_year").agg(
        total_loans=("target_class", "count"),
        good_standing=("target_class", lambda x: (x == 0).sum()),
        at_risk=("target_class", lambda x: (x == 1).sum()),
        default=("target_class", lambda x: (x == 2).sum()),
        mean_int_rate=("int_rate", "mean"),
    )

    summary["pct_of_total"] = (summary["total_loans"] / len(df_temp)) * 100
    summary["default_rate_pct"] = (
        summary["default"] / summary["total_loans"]
    ) * 100

    print("\n" + "=" * 80)
    print("          DISTRIBUIÇÃO CRONOLÓGICA DA COORTE POR ANO DE EMISSÃO")
    print("=" * 80)
    print(
        summary[[
            "total_loans",
            "pct_of_total",
            "default_rate_pct",
            "mean_int_rate",
        ]].to_string()
    )
    print("=" * 80)
    return summary

  def split_by_date(
      self, cutoff_date: str = "2017-01-01"
  ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Divide a coorte num conjunto histórico de Treino (antes do cutoff)

    e num conjunto de Teste Final (a partir do cutoff, inclusive).
    """
    cutoff = pd.to_datetime(cutoff_date)
    train_mask = self.df["issue_d"] < cutoff
    test_mask = self.df["issue_d"] >= cutoff

    train_df = self.df[train_mask].copy()
    test_df = self.df[test_mask].copy()

    print(f"\n-> Corte temporal aplicado na data: {cutoff_date}")
    print(
        f"   Partição de Treino (histórica): {len(train_df):,} empréstimos"
        f" ({len(train_df)/len(self.df)*100:.2f}%)"
    )
    print(
        f"   Partição de Teste Final (held-out): {len(test_df):,} empréstimos"
        f" ({len(test_df)/len(self.df)*100:.2f}%)"
    )

    return train_df, test_df

  def create_stratified_sample(
      self,
      source_df: pd.DataFrame,
      sample_size: int = 100_000,
      random_state: int = 42,
  ) -> pd.DataFrame:
    """Extrai uma amostra estratificada mantendo a proporção exata das 3 classes

    de desfecho, utilizando scikit-learn para garantir compatibilidade com
    Pandas 3.0+.
    """
    if sample_size >= len(source_df):
      return source_df.copy()

    # Estratificação robusta mantendo a proporção de target_class
    sampled_df, _ = train_test_split(
        source_df,
        train_size=sample_size,
        stratify=source_df["target_class"],
        random_state=random_state,
    )

    sampled_df = sampled_df.copy()

    print(
        f"\n-> Amostra de desenvolvimento estratificada extraída:"
        f" {len(sampled_df):,} instâncias"
    )
    dist = sampled_df["target_class"].value_counts(normalize=True).sort_index()
    for k, v in dist.items():
      print(f"   - Proporção Classe {k}: {v*100:.2f}%")

    return sampled_df


if __name__ == "__main__":
  project_root = Path(__file__).resolve().parent.parent
  data_path = project_root / "datasets" / "accepted_2007_to_2018Q4.csv"

  # 1. Carregar coorte elegível
  loader = LendingClubDataLoader(data_path)
  cohort = loader.load_cohort()

  # 2. Inspecionar distribuição temporal
  splitter = TemporalDataSplitter(cohort)
  temporal_summary = splitter.inspect_temporal_distribution()

  # 3. Aplicar corte cronológico: Treino até 31/12/2016; Teste em 2017-2018
  train_df, test_df = splitter.split_by_date(cutoff_date="2017-01-01")

  # 4. Extrair amostra de 100k estritamente do conjunto de treino
  train_sample_100k = splitter.create_stratified_sample(
      train_df, sample_size=100_000
  )

  # 5. Persistir artefactos no disco
  output_dir = project_root / "datasets"
  print(f"\n-> A guardar partições isoladas em: {output_dir}...")

  train_sample_100k.to_csv(output_dir / "train_sample_100k.csv", index=False)
  test_df.to_csv(output_dir / "test_held_out.csv", index=False)

  print("Concluído! Ficheiros guardados com sucesso.")