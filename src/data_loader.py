from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd


class LendingClubDataLoader:
    """Carregador e pré-processador da coorte de empréstimos da LendingClub.

    Implementa a ingestão seletiva, isolamento contra data leakage,
    filtragem de empréstimos ativos (Current) e mapeamento dos alvos
    preditivos conforme a especificação do projeto.
    """

    # Atributos elegíveis conhecidos à data da candidatura / originação
    ELIGIBLE_FEATURES: List[str] = [
        # Identificadores e datas de controlo temporal
        "issue_d",
        "earliest_cr_line",
        # Variáveis contratuais base
        "loan_amnt",
        "term",
        "purpose",
        "int_rate",
        "installment",
        "grade",
        "sub_grade",
        # Perfil económico e de solvabilidade
        "emp_length",
        "home_ownership",
        "annual_inc",
        "verification_status",
        "addr_state",
        "dti",
        # Métricas de agências de crédito (Credit Bureau)
        "fico_range_low",
        "fico_range_high",
        "open_acc",
        "total_acc",
        "revol_bal",
        "revol_util",
        "delinq_2yrs",
        "inq_last_6mths",
        "pub_rec",
        "pub_rec_bankruptcies",
        "tax_liens",
        "mort_acc",
        "tot_cur_bal",
        "tot_hi_cred_lim",
        # Variável original de desfecho
        "loan_status",
    ]

    # Mapeamento do alvo categórico em 3 classes (especificação da cadeira)
    TARGET_MAPPING = {
        "Fully Paid": 0,
        "In Grace Period": 1,
        "Late (16-30 days)": 1,
        "Late (31-120 days)": 1,
        "Charged Off": 2,
        "Default": 2,
    }

    def __init__(self, filepath: str | Path):
        self.filepath = Path(filepath)
        if not self.filepath.exists():
            raise FileNotFoundError(
                f"Ficheiro de dados não encontrado: {self.filepath}"
            )
        self.raw_df: Optional[pd.DataFrame] = None
        self.cohort_df: Optional[pd.DataFrame] = None

    def load_cohort(
        self, nrows: Optional[int] = None, random_state: int = 42
    ) -> pd.DataFrame:
        """Carrega e filtra a coorte elegível diretamente do ficheiro CSV.

        Parâmetros:
            nrows: Número opcional de linhas para leitura rápida (prototipagem).
            random_state: Semente para reprodutibilidade.
        """
        print(f"-> A carregar colunas elegíveis de: {self.filepath.name}...")

        # Leitura seletiva de colunas para poupança massiva de RAM
        df = pd.read_csv(
            self.filepath,
            usecols=self.ELIGIBLE_FEATURES,
            nrows=nrows,
            low_memory=False,
        )

        initial_rows = len(df)
        print(f"   Registos lidos da fonte: {initial_rows:,}")

        # 1. Excluir registos sem loan_status definido ou espúrios
        df = df.dropna(subset=["loan_status", "issue_d"]).copy()

        # 2. Exclusão estrita de 'Current' sem atraso (mitigação de censoring bias)
        # Manter apenas estados contemplados no mapeamento do enunciado
        eligible_mask = df["loan_status"].isin(self.TARGET_MAPPING.keys())
        df = df[eligible_mask].copy()

        excluded_current = initial_rows - len(df)
        print(
            f"   Registos 'Current' ou indeterminados excluídos: {excluded_current:,}"
        )
        print(f"   Dimensão da coorte terminal elegível: {len(df):,}")

        # 3. Mapear a variável-alvo de classificação (3 classes)
        df["target_class"] = (
            df["loan_status"].map(self.TARGET_MAPPING).astype(np.int8)
        )

        # 4. Limpeza determinística de atributos
        df = self._deterministic_cleaning(df)

        self.cohort_df = df
        return self.cohort_df

    def _deterministic_cleaning(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aplica conversões determinísticas de tipos e unidades."""
        print("-> A executar higienização determinística de tipos...")

        # Limpar 'term' (e.g. ' 36 months' -> 36)
        if df["term"].dtype == object:
            df["term"] = (
                df["term"]
                .astype(str)
                .str.extract(r"(\d+)")
                .astype(float)
                .astype(pd.Int8Dtype())
            )

        # Limpar 'revol_util' se vier como string com '%'
        if df["revol_util"].dtype == object:
            df["revol_util"] = (
                df["revol_util"]
                .astype(str)
                .str.rstrip("%")
                .replace("", np.nan)
                .astype(float)
            )

        # Tratar 'emp_length' como variável ordinal numérica (anos)
        emp_map = {
            "< 1 year": 0,
            "1 year": 1,
            "2 years": 2,
            "3 years": 3,
            "4 years": 4,
            "5 years": 5,
            "6 years": 6,
            "7 years": 7,
            "8 years": 8,
            "9 years": 9,
            "10+ years": 10,
        }
        df["emp_length_years"] = df["emp_length"].map(emp_map)

        # Converter colunas temporais
        df["issue_d"] = pd.to_datetime(
            df["issue_d"], format="%b-%Y", errors="coerce"
        )
        df["earliest_cr_line"] = pd.to_datetime(
            df["earliest_cr_line"], format="%b-%Y", errors="coerce"
        )

        return df

    def get_cohort_summary(self) -> None:
        """Gera um resumo estruturado da coorte para a Secção IV do relatório."""
        if self.cohort_df is None:
            print("Nenhuma coorte carregada em memória.")
            return

        df = self.cohort_df
        print("\n" + "=" * 55)
        print("          RESUMO ESTATÍSTICO DA COORTE (FASE 2)")
        print("=" * 55)
        print(f"Total de instâncias: {len(df):,}")
        print(f"Total de atributos carregados: {df.shape[1]}")

        print("\nDistribuição das Classes de Desfecho (target_class):")
        dist = df["target_class"].value_counts(normalize=True).sort_index()
        counts = df["target_class"].value_counts().sort_index()
        class_labels = {
            0: "Good standing (Fully Paid)",
            1: "At risk (Late / Grace)",
            2: "Default (Charged Off / Default)",
        }
        for k in dist.index:
            print(
                f" - Classe {k} ({class_labels[k]}): {counts[k]:,} ({dist[k]*100:.2f}%)"
            )

        print("\nAtributos com maior percentagem de valores omissos (Top 5):")
        nulls = df.isnull().mean() * 100
        nulls = nulls[nulls > 0].sort_values(ascending=False).head(5)
        for col, pct in nulls.items():
            print(f" - {col}: {pct:.2f}% nulos")
        print("=" * 55)


if __name__ == "__main__":
    # Obtém a raiz do projeto de forma absoluta (sobe um nível a partir de src/)
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "datasets" / "accepted_2007_to_2018Q4.csv"

    print(f"A procurar ficheiro em: {data_path}")

    loader = LendingClubDataLoader(data_path)

    # Executa o carregamento e filtragem integral da coorte
    cohort = loader.load_cohort()
    loader.get_cohort_summary()