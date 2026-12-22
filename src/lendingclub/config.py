"""Configuração central do projeto: caminhos, datas de corte e constantes.

Todas as datas e decisões metodológicas (registo D1-D6) vivem aqui, num único
sítio. Assim, notebooks, scripts e testes usam exatamente os mesmos valores.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# Raiz do projeto: src/lendingclub/config.py -> parents[2].
# A variável de ambiente LENDINGCLUB_ROOT permite apontar para outra pasta
# (usada nos testes com dados sintéticos); normalmente não é definida.
PROJECT_ROOT = Path(os.environ.get(
    "LENDINGCLUB_ROOT", Path(__file__).resolve().parents[2])).resolve()

RANDOM_STATE = 42

# Fração da amostra aleatória do ficheiro rejected gravada na etapa 1
REJECTED_SAMPLE_FRAC = 0.01

# Data a partir da qual o Risk_Score do rejected deixa de ser o FICO
# (dicionário de dados da LendingClub)
RISK_SCORE_CHANGE = pd.Timestamp("2013-11-05")


@dataclass(frozen=True)
class Paths:
    """Pastas do projeto (podem ser trocadas nos testes)."""

    root: Path = PROJECT_ROOT

    @property
    def raw_dir(self) -> Path:
        return self.root / "datasets"

    @property
    def processed_dir(self) -> Path:
        return self.root / "datasets" / "processed"

    @property
    def tables_dir(self) -> Path:
        return self.root / "outputs" / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.root / "outputs" / "figures"

    @property
    def accepted_csv(self) -> Path:
        return self.raw_dir / "accepted_2007_to_2018Q4.csv"

    @property
    def rejected_csv(self) -> Path:
        return self.raw_dir / "rejected_2007_to_2018Q4.csv"

    def ensure(self) -> None:
        """Cria as pastas de saída se ainda não existirem."""
        for d in (self.processed_dir, self.tables_dir, self.figures_dir):
            d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class StudyDates:
    """Datas de calendário que definem coortes e partições (decisões D1 e D3).

    Convenção: intervalos fechados à esquerda e abertos à direita,
    [início, fim). Ex.: treino da regressão = [2013-01-01, 2018-01-01).
    """

    # Mês da fotografia do loan_status (moda de last_pymnt_d e
    # last_credit_pull_d nos Current = 2019-03; ver profiling_report.txt)
    snapshot_month: pd.Timestamp = pd.Timestamp("2019-03-01")

    # D1: início da coorte de modelação (esquema de bureau completo)
    cohort_start: pd.Timestamp = pd.Timestamp("2013-01-01")
    cohort_end: pd.Timestamp = pd.Timestamp("2019-01-01")

    # D3: regressão -> teste = 2018
    regression_test_start: pd.Timestamp = pd.Timestamp("2018-01-01")

    # D3: classificação principal -> teste = 2017-2018
    classification_test_start: pd.Timestamp = pd.Timestamp("2017-01-01")

    # D3: classificação complementar (madura) -> treino 2013-2014,
    # teste a partir de 2015-01 (o fim é dado pela regra de maturação)
    mature_test_start: pd.Timestamp = pd.Timestamp("2015-01-01")

    # D3 (revisão): margem de segurança da maturação. Um empréstimo só é
    # "maduro" se o prazo terminou pelo menos 3 meses antes da fotografia.
    # Sem margem, os empréstimos cuja última prestação vencia no próprio mês
    # da fotografia (ainda por processar) eram excluídos, e são sobretudo
    # bons pagadores (6 889 casos na 1.ª execução) -> enviesamento.
    maturity_margin_months: int = 3

    @property
    def maturity_cutoff(self) -> pd.Timestamp:
        """Último mês de fim de prazo aceite como maduro (2018-12)."""
        return self.snapshot_month - pd.DateOffset(
            months=self.maturity_margin_months)


# Mapeamento do alvo de classificação (Secção 3 do enunciado)
TARGET_3CLASS = {
    "Fully Paid": 0,
    "In Grace Period": 1,
    "Late (16-30 days)": 1,
    "Late (31-120 days)": 1,
    "Charged Off": 2,
    "Default": 2,
}
CLASS_NAMES = {0: "Good standing", 1: "At risk", 2: "Default"}

# Alvo binário da análise madura: 0 = pago, 1 = perda
TARGET_MATURE_BINARY = {"Fully Paid": 0, "Charged Off": 1, "Default": 1}

# Estados excluídos de todas as coortes (D3): aprovados fora da política
POLICY_EXCEPTION_PREFIX = "Does not meet the credit policy"


@dataclass(frozen=True)
class ProjectConfig:
    """Agrega tudo o que um script ou notebook precisa."""

    paths: Paths = field(default_factory=Paths)
    dates: StudyDates = field(default_factory=StudyDates)
    random_state: int = RANDOM_STATE
