"""Construção das coortes de cada tarefa (decisões D1 e D3).

Uma "coorte" é o conjunto de empréstimos elegíveis para uma tarefa, com o
respetivo alvo. Cada tarefa tem a sua, porque cada uma faz uma pergunta
diferente:

    regressao       Que taxa de juro receberia este candidato?
                    -> todos os empréstimos de 2013-2018, INCLUINDO Current
                       (a taxa é conhecida desde a emissão).
    classificacao   Qual o estado do empréstimo na fotografia de 2019-03?
                    -> 2013-2018 sem Current (desfecho ainda desconhecido).
    madura          Com rótulos finais, o empréstimo foi pago ou perdido?
                    -> só empréstimos cujo prazo terminou até 2018-12
                       (fotografia 2019-03 menos 3 meses de margem).

Cada coorte traz o seu ExclusionLog, para o relatório mostrar quantas
linhas saíram em cada passo e porquê.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import pandas as pd

from .cleaning import ExclusionLog
from .config import (StudyDates, TARGET_3CLASS, TARGET_MATURE_BINARY)
from .parsing import add_months


@dataclass
class Cohort:
    name: str
    task: str          # "regressao" ou "classificacao" (define as features)
    target: str        # nome da coluna-alvo
    data: pd.DataFrame
    log: ExclusionLog
    description: str


class CohortBuilder:
    """Constrói as três coortes a partir dos dados já limpos."""

    def __init__(self, df: pd.DataFrame, dates: StudyDates):
        self.df = df
        self.dates = dates

    # -- base comum --------------------------------------------------------
    def _base(self, name: str) -> tuple[pd.DataFrame, ExclusionLog]:
        log = ExclusionLog(name)
        log.start(len(self.df), "Empréstimos após limpeza determinística")
        d = self.dates
        df = log.filter(
            self.df,
            (self.df["issue_d"] >= d.cohort_start)
            & (self.df["issue_d"] < d.cohort_end),
            f"Emitidos fora de [{d.cohort_start:%Y-%m}, {d.cohort_end:%Y-%m})"
            " (D1: esquema de bureau incompleto antes de 2013)",
        )
        return df, log

    # -- coortes -------------------------------------------------------------
    def regression(self) -> Cohort:
        df, log = self._base("regressao")
        df = log.filter(df, df["int_rate"].notna(), "Sem int_rate")
        return Cohort(
            "regressao", "regressao", "int_rate", df.copy(), log,
            "Todos os empréstimos 2013-2018 (inclui Current): int_rate é "
            "conhecido desde a emissão.")

    def classification(self) -> Cohort:
        df, log = self._base("classificacao")
        df = log.filter(
            df, df["loan_status"] != "Current",
            "Removidos Current (desfecho ainda desconhecido na fotografia)")
        target = df["loan_status"].map(TARGET_3CLASS)
        df = log.filter(df, target.notna(),
                        "Estados sem correspondência no alvo de 3 classes")
        df = df.copy()
        df["target_class"] = df["loan_status"].map(TARGET_3CLASS).astype(
            "int8")
        return Cohort(
            "classificacao", "classificacao", "target_class", df, log,
            "Estado na fotografia de 2019-03 em 3 classes; sem Current.")

    def mature_binary(self) -> Cohort:
        df, log = self._base("madura")
        maturity = add_months(df["issue_d"], df["term"])
        cutoff = self.dates.maturity_cutoff
        df = log.filter(
            df, maturity <= cutoff,
            f"Prazo contratual não terminado até {cutoff:%Y-%m} "
            f"(fotografia {self.dates.snapshot_month:%Y-%m} menos margem de "
            f"{self.dates.maturity_margin_months} meses)")
        target = df["loan_status"].map(TARGET_MATURE_BINARY)
        df = log.filter(
            df, target.notna(),
            "Ainda Current/Late/Grace apesar de maduros (rótulo não final)")
        df = df.copy()
        df["target_default"] = df["loan_status"].map(
            TARGET_MATURE_BINARY).astype("int8")
        return Cohort(
            "madura", "classificacao", "target_default", df, log,
            "Empréstimos com prazo terminado até 2018-12: Fully Paid (0) vs "
            "Charged Off/Default (1).")

    def build_all(self) -> Dict[str, Cohort]:
        return {c.name: c for c in
                (self.regression(), self.classification(),
                 self.mature_binary())}
