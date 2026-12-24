"""Limpeza determinística e registo auditável de tudo o que é removido.

Duas listas de auditoria acompanham os dados:
    ExclusionLog      linhas removidas (etapa, motivo, antes, removidas, depois)
    ReplacementLog    valores substituídos por omisso (coluna, regra, n)

As duas são exportadas como tabelas para o relatório. O enunciado pede
"document all exclusions, encodings, and transformations".

Todas as regras aqui são fixas (não dependem de estatísticas dos dados),
por isso podem ser aplicadas antes da partição treino/teste (decisão D6).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd

from .config import POLICY_EXCEPTION_PREFIX


@dataclass
class ExclusionLog:
    """Regista cada filtro aplicado às linhas de um conjunto de dados."""

    name: str
    steps: List[dict] = field(default_factory=list)

    def start(self, n: int, description: str) -> None:
        self.steps.append({"conjunto": self.name, "etapa": description,
                           "n_antes": n, "n_removidos": 0, "n_depois": n})

    def record(self, description: str, n_before: int, n_after: int) -> None:
        self.steps.append({"conjunto": self.name, "etapa": description,
                           "n_antes": n_before,
                           "n_removidos": n_before - n_after,
                           "n_depois": n_after})

    def filter(self, df: pd.DataFrame, keep_mask: pd.Series,
               description: str) -> pd.DataFrame:
        """Aplica uma máscara, regista o efeito e devolve o resultado."""
        before = len(df)
        out = df.loc[keep_mask.fillna(False).astype(bool)]
        self.record(description, before, len(out))
        return out

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps)


@dataclass
class ReplacementLog:
    """Regista substituições de valores-sentinela por omisso (NaN)."""

    steps: List[dict] = field(default_factory=list)

    def record(self, dataset: str, column: str, rule: str, n: int) -> None:
        self.steps.append({"conjunto": dataset, "coluna": column,
                           "regra": rule, "n_substituidos": int(n)})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps)


def _to_nan(df: pd.DataFrame, column: str, mask: pd.Series, rule: str,
            log: ReplacementLog, dataset: str) -> None:
    """Substitui por NaN onde mask é verdadeira e regista quantos."""
    if column not in df.columns:
        return
    mask = mask.fillna(False).astype(bool)
    n = int(mask.sum())
    if n:
        df.loc[mask, column] = np.nan
    log.record(dataset, column, rule, n)


class DeterministicCleaner:
    """Regras fixas de limpeza (registo D6)."""

    # coluna -> (valores-sentinela, descrição da regra)
    ACCEPTED_SENTINELS = {
        "mo_sin_old_il_acct": ([999], "999 meses = sentinela -> omisso"),
        "mo_sin_old_rev_tl_op": ([999], "999 meses = sentinela -> omisso"),
        "tot_hi_cred_lim": ([9_999_999],
                            "9 999 999 = sentinela -> omisso"),
        "total_rev_hi_lim": ([9_999_999],
                             "9 999 999 = sentinela -> omisso"),
    }

    def __init__(self, replacements: ReplacementLog):
        self.replacements = replacements

    def clean_accepted(self, df: pd.DataFrame,
                       exclusions: ExclusionLog) -> pd.DataFrame:
        """Limpa o ficheiro accepted (já com parsing determinístico)."""
        df = exclusions.filter(
            df,
            ~df["loan_status"].astype("string").str.startswith(
                POLICY_EXCEPTION_PREFIX, na=False),
            "Removidos 'Does not meet the credit policy' (aprovados fora da "
            "política de crédito normal)",
        )
        return self.apply_value_rules(df)

    def apply_value_rules(self, df: pd.DataFrame) -> pd.DataFrame:
        """Só as regras de valor (sentinelas -> omisso), sem filtrar linhas.

        É a parte da limpeza que também se aplica a um empréstimo novo na
        produção (deployment.LoanScorer): as mesmas regras, pela mesma
        ordem, para os dados chegarem ao modelo como no treino.
        """
        df = df.copy()
        log, name = self.replacements, "accepted"
        if "dti" in df.columns:
            _to_nan(df, "dti", (df["dti"] < 0) | (df["dti"] == 999),
                    "dti negativo ou 999 = sentinela -> omisso", log, name)
        if "annual_inc" in df.columns:
            _to_nan(df, "annual_inc", df["annual_inc"] == 0,
                    "rendimento anual 0 -> omisso (torna rácios indefinidos)",
                    log, name)
        for col, (values, rule) in self.ACCEPTED_SENTINELS.items():
            if col in df.columns:
                _to_nan(df, col, df[col].isin(values), rule, log, name)
        return df

    def clean_rejected_chunk(self, chunk: pd.DataFrame) -> pd.DataFrame:
        """Limpa um bloco do ficheiro rejected (colunas já renomeadas).

        Os contadores são acumulados pelo chamador (ver RejectedLoader),
        por isso aqui devolvemos apenas o bloco limpo.
        """
        chunk = chunk.copy()
        chunk.loc[chunk["risk_score"] == 0, "risk_score"] = np.nan
        chunk.loc[chunk["dti"] < 0, "dti"] = np.nan
        chunk.loc[chunk["amount_requested"] <= 0, "amount_requested"] = np.nan
        return chunk
