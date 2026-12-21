"""Leitura dos ficheiros brutos da LendingClub.

AcceptedLoader
    Lê só as colunas necessárias (definidas pela matriz de elegibilidade),
    remove as 33 linhas de rodapé do ficheiro do Kaggle e aplica o parsing
    determinístico (datas, prazo, percentagens, antiguidade no emprego).

RejectedLoader
    O ficheiro tem ~27,6 M de linhas, por isso é lido em blocos. Produz:
      - uma amostra aleatória reprodutível (para testes de hipóteses);
      - agregados por estado calculados sobre TODAS as linhas do período
        (para o clustering de estados).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .cleaning import DeterministicCleaner, ExclusionLog, ReplacementLog
from .eligibility import ColumnEligibility
from .parsing import (parse_emp_length, parse_month_year, parse_percent,
                      parse_term_months)


class AcceptedLoader:
    """Leitura + parsing determinístico do ficheiro accepted."""

    def __init__(self, path: Path, eligibility: ColumnEligibility):
        self.path = Path(path)
        self.eligibility = eligibility

    def load(self, exclusions: ExclusionLog) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(f"Não encontrei o ficheiro: {self.path}")

        # 1. Ler só o cabeçalho e garantir que todas as colunas têm regra
        header = pd.read_csv(self.path, nrows=0).columns
        self.eligibility.check_covers(header)

        # 2. Ler apenas as colunas necessárias (poupa memória e tempo)
        cols = [c for c in self.eligibility.columns_to_load() if c in header]
        print(f"-> A ler {len(cols)} de {len(header)} colunas de "
              f"{self.path.name}...")
        t0 = time.perf_counter()
        df = pd.read_csv(self.path, usecols=cols, low_memory=False)
        print(f"   {len(df):,} linhas em {time.perf_counter() - t0:.1f}s")
        exclusions.start(len(df), "Linhas lidas do ficheiro accepted")

        # 3. Remover linhas de rodapé (sem montante nem data)
        df = exclusions.filter(
            df, df["loan_amnt"].notna() | df["issue_d"].notna(),
            "Removidas linhas de rodapé do ficheiro (sem montante nem data)")

        return self.parse(df)

    @staticmethod
    def parse(df: pd.DataFrame) -> pd.DataFrame:
        """Conversões determinísticas (não aprendem nada com os dados)."""
        df = df.copy()
        df["issue_d"] = parse_month_year(df["issue_d"])
        df["earliest_cr_line"] = parse_month_year(df["earliest_cr_line"])
        df["term"] = parse_term_months(df["term"])
        df["int_rate"] = parse_percent(df["int_rate"])
        df["revol_util"] = parse_percent(df["revol_util"])
        df["emp_length_years"] = parse_emp_length(df["emp_length"])
        return df


@dataclass
class RejectedSummary:
    sample: pd.DataFrame
    by_state: pd.DataFrame
    counters: Dict[str, int]


class RejectedLoader:
    """Leitura por blocos do ficheiro rejected."""

    RENAME = {
        "Amount Requested": "amount_requested",
        "Application Date": "application_date",
        "Loan Title": "loan_title",
        "Risk_Score": "risk_score",
        "Debt-To-Income Ratio": "dti",
        "Zip Code": "zip_code",
        "State": "addr_state",
        "Employment Length": "emp_length",
        "Policy Code": "policy_code",
    }

    def __init__(self, path: Path, cleaner: DeterministicCleaner,
                 chunksize: int = 1_000_000):
        self.path = Path(path)
        self.cleaner = cleaner
        self.chunksize = chunksize

    def load(self, start: pd.Timestamp, end: pd.Timestamp,
             sample_frac: float, random_state: int,
             exclusions: ExclusionLog) -> RejectedSummary:
        if not self.path.exists():
            raise FileNotFoundError(f"Não encontrei o ficheiro: {self.path}")
        print(f"-> A ler {self.path.name} por blocos "
              f"(período {start:%Y-%m} a {end:%Y-%m}, exclusivo)...")

        rng = np.random.RandomState(random_state)
        samples = []
        agg_parts = []
        c = {"lidas": 0, "fora_periodo": 0, "risk_score_0": 0,
             "dti_negativo": 0, "montante_nao_positivo": 0}
        t0 = time.perf_counter()

        for i, chunk in enumerate(pd.read_csv(
                self.path, chunksize=self.chunksize, low_memory=False), 1):
            chunk = chunk.rename(columns=self.RENAME)
            c["lidas"] += len(chunk)

            # parsing determinístico
            chunk["application_date"] = pd.to_datetime(
                chunk["application_date"], format="%Y-%m-%d", errors="coerce")
            chunk["dti"] = parse_percent(chunk["dti"])
            chunk["risk_score"] = pd.to_numeric(chunk["risk_score"],
                                                errors="coerce")
            chunk["amount_requested"] = pd.to_numeric(
                chunk["amount_requested"], errors="coerce")

            in_period = ((chunk["application_date"] >= start)
                         & (chunk["application_date"] < end))
            c["fora_periodo"] += int((~in_period).sum())
            chunk = chunk.loc[in_period]

            c["risk_score_0"] += int((chunk["risk_score"] == 0).sum())
            c["dti_negativo"] += int((chunk["dti"] < 0).sum())
            c["montante_nao_positivo"] += int(
                (chunk["amount_requested"] <= 0).sum())
            chunk = self.cleaner.clean_rejected_chunk(chunk)

            # agregados aditivos por estado (somas e contagens)
            g = chunk.groupby("addr_state")
            agg_parts.append(pd.DataFrame({
                "n_rejeitados": g.size(),
                "soma_montante": g["amount_requested"].sum(),
                "n_montante": g["amount_requested"].count(),
                "soma_risk": g["risk_score"].sum(),
                "n_risk": g["risk_score"].count(),
            }))

            keep = ["application_date", "amount_requested", "risk_score",
                    "dti", "addr_state", "emp_length", "policy_code"]
            samples.append(chunk[keep].sample(frac=sample_frac,
                                              random_state=rng))
            print(f"   bloco {i}: {c['lidas']:,} linhas "
                  f"({time.perf_counter() - t0:.0f}s)")

        exclusions.start(c["lidas"], "Linhas lidas do ficheiro rejected")
        exclusions.record("Removidos pedidos fora do período da coorte",
                          c["lidas"], c["lidas"] - c["fora_periodo"])

        agg = pd.concat(agg_parts).groupby(level=0).sum()
        by_state = pd.DataFrame({
            "n_rejeitados": agg["n_rejeitados"].astype(int),
            "montante_medio_rejeitados": agg["soma_montante"]
            / agg["n_montante"],
            "risk_score_medio_rejeitados": agg["soma_risk"] / agg["n_risk"],
            "pct_risk_score_disponivel": 100 * agg["n_risk"]
            / agg["n_rejeitados"],
        })
        by_state.index.name = "addr_state"
        sample = pd.concat(samples, ignore_index=True)
        return RejectedSummary(sample=sample, by_state=by_state, counters=c)

    def record_replacements(self, summary: RejectedSummary,
                            log: ReplacementLog) -> None:
        c = summary.counters
        log.record("rejected", "risk_score", "0 = sem pontuação -> omisso",
                   c["risk_score_0"])
        log.record("rejected", "dti", "negativo (-1) = sentinela -> omisso",
                   c["dti_negativo"])
        log.record("rejected", "amount_requested", "<= 0 -> omisso",
                   c["montante_nao_positivo"])
