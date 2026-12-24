"""Rótulos observáveis numa data (análise de sensibilidade I, decisão D21).

O enunciado exige que os rótulos de treino sejam os que se conheciam na data
simulada do treino: "a model supposedly trained in 2016 cannot use the
eventual 2018 outcome of a loan originated in 2015". O loan_status do Kaggle
é uma fotografia única (março de 2019), mas a data do último pagamento
recebido (last_pymnt_d) permite reconstruir, de forma aproximada, o estado
de cada empréstimo numa data anterior. O enunciado permite usar as colunas
posteriores à concessão SÓ para derivar o alvo, e é só isso que se faz aqui:
last_pymnt_d nunca entra nos modelos.

Regra (fixada antes de correr, D21), para uma data de observação `as_of`
(o 1.º dia do mês SEGUINTE ao da observação; ex.: o estado no fim de
dezembro de 2016 usa as_of = 2017-01-01):

    emitido em as_of ou depois                      -> ainda não existia
    Fully Paid e último pagamento antes de as_of    -> Good standing (0)
    caso contrário, D = mês seguinte ao último pagamento (a 1.ª prestação
    em falta; sem pagamentos, o mês seguinte ao da emissão) e
    k = meses de D até as_of:
        k <= 0              -> a decorrer (como um Current: fica de fora)
        1 <= k <= 4         -> At risk (1)   (em atraso, ainda não perdido)
        k >= 5              -> Default (2)   (a LendingClub regista a perda
                                              por volta dos 150 dias)

Aplicada na própria fotografia (as_of = abril de 2019), a regra tem de
reproduzir o loan_status real: é assim que se valida antes de a usar.

Limitações (declaradas): um empréstimo que esteve em atraso e recuperou não
deixa rasto (aparece "a decorrer" nessa data); a data da perda é uma
aproximação; last_pymnt_d tem a resolução do mês.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Paths
from .parsing import add_months, parse_month_year

CHARGEOFF_MONTHS = 5
IN_PROGRESS = "a decorrer"
CLASS_LABEL = {0: "Good standing", 1: "At risk", 2: "Default"}

# Grupos do loan_status real usados na validação da regra
STATUS_GROUP = {
    "Fully Paid": "Fully Paid",
    "Current": "Current",
    "In Grace Period": "In Grace Period",
    "Late (16-30 days)": "Late",
    "Late (31-120 days)": "Late",
    "Charged Off": "Charged Off / Default",
    "Default": "Charged Off / Default",
}
# Critério de aceitação da regra (D21, fixado antes de correr)
RULE_MIN = {"Charged Off / Default": ("Default", 0.95),
            "Late": ("At risk", 0.80)}


def _month_index(d: pd.Series) -> pd.Series:
    return d.dt.year * 12 + d.dt.month


class LabelAsOf:
    """Estado (0/1/2) de cada empréstimo numa data; NA = a decorrer ou
    ainda não emitido."""

    def __init__(self, as_of: pd.Timestamp,
                 chargeoff_months: int = CHARGEOFF_MONTHS):
        self.as_of = pd.Timestamp(as_of)
        self.chargeoff_months = chargeoff_months

    def months_overdue(self, df: pd.DataFrame) -> pd.Series:
        """Meses desde a 1.ª prestação em falta até as_of (<= 0: em dia)."""
        last = df["last_pymnt_d"].where(df["last_pymnt_d"].notna(),
                                        df["issue_d"])
        first_missed = add_months(last, pd.Series(1, index=df.index))
        return (self.as_of.year * 12 + self.as_of.month
                - _month_index(first_missed))

    def status(self, df: pd.DataFrame) -> pd.Series:
        """Precisa de issue_d, loan_status (final) e last_pymnt_d."""
        out = pd.Series(pd.NA, index=df.index, dtype="Int8")
        issued = df["issue_d"] < self.as_of
        paid = (df["loan_status"] == "Fully Paid") \
            & (df["last_pymnt_d"] < self.as_of)
        k = self.months_overdue(df)
        out[issued & paid] = 0
        rest = issued & ~paid
        out[rest & (k >= 1) & (k < self.chargeoff_months)] = 1
        out[rest & (k >= self.chargeoff_months)] = 2
        return out


def describe(status: pd.Series) -> pd.Series:
    return status.map(CLASS_LABEL).astype("object").fillna(IN_PROGRESS)


def validate_rule(df: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Aplica a regra na data da fotografia e compara com o loan_status real.

    Devolve, para cada grupo do estado real, a percentagem reconstruída em
    cada estado (linhas somam 100%) e o n.
    """
    rec = describe(LabelAsOf(as_of).status(df))
    real = df["loan_status"].map(STATUS_GROUP).fillna("outro")
    t = pd.crosstab(real, rec)
    for c in (IN_PROGRESS, *CLASS_LABEL.values()):
        if c not in t:
            t[c] = 0
    t = t[[IN_PROGRESS, *CLASS_LABEL.values()]]
    pct = 100 * t.div(t.sum(axis=1), axis=0)
    pct.insert(0, "n", t.sum(axis=1))
    return pct.reset_index().rename(columns={"loan_status": "estado_real"})


def rule_accepted(validation: pd.DataFrame) -> tuple[bool, dict]:
    """Critério da D21: >= 95% dos Charged Off/Default reconstruídos como
    Default e >= 80% dos Late como At risk."""
    v = validation.set_index("estado_real")
    rates, ok = {}, True
    for group, (state, minimum) in RULE_MIN.items():
        rate = float(v.loc[group, state]) / 100 if group in v.index else np.nan
        rates[group] = rate
        ok &= bool(np.isfinite(rate) and rate >= minimum)
    return ok, rates


def read_last_payment(paths: Paths) -> pd.DataFrame:
    """id e last_pymnt_d do CSV original (só para derivar o alvo).

    Guarda uma cópia em datasets/processed/ultimo_pagamento.parquet para
    não voltar a ler o CSV de 1,6 GB.
    """
    cache = paths.processed_dir / "ultimo_pagamento.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    print(f"-> A ler id e last_pymnt_d de {paths.accepted_csv.name} "
          "(só da primeira vez)...", flush=True)
    raw = pd.read_csv(paths.accepted_csv, usecols=["id", "last_pymnt_d"],
                      dtype=str)
    out = pd.DataFrame({
        "id": pd.to_numeric(raw["id"], errors="coerce").astype("Int64"),
        "last_pymnt_d": parse_month_year(raw["last_pymnt_d"])})
    out = out[out["id"].notna()].drop_duplicates("id")
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache, index=False)
    return out


def attach_last_payment(df: pd.DataFrame, last: pd.DataFrame
                        ) -> pd.DataFrame:
    """Junta last_pymnt_d pelo id (sem mudar a ordem das linhas)."""
    key = pd.to_numeric(df["id"], errors="coerce").astype("Int64")
    lp = last.set_index("id")["last_pymnt_d"]
    out = df.copy()
    out["last_pymnt_d"] = key.map(lp).to_numpy()
    return out
