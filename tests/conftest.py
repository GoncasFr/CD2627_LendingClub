"""Dados de teste pequenos e controlados, partilhados por todos os testes."""

import pandas as pd
import pytest


@pytest.fixture
def loans() -> pd.DataFrame:
    """Empréstimos fictícios já com parsing (datas como Timestamp)."""
    rows = [
        # issue_d,   term, status,                 int_rate, dti, annual_inc
        ("2012-06-01", 36, "Fully Paid", 10.0, 15.0, 50000),
        ("2013-02-01", 36, "Fully Paid", 11.0, 999.0, 60000),
        ("2013-08-01", 60, "Charged Off", 18.0, 20.0, 0),
        ("2014-01-01", 60, "Current", 15.0, -1.0, 70000),
        ("2015-05-01", 36, "Late (31-120 days)", 20.0, 25.0, 40000),
        ("2015-12-01", 36, "Fully Paid", 9.0, 10.0, 90000),
        ("2016-01-01", 36, "Fully Paid", 9.5, 11.0, 85000),
        ("2016-04-01", 36, "Charged Off", 22.0, 30.0, 45000),
        ("2017-07-01", 36, "Current", 12.0, 12.0, 80000),
        ("2017-09-01", 36, "In Grace Period", 16.0, 18.0, 55000),
        ("2018-02-01", 60, "Fully Paid", 13.0, 14.0, 65000),
        ("2018-11-01", 36,
         "Does not meet the credit policy. Status:Fully Paid",
         14.0, 16.0, 50000),
    ]
    df = pd.DataFrame(rows, columns=["issue_d", "term", "loan_status",
                                     "int_rate", "dti", "annual_inc"])
    df["issue_d"] = pd.to_datetime(df["issue_d"])
    df["term"] = df["term"].astype("Int64")
    df["id"] = range(len(df))
    df["mo_sin_old_rev_tl_op"] = [100, 999, 50, 60, 70, 80, 85, 90, 100, 110,
                                  120, 130]
    return df


def make_model_frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Tabela sintética com todas as colunas que os pipelines usam."""
    import numpy as np
    from lendingclub.eligibility import ColumnEligibility

    rng = np.random.default_rng(seed)
    elig = ColumnEligibility()
    df = pd.DataFrame(index=range(n))
    numeric = set(elig.features_for("classificacao")) - {
        "term", "purpose", "home_ownership", "emp_length", "grade",
        "sub_grade", "verification_status", "verification_status_joint",
        "application_type"}
    for c in sorted(numeric):
        df[c] = rng.gamma(2.0, 10.0, n)
        df.loc[rng.random(n) < 0.05, c] = np.nan      # 5% omissos
    df["issue_d"] = pd.to_datetime("2013-01-01") + pd.to_timedelta(
        rng.integers(0, 6 * 365, n), unit="D")
    df["issue_d"] = df["issue_d"].dt.to_period("M").dt.to_timestamp()
    df["earliest_cr_line"] = df["issue_d"] - pd.to_timedelta(
        rng.integers(365, 30 * 365, n), unit="D")
    df["term"] = pd.array(rng.choice([36, 60], n), dtype="Int64")
    df["purpose"] = rng.choice(["debt_consolidation", "credit_card", "car"], n)
    df["home_ownership"] = rng.choice(["RENT", "MORTGAGE", "OWN"], n)
    df["emp_length"] = rng.choice(["< 1 year", "10+ years", None], n)
    df["emp_length_years"] = df["emp_length"].map({"< 1 year": 0.0,
                                                   "10+ years": 10.0})
    df["emp_title"] = rng.choice(["Teacher", None, " "], n)
    df["grade"] = rng.choice(list("ABCDEFG"), n)
    df["sub_grade"] = df["grade"] + rng.choice(list("12345"), n)
    df["verification_status"] = rng.choice(["Verified", "Not Verified"], n)
    df["application_type"] = rng.choice(["Individual", "Joint App"], n,
                                        p=[0.8, 0.2])
    joint = df["application_type"] == "Joint App"
    df["annual_inc"] = rng.uniform(2e4, 2e5, n)
    df["annual_inc_joint"] = np.where(joint, df["annual_inc"] * 1.6, np.nan)
    df["dti"] = rng.uniform(0, 40, n)
    df["dti_joint"] = np.where(joint, rng.uniform(0, 40, n), np.nan)
    df["verification_status_joint"] = np.where(joint, "Verified", None)
    df["installment"] = rng.uniform(50, 1500, n)
    df["int_rate"] = rng.uniform(5, 30, n)
    df["fico_range_low"] = rng.integers(660, 845, n).astype(float)
    df["fico_range_high"] = df["fico_range_low"] + 4
    df["addr_state"] = rng.choice(["CA", "NY"], n)
    return df


@pytest.fixture
def model_frame() -> pd.DataFrame:
    return make_model_frame()
