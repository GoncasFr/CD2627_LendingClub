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
