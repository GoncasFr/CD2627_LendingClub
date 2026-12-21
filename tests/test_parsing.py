import numpy as np
import pandas as pd

from lendingclub.parsing import (add_months, parse_emp_length,
                                 parse_month_year, parse_percent,
                                 parse_term_months)


def test_month_year_aceita_omissos_e_lixo():
    s = pd.Series(["Dec-2015", None, np.nan, "lixo", "Mar-2019"])
    out = parse_month_year(s)
    assert out.iloc[0] == pd.Timestamp("2015-12-01")
    assert out.iloc[1:4].isna().all()
    assert out.iloc[4] == pd.Timestamp("2019-03-01")


def test_term_e_percentagem():
    assert parse_term_months(pd.Series([" 36 months", " 60 months"])).tolist() == [36, 60]
    out = parse_percent(pd.Series(["10%", "493.6%", None]))
    assert out.iloc[0] == 10.0 and out.iloc[1] == 493.6 and np.isnan(out.iloc[2])


def test_emp_length_nao_imputa_omissos():
    out = parse_emp_length(pd.Series(["< 1 year", "10+ years", None]))
    assert out.iloc[0] == 0 and out.iloc[1] == 10 and np.isnan(out.iloc[2])


def test_add_months_atravessa_anos():
    d = pd.Series(pd.to_datetime(["2016-03-01", "2014-11-01"]))
    out = add_months(d, pd.Series([36, 60]))
    assert out.tolist() == [pd.Timestamp("2019-03-01"),
                            pd.Timestamp("2019-11-01")]
