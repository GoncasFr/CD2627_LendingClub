import pandas as pd
import pytest

from lendingclub.label_availability import (LabelAsOf, rule_accepted,
                                            validate_rule)

T = pd.Timestamp("2017-01-01")      # estado no fim de dezembro de 2016


def loans(rows):
    d = pd.DataFrame(rows, columns=["issue_d", "loan_status", "last_pymnt_d"])
    for c in ("issue_d", "last_pymnt_d"):
        d[c] = pd.to_datetime(d[c])
    return d


def test_regra_no_fim_de_2016():
    d = loans([
        ("2014-01-01", "Fully Paid", "2016-06-01"),    # já pago -> 0
        ("2015-01-01", "Fully Paid", "2018-01-01"),    # ainda a pagar -> NA
        ("2014-01-01", "Charged Off", "2016-11-01"),   # 1 mês em falta -> 1
        ("2014-01-01", "Charged Off", "2016-08-01"),   # 4 meses -> 1
        ("2014-01-01", "Charged Off", "2016-07-01"),   # 5 meses -> 2
        ("2014-01-01", "Charged Off", "2016-12-01"),   # pagou em dez. -> NA
        ("2016-06-01", "Charged Off", None),           # nunca pagou -> 2
        ("2016-11-01", "Charged Off", None),           # emitido em nov. -> 1
        ("2015-01-01", "Current", "2019-03-01"),       # a decorrer -> NA
        ("2015-01-01", "Late (31-120 days)", "2019-01-01"),  # -> NA
        ("2017-02-01", "Fully Paid", "2017-12-01"),    # ainda não existia
    ])
    got = LabelAsOf(T).status(d).tolist()
    exp = [0, pd.NA, 1, 1, 2, pd.NA, 2, 1, pd.NA, pd.NA, pd.NA]
    assert [None if pd.isna(g) else int(g) for g in got] == \
        [None if pd.isna(e) else e for e in exp]


def test_validacao_na_fotografia():
    snap = pd.Timestamp("2019-04-01")     # estado no fim de março de 2019
    d = loans([
        ("2015-01-01", "Current", "2019-03-01"),
        ("2015-01-01", "Late (16-30 days)", "2019-02-01"),
        ("2015-01-01", "Late (31-120 days)", "2018-12-01"),
        ("2015-01-01", "Charged Off", "2018-06-01"),
        ("2015-01-01", "Charged Off", "2017-02-01"),
        ("2014-01-01", "Fully Paid", "2016-03-01"),
    ])
    v = validate_rule(d, snap).set_index("estado_real")
    assert v.loc["Current", "a decorrer"] == 100
    assert v.loc["Late", "At risk"] == 100
    assert v.loc["Charged Off / Default", "Default"] == 100
    assert v.loc["Fully Paid", "Good standing"] == 100
    ok, rates = rule_accepted(validate_rule(d, snap))
    assert ok and rates["Late"] == pytest.approx(1.0)


def test_regra_rejeitada_quando_falha_o_criterio():
    snap = pd.Timestamp("2019-04-01")
    d = loans([("2015-01-01", "Charged Off", "2019-03-01")] * 2
              + [("2015-01-01", "Charged Off", "2018-01-01")] * 8
              + [("2015-01-01", "Late (31-120 days)", "2018-12-01")])
    ok, rates = rule_accepted(validate_rule(d, snap))
    assert not ok and rates["Charged Off / Default"] == pytest.approx(0.8)
