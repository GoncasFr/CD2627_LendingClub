import numpy as np
import pandas as pd
import pytest

from lendingclub.splits import PeriodExpandingCV, TemporalSplitter


@pytest.fixture
def monthly():
    dates = pd.Series(pd.date_range("2013-01-01", "2016-12-01", freq="MS"))
    return pd.DataFrame({"issue_d": np.repeat(dates.values, 3)})


def test_teste_sempre_depois_do_treino(monthly):
    train, test = TemporalSplitter().split(monthly, pd.Timestamp("2016-01-01"))
    assert train["issue_d"].max() < test["issue_d"].min()
    assert len(train) + len(test) == len(monthly)


def test_cv_janela_crescente_sem_olhar_para_o_futuro(monthly):
    cv = PeriodExpandingCV(monthly["issue_d"], freq="half",
                           min_train_periods=4)
    assert cv.get_n_splits() == 4            # 8 semestres - 4
    previous = 0
    for tr, va in cv.split(monthly):
        d = monthly["issue_d"]
        assert d.iloc[tr].max() < d.iloc[va].min()     # passado -> futuro
        assert len(tr) > previous                      # janela cresce
        previous = len(tr)
        # mesmo mês nunca dividido entre treino e validação
        assert not set(d.iloc[tr]) & set(d.iloc[va])


def test_describe_tem_rotulos_legiveis(monthly):
    t = PeriodExpandingCV(monthly["issue_d"]).describe()
    assert t.iloc[0]["validacao"] == "2015S1"
    assert t.iloc[0]["treino_de"] == "2013S1"
