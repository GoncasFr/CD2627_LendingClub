import json

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression

from lendingclub.evaluation import (FoldCache, ParamSampler, ResultsLog, best_params,
                                    bootstrap_ci, classification_metrics,
                                    confusion_table, evaluate_cv,
                                    paired_bootstrap_diff, random_search,
                                    regression_metrics, tuning_sample)
from lendingclub.splits import PeriodExpandingCV


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    n = 3000
    dates = pd.to_datetime("2013-01-01") + pd.to_timedelta(
        np.sort(rng.integers(0, 365 * 4, n)), unit="D")
    dates = dates.to_period("M").to_timestamp()
    x = rng.normal(size=n)
    y_reg = 2 * x + rng.normal(scale=0.5, size=n)
    y_clf = np.select([x > 1.0, x > 0.8], [2, 1], 0)
    return pd.DataFrame({"issue_d": dates, "x": x, "y_reg": y_reg,
                         "y_clf": y_clf})


def test_metricas_regressao_perfeitas():
    m = regression_metrics([1, 2, 3], [1, 2, 3])
    assert m == {"mae": 0, "rmse": 0, "r2": 1}


def test_metricas_classificacao():
    y = np.array([0, 0, 1, 2])
    proba = np.array([[.9, .05, .05], [.2, .7, .1], [.1, .8, .1],
                      [.1, .1, .8]])
    m = classification_metrics(y, proba, [0, 1, 2])
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["f1_micro"] == pytest.approx(0.75)        # micro = exatidão
    assert m["recall_c0"] == pytest.approx(0.5)
    assert m["precision_c1"] == pytest.approx(0.5)
    assert m["auc_macro"] == pytest.approx(1.0)


def test_matriz_confusao_com_nomes():
    t = confusion_table([0, 1, 1], [0, 1, 0], [0, 1], {0: "A", 1: "B"})
    assert t.loc["B", "A"] == 1 and t.index.name == "real"


def test_amostra_mantem_proporcoes(frame):
    s = tuning_sample(frame, 1000, stratify="y_clf")
    assert abs(len(s) - 1000) < 40
    assert s["issue_d"].is_monotonic_increasing
    full = frame["y_clf"].value_counts(normalize=True)
    part = s["y_clf"].value_counts(normalize=True)
    assert (full - part).abs().max() < 0.02


def test_sampler_reprodutivel_e_sem_repeticoes():
    space = {"a": [1, 2, 3], "b": lambda rng: float(rng.uniform())}
    c1, c2 = list(ParamSampler(space, 5, 1)), list(ParamSampler(space, 5, 1))
    assert c1 == c2 and len({json.dumps(c) for c in c1}) == 5
    assert len(list(ParamSampler({"a": [1, 2]}, 10))) == 2  # espaço esgota


def test_cv_e_pesquisa_com_retoma(frame, tmp_path):
    cv = PeriodExpandingCV(frame["issue_d"], "half", 4)
    cache = FoldCache(frame[["x"]], frame["y_reg"], cv)
    assert cache.last(2) == [3, 4]
    rows = evaluate_cv(LinearRegression, cache, "regression", folds=[3, 4])
    assert [r["fold"] for r in rows] == [3, 4]
    assert all(r["r2"] > 0.9 for r in rows)

    log = ResultsLog(tmp_path / "log.csv")
    space = {"strategy": ["mean", "median", "quantile"]}
    make = lambda p: DummyRegressor(**p, quantile=0.5)
    random_search("dummy", make, space, 3, cache, "regression", log,
                  verbose=False)
    first = log.load()
    assert len(first) == 3 and (first["status"] == "ok").all()
    # retoma: correr outra vez não duplica nada
    random_search("dummy", make, space, 3, cache, "regression", log,
                  verbose=False)
    assert len(log.load()) == 3
    assert best_params(log.load(), "dummy", "regression")["strategy"] in \
        {"mean", "median", "quantile"}


def test_erro_numa_configuracao_nao_para_a_pesquisa(frame, tmp_path):
    cv = PeriodExpandingCV(frame["issue_d"], "half", 4)
    log = ResultsLog(tmp_path / "log.csv")
    space = {"strategy": ["most_frequent", "nao_existe"]}
    cache = FoldCache(frame[["x"]], frame["y_clf"], cv)
    random_search("dummy", lambda p: DummyClassifier(**p), space, 2, cache,
                  "classification", log, labels=[0, 1, 2], verbose=False)
    st = log.load().set_index("params")["status"]
    assert set(st) == {"ok", "erro"}


def test_bootstrap(frame):
    y = frame["y_reg"].to_numpy()
    ci = bootstrap_ci("regression", y, y + 0.1, n_boot=50)
    mae = ci.set_index("metrica").loc["mae"]
    assert mae["ic_inf"] <= mae["valor"] <= mae["ic_sup"]
    d = paired_bootstrap_diff("regression", y, y + 0.1, y + 1.0, "mae",
                              n_boot=50)
    assert d["ic_sup"] < 0          # A tem claramente menos erro do que B


def test_cache_aprende_o_preprocessamento_so_no_treino(frame):
    from sklearn.preprocessing import StandardScaler
    cv = PeriodExpandingCV(frame["issue_d"], "half", 4)
    cache = FoldCache(frame[["x"]], frame["y_reg"], cv, StandardScaler)
    Xtr, _, Xva, _ = cache.folds[1]
    assert abs(float(Xtr.mean().iloc[0])) < 1e-5       # centrado no treino
    assert Xtr.dtypes.iloc[0] == np.float32
