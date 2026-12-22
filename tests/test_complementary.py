import numpy as np
import pandas as pd
import pytest

from lendingclub import complementary as C


def test_todos_os_estados_tem_regiao():
    states = ["AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL",
              "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME",
              "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH",
              "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI",
              "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI",
              "WY"]
    assert set(states) == set(C.STATE_REGION)
    assert (C.region_of(pd.Series(states)) != "Outro").all()


def test_reweight_e_inverso():
    rng = np.random.default_rng(0)
    P = rng.dirichlet([1, 1, 1], 100)
    a, b = np.array([.7, .1, .2]), np.array([.5, .3, .2])
    np.testing.assert_allclose(C.reweight(C.reweight(P, a, b), b, a), P)


def test_prior_efetivo():
    tp = np.array([.8, .01, .19])
    np.testing.assert_allclose(C.effective_prior(
        {"class_weight": "balanced"}, tp), [1 / 3] * 3)
    np.testing.assert_allclose(C.effective_prior({}, tp), tp)


def test_em_recupera_proporcoes_com_probabilidades_calibradas():
    # duas gaussianas por classe com posteriores exatas: o EM deve
    # recuperar as proporções novas sem ver os rótulos
    rng = np.random.default_rng(1)
    mus = np.array([-1.0, 0.5, 1.5])
    train_prior = np.array([.8, .05, .15])
    new_prior = np.array([.6, .25, .15])
    y = rng.choice(3, 20000, p=new_prior)
    x = rng.normal(mus[y], 1.0)
    lik = np.exp(-0.5 * (x[:, None] - mus[None, :]) ** 2)
    P_train = lik * train_prior
    P_train /= P_train.sum(1, keepdims=True)
    est, _, _ = C.em_priors(P_train, train_prior)
    np.testing.assert_allclose(est, new_prior, atol=0.03)


def test_em_nunca_elimina_uma_classe():
    P = np.tile([0.5, 0.0, 0.5], (100, 1))
    est, _, _ = C.em_priors(P, np.array([.5, .1, .4]))
    assert est.min() > 9e-4          # mínimo de ~0,1% (após normalizar)


def test_equidade_e_ks():
    rng = np.random.default_rng(2)
    n = 4000
    pred = pd.DataFrame({"id": np.arange(n),
                         "real": rng.choice(3, n, p=[.7, .1, .2])})
    p = rng.dirichlet([1, 1, 1], n)
    for c in range(3):
        pred[f"p_{c}"] = p[:, c]
    pred["previsto"] = p.argmax(1)
    meta = pd.DataFrame({"id": np.arange(n),
                         "addr_state": rng.choice(["CA", "NY", "TX"], n),
                         "home_ownership": rng.choice(["RENT", "OWN", "X"], n,
                                                      p=[.6, .39, .01])})
    t = C.fairness_classification({"m": pred}, meta, "habitacao")
    assert set(t["habitacao"]) == {"RENT", "OWN", "Outro"}
    assert t["sensibilidade"].between(0, 1).all()
    assert (t["sens_ic_inf"] <= t["sensibilidade"]).all()
    assert C.ks_stat([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1)
