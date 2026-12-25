import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from lendingclub import results as R


def test_holm():
    adj = R.holm([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])


def test_f1_macro_rapido_igual_ao_scikit_learn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 2000)
    proba = rng.dirichlet([1, 1, 1], 2000)
    fast = R._fast_metric("classification", "f1_macro")(y, proba)
    assert fast == pytest.approx(f1_score(y, proba.argmax(1),
                                          average="macro"))


def test_grupos_de_variaveis():
    cols = ["montantes__annual_inc", "omissos__missingindicator_annual_inc",
            "nunca__mths_since_last_delinq",
            "nunca__mths_since_last_delinq_never",
            "categorias__verification_status_Verified",
            "categorias__verification_status_joint_Verified",
            "categorias__home_ownership_RENT", "continuas__int_rate",
            "continuas__grade_num", "continuas__sub_grade_num"]
    g = R.feature_groups(cols)
    assert len(g["annual_inc"]) == 2
    assert len(g["mths_since_last_delinq"]) == 2
    assert g["verification_status"] == [cols[4]]
    assert g["verification_status_joint"] == [cols[5]]
    assert len(g[R.PRICE_GROUP]) == 3


def test_escolha_pela_vc_usa_folds_comuns():
    cv = pd.DataFrame({
        "model": ["dummy", "a", "a", "b"], "status": "ok",
        "rmse": [9.0, 3.0, 3.5, 3.2],
        "folds": ["1,2,3", "1,2,3", "1,2,3", "2,3"],
        "rmse_por_fold": ["9,9,9", "1.0,4.0,4.0", "3.5,3.5,3.5", "3.1,3.3"],
        "params": ["{}"] * 4})
    t = R.cv_common_folds(cv, "regression").set_index("modelo")
    # "a" é o melhor nos seus 3 folds (3,0), mas nos folds comuns (2,3)
    # tem 4,0 e "b" tem 3,2: escolhe "b"
    assert t.loc["a", "rmse_vc_folds_comuns"] == pytest.approx(4.0)
    assert bool(t.loc["b", "escolhido_pela_vc"])


def test_comparacoes_emparelhadas():
    rng = np.random.default_rng(1)
    y = rng.normal(size=3000)
    mk = lambda noise: pd.DataFrame({"id": np.arange(3000), "real": y,
                                     "previsto": y + noise})
    preds = {"bom": mk(rng.normal(scale=0.5, size=3000)),
             "mau": mk(rng.normal(scale=1.0, size=3000))}
    c = R.paired_comparisons("regression", preds, "bom", n_boot=100)
    row = c.iloc[0]
    assert row["modelo"] == "mau" and row["diferenca"] > 0
    assert row["significativo_5pct"]


def test_auc_micro_igual_a_definicao_multirrotulo():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 500)
    p = rng.dirichlet(np.ones(3), 500)
    onehot = np.eye(3)[y]
    assert R.auc_micro(y, p) == pytest.approx(
        roc_auc_score(onehot, p, average="micro"))


def test_vc_folds_comuns_tem_media_e_desvio():
    cv = pd.DataFrame({
        "model": ["a", "b"], "status": ["ok", "ok"], "rmse": [2.0, 3.0],
        "mae": [1.0, 2.0], "r2": [0.5, 0.4], "folds": ["1,2,3", "2,3"],
        "rmse_por_fold": ["1,2,3", "2,4"], "params": ["{}", "{}"]})
    out = R.cv_common_folds(cv, "regression").set_index("modelo")
    assert out.loc["a", "rmse_vc_folds_comuns"] == pytest.approx(2.5)
    assert out.loc["a", "rmse_dp_folds_comuns"] == pytest.approx(0.5)
    assert out.loc["a", "rmse_dp_folds_proprios"] == pytest.approx(
        np.std([1, 2, 3]))
    assert out.loc["b", "mae_vc_folds_proprios"] == 2.0


def test_tabela_de_ganhos_por_decil():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 1000)
    s = (y > 0) * 0.5 + rng.uniform(0, 1, 1000)      # pontuação com sinal
    p = pd.DataFrame({"real": y, "p_0": 1 - s / 1.5, "p_1": s / 3, "p_2": s / 3})
    g = R.gains_table({"m": p})
    assert g["n"].sum() == 1000 and len(g) == 10
    assert g["maus_capturados_acum_pct"].iloc[-1] == pytest.approx(100)
    assert g["taxa_maus_pct"].iloc[0] > g["taxa_maus_pct"].iloc[-1]
    bm = R.binary_metrics({"m": p}).iloc[0]
    assert bm["gini"] == pytest.approx(2 * bm["auc_mau"] - 1)
