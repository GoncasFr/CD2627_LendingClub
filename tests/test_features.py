import numpy as np
import pandas as pd
import pytest

from lendingclub.features import (CATALOG, FeatureEngineer, catalog_frame,
                                  feature_names)


def test_numero_minimo_de_features():
    assert len(feature_names("regressao")) >= 10
    assert len(feature_names("classificacao")) >= 10


def test_regressao_nao_usa_installment():
    # o enunciado proíbe rácios derivados de installment na regressão
    for spec in CATALOG:
        if spec.regressao:
            assert "installment" not in spec.sources
    assert "dti_post_loan" not in feature_names("regressao")


def test_catalogo_completo():
    t = catalog_frame()
    assert t[["colunas_origem", "formula", "razao",
              "tratamento_omissos"]].notna().all().all()


def test_pedidos_individuais_nunca_ficam_com_zero(model_frame):
    out = FeatureEngineer("regressao").fit_transform(model_frame)
    ind = out["is_joint"] == 0
    pd.testing.assert_series_equal(out.loc[ind, "annual_inc_joint"],
                                   out.loc[ind, "annual_inc"],
                                   check_names=False)
    assert (out.loc[ind, "annual_inc_joint"] != 0).all()


def test_idade_do_credito_so_na_classificacao(model_frame):
    # na regressão seria só mo_sin_old_rev_tl_op / 12 (redundante, D2)
    reg = FeatureEngineer("regressao").fit_transform(model_frame)
    clf = FeatureEngineer("classificacao").fit_transform(model_frame)
    assert "credit_history_years" not in reg.columns
    assert (clf["credit_history_years"].dropna() >= 0).all()


def test_rendimento_livre_nao_e_feature_mas_e_usado(model_frame):
    clf = FeatureEngineer("classificacao").fit_transform(model_frame)
    assert "disposable_income_monthly" not in clf.columns
    assert clf["installment_to_disposable"].notna().any()


def test_numero_exato_de_features():
    assert len(feature_names("regressao")) == 12
    assert len(feature_names("classificacao")) == 15


def test_limites_das_features(model_frame):
    out = FeatureEngineer("classificacao").fit_transform(model_frame)
    for c in ("mortgage_debt_share", "open_to_total_acc_ratio",
              "recent_accounts_share", "installment_to_disposable"):
        v = out[c].dropna()
        assert ((v >= 0) & (v <= 1)).all(), c
    assert set(out["has_emp_title"].unique()) <= {0, 1}


def test_divisao_por_zero_da_omisso():
    from lendingclub.features import safe_div
    out = safe_div(pd.Series([10.0, 10.0, 10.0]), pd.Series([2.0, 0.0, np.nan]))
    assert out.iloc[0] == 5 and out.iloc[1:].isna().all()


def test_grade_desconhecida_da_erro(model_frame):
    model_frame.loc[0, "grade"] = "Z"
    with pytest.raises(ValueError):
        FeatureEngineer("classificacao").fit_transform(model_frame)
