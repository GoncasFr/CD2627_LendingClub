import numpy as np
import pandas as pd
import pytest

from lendingclub.eligibility import ColumnEligibility
from lendingclub.features import feature_names
from lendingclub.preprocessing import (DROPPED, REPLACED, build_preprocessor,
                                       model_input_columns)

from conftest import make_model_frame

DERIVED = {"is_joint", "term_60", "grade_num", "sub_grade_num",
           "emp_length_years"}


@pytest.mark.parametrize("task", ["regressao", "classificacao"])
def test_todas_as_colunas_elegiveis_tem_destino(task):
    used = set(model_input_columns(task))
    for col in ColumnEligibility().features_for(task):
        assert col in used or col in REPLACED or col in DROPPED, col


@pytest.mark.parametrize("task", ["regressao", "classificacao"])
def test_nenhuma_coluna_nao_elegivel_entra(task):
    elig = set(ColumnEligibility().features_for(task))
    allowed = elig | set(feature_names(task)) | DERIVED
    for col in model_input_columns(task):
        assert col in allowed, col


def test_regressao_sem_colunas_de_preco():
    cols = set(model_input_columns("regressao"))
    for forbidden in ("int_rate", "grade_num", "sub_grade_num", "installment",
                      "verification_status", "dti_post_loan"):
        assert forbidden not in cols


@pytest.mark.parametrize("task", ["regressao", "classificacao"])
def test_pipeline_sem_omissos_e_aprende_so_no_treino(task):
    train = make_model_frame(400, seed=1)
    test = make_model_frame(200, seed=2)
    test["loan_amnt"] = 1e9                       # valor extremo só no teste
    pipe = build_preprocessor(task).fit(train)
    out = pipe.transform(test)
    assert not out.isna().any().any()
    # o clipping usa o limite aprendido no treino: o extremo do teste é
    # cortado, não "esticado" para dentro da escala do teste
    col = "montantes__loan_amnt"
    assert out[col].max() == pytest.approx(
        pipe.transform(train)[col].max(), rel=1e-6)


def test_saida_reprodutivel(model_frame):
    a = build_preprocessor("classificacao").fit_transform(model_frame)
    b = build_preprocessor("classificacao").fit_transform(model_frame)
    pd.testing.assert_frame_equal(a, b)
