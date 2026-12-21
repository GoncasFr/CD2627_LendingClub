import pytest

from lendingclub.eligibility import BLOCK_B, LEAKAGE, ColumnEligibility


@pytest.fixture
def elig():
    return ColumnEligibility()


def test_leakage_nunca_e_preditor(elig):
    for task in ("regressao", "classificacao"):
        feats = set(elig.features_for(task))
        assert not feats & set(LEAKAGE)
        assert not feats & set(BLOCK_B)
        assert "loan_status" not in feats


def test_preco_so_na_classificacao(elig):
    for col in ("grade", "sub_grade", "installment", "int_rate"):
        assert not elig.is_allowed(col, "regressao")
        assert elig.is_allowed(col, "classificacao")


def test_verificacao_so_na_classificacao(elig):
    assert not elig.is_allowed("verification_status", "regressao")
    assert elig.is_allowed("verification_status", "classificacao")


def test_geografia_fora_dos_modelos(elig):
    for col in ("addr_state", "zip_code", "emp_title"):
        assert not elig.is_allowed(col, "regressao")
        assert not elig.is_allowed(col, "classificacao")


def test_coluna_desconhecida_da_erro(elig):
    with pytest.raises(ValueError):
        elig.check_covers(["loan_amnt", "coluna_inventada"])
