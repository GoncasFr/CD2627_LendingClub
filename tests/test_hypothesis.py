import numpy as np
import pandas as pd
import pytest

from lendingclub.hypothesis import HypothesisTester, magnitude


@pytest.fixture
def tester():
    return HypothesisTester(sample_size=20_000, n_boot=100, random_state=0)


def test_mann_whitney_deteta_diferenca_conhecida(tester):
    rng = np.random.default_rng(1)
    a, b = rng.normal(1, 1, 5000), rng.normal(0, 1, 5000)
    r = tester.mann_whitney("T", "q", "h0", "h1", a, b, ("a", "b"))
    # r teórico para deslocamento de 1 desvio-padrão ≈ 0,52
    assert 0.45 < r.effect < 0.60
    assert r.ci_low < r.effect < r.ci_high
    assert r.p_value < 1e-10


def test_mann_whitney_sem_diferenca(tester):
    rng = np.random.default_rng(3)
    r = tester.mann_whitney("T", "q", "h0", "h1", rng.normal(size=4000),
                            rng.normal(size=4000), ("a", "b"), "two-sided")
    assert r.ci_low < 0 < r.ci_high       # o IC contém o zero
    assert r.p_value > 0.05               # e o p-value concorda com o IC


def test_welch_d_de_cohen(tester):
    rng = np.random.default_rng(3)
    r = tester.welch_t("T", "q", "h0", "h1", rng.normal(0.8, 1, 4000),
                       rng.normal(0, 2, 4000), ("a", "b"))
    # d com desvio agregado sqrt((1+4)/2) ≈ 1,58 -> 0,8/1,58 ≈ 0,51
    assert 0.42 < r.effect < 0.60


def test_chi2_independencia_v_proximo_de_zero(tester):
    rng = np.random.default_rng(4)
    x = pd.Series(rng.choice(list("abc"), 6000))
    y = pd.Series(rng.choice(["s", "n"], 6000))
    r = tester.chi2("T", "q", "h0", "h1", x, y)
    assert r.effect < 0.05
    assert r.extra.shape == (3, 2)        # resíduos padronizados


def test_holm_nunca_diminui_p_values(tester):
    rng = np.random.default_rng(5)
    for k in range(3):
        tester.mann_whitney(f"T{k}", "q", "h0", "h1", rng.normal(0.05 * k, 1, 2000),
                            rng.normal(0, 1, 2000), ("a", "b"))
    tester.apply_holm()
    for r in tester.results:
        assert r.p_holm >= r.p_value
    assert len(tester.to_frame()) == 3


def test_rotulos_de_magnitude():
    assert magnitude("r rank-biserial", 0.05) == "desprezável"
    assert magnitude("d de Cohen", 0.6) == "médio"
    assert magnitude("V de Cramér", 0.6) == "grande"
