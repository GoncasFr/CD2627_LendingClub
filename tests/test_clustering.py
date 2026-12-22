import numpy as np
import pandas as pd

from lendingclub.clustering import (BORROWER_FEATURES, BorrowerClustering,
                                    StateClustering)
from tests_helpers import synthetic_loans


def test_mutuarios_ponta_a_ponta():
    sample = synthetic_loans(1500)
    bc = BorrowerClustering(k_range=range(2, 4), n_init=2)
    res = bc.prepare(sample)
    assert res.Z.shape == (1500, len(BORROWER_FEATURES))
    sel = bc.select_k(res)
    assert set(sel["algoritmo"]) == {"kmeans", "gmm_full", "gmm_diag"}
    lab = bc.fit(res, 3)
    sizes = np.bincount(lab)[1:]
    assert sizes[0] == sizes.max()                 # grupo 1 é o maior
    assert bc.stability(res, n_boot=3)["ari"].between(-1, 1).all()
    outcome = sample.set_index("id")["target_class"].iloc[:800]
    prof = bc.profile(res, outcome)
    assert prof["n"].sum() == 1500
    assert prof["n_com_desfecho"].sum() == 800
    bc.fig_selection(sel)
    bc.fig_profile(res)


def test_estados_dois_grupos_evidentes():
    rng = np.random.default_rng(0)
    idx = [f"S{i:02d}" for i in range(20)]
    high = np.arange(20) < 10
    states = pd.DataFrame({
        "n_aceites": rng.integers(2000, 50000, 20),
        "taxa_aprovacao_pct": np.where(high, 10, 5) + rng.normal(0, .2, 20),
        "taxa_default_pct": np.where(high, 12, 20) + rng.normal(0, .2, 20),
        "montante_medio_aceites": 15000 + rng.normal(0, 50, 20),
        "montante_medio_rejeitados": 12000 + rng.normal(0, 50, 20),
    }, index=idx)
    states.loc["S00", "n_aceites"] = 10                    # excluído
    sc = StateClustering(min_loans=1000, k_range=range(2, 4))
    res = sc.prepare(states)
    assert list(res.excluded.index) == ["S00"]
    sel = sc.select_k(res)
    assert sel.set_index("k").loc[2, "ari_kmeans_vs_ward"] == 1.0
    g = sc.fit(res, 2)
    # grupo 1 = menor default = estados de aprovação alta
    assert set(g.index[g["grupo_kmeans"] == 1]) == set(idx[1:10])
    assert sc.summary(res)["n_estados"].sum() == 19
    sc.fig_dendrogram(res)
    sc.fig_map(res)
