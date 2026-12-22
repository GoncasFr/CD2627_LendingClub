from lendingclub import sensitivity as S


def test_ordem_e_codigos_das_experiencias():
    assert [c for c, _, _ in S.EXPERIMENTS] == ["A", "B", "F", "G", "C",
                                                "D", "E", "H"]


def test_piloto_e_pequeno():
    p, full = S.Settings.pilot(), S.Settings()
    assert p.max_rows and full.max_rows is None
    assert len(p.seeds) < len(full.seeds)
    assert max(p.knn_refs) < min(full.knn_refs)


def test_make_aplica_a_semente():
    m = S.make("regression", "hgb", {"learning_rate": 0.1}, seed=7)
    assert m.get_params()["random_state"] == 7
    # no kNN (pipeline) a semente não se aplica e não dá erro
    k = S.make("regression", "knn", {"n_components": 5, "n_neighbors": 3,
                                     "weights": "uniform"}, seed=7)
    assert k.named_steps["knn"].n_neighbors == 3
