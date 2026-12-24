from lendingclub import sensitivity as S


def test_ordem_e_codigos_das_experiencias():
    assert [c for c, _, _ in S.EXPERIMENTS] == ["A", "B", "F", "G", "C",
                                                "D", "E", "H", "I"]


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


def test_marca_suspeitos(tmp_path):
    import pandas as pd
    pd.DataFrame({"key": ["F|r|mlp|1", "F|r|hgb|1", "F|c|hgb|1"],
                  "modelo": ["mlp", "hgb", "hgb"],
                  "rmse": [954311.4, 3.83, None],
                  "f1_macro": [None, None, 0.37],
                  "status": ["ok", "ok", "ok"]}).to_csv(
        tmp_path / "F_sementes.csv", index=False)
    pd.DataFrame({"key": ["E|a", "E|b", "E|c", "E|d"],
                  "model": ["hgb", "hgb", "dummy", "hgb"],
                  "rmse": [5.13, 3.35, 4.87, None],
                  "status": ["ok", "ok", "ok", "erro"]}).to_csv(
        tmp_path / "E_pesquisa_regressao.csv", index=False)
    todo = S.mark_suspects(tmp_path, max_rmse=4.869)
    assert todo == {"F": 1, "E": 2}          # E: 5,13 > Dummy + 1 com erro
    f = pd.read_csv(tmp_path / "F_sementes.csv")
    assert list(f["status"]) == ["suspeito", "ok", "ok"]
    e = pd.read_csv(tmp_path / "E_pesquisa_regressao.csv")
    assert e.loc[e["model"] == "dummy", "status"].item() == "ok"


def test_plausivel():
    assert S.plausible("regressao", {"rmse": 3.8}, baseline=5.15)
    assert not S.plausible("regressao", {"rmse": 5.2}, baseline=5.15)
    assert not S.plausible("regressao", {"rmse": float("nan")}, 5.15)
