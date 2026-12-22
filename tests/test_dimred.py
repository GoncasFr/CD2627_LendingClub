import numpy as np
import pandas as pd

from lendingclub.dimred import DimensionalityReducer

from conftest import make_model_frame


def _clf_frame(n=1200):
    df = make_model_frame(n, seed=7)
    rng = np.random.default_rng(7)
    df["target_class"] = rng.choice([0, 1, 2], n, p=[0.75, 0.05, 0.2])
    return df


def test_prepare_so_colunas_numericas_sem_omissos():
    data = DimensionalityReducer(sample_size=800).prepare(_clf_frame())
    assert not data.X.isna().any().any()
    assert not any(c.startswith(("purpose", "missingindicator", "is_joint"))
                   for c in data.X.columns)
    assert set(data.labels.columns) == {"classe", "prazo", "grau",
                                        "historial"}
    assert len(data.X) == len(data.labels)


def test_pca_variancia_acumulada_chega_a_100():
    dr = DimensionalityReducer(sample_size=800)
    data = dr.prepare(_clf_frame())
    fig, table = dr.fig_g1_pca(data)
    assert abs(table["acumulada_pct"].iloc[-1] - 100) < 1e-6
    assert 1 <= table.attrs["k80"] <= table.attrs["k90"]


def test_silhueta_distingue_rotulo_real_de_aleatorio():
    rng = np.random.default_rng(0)
    Z = np.vstack([rng.normal(0, 1, (300, 2)), rng.normal(6, 1, (300, 2))])
    labels = pd.DataFrame({"real": ["a"] * 300 + ["b"] * 300,
                           "aleatorio": rng.choice(["a", "b"], 600)})
    s = DimensionalityReducer().silhouettes(Z, labels)
    assert s["real"] > 0.6 and abs(s["aleatorio"]) < 0.1


def test_silhueta_com_um_so_grupo_da_nan():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(100, 2))
    s = DimensionalityReducer().silhouettes(Z, pd.DataFrame({"x": ["a"] * 100}))
    assert np.isnan(s["x"])
