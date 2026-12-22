import matplotlib
import numpy as np
import pandas as pd

from lendingclub.eda import EDAPlotter, FigureSaver, wilson_ci

from conftest import make_model_frame


def _clf_frame():
    df = make_model_frame(1500, seed=3)
    rng = np.random.default_rng(3)
    df["target_class"] = rng.choice([0, 1, 2], len(df), p=[0.78, 0.02, 0.2])
    return df


def test_wilson_dentro_de_0_e_1():
    lo, hi = wilson_ci(np.array([0, 5, 100]), np.array([100, 100, 100]))
    assert (lo >= 0).all() and (hi <= 1).all() and (lo <= hi).all()


def test_amostra_estratificada_mantem_proporcoes():
    df = _clf_frame()
    s = EDAPlotter(sample_size=500).sample(df, stratify="target_class")
    p_full = df["target_class"].value_counts(normalize=True).sort_index()
    p_s = s["target_class"].value_counts(normalize=True).sort_index()
    assert np.allclose(p_full, p_s, atol=0.02)


def test_figuras_geram_ficheiros(tmp_path):
    df = _clf_frame()
    eda = EDAPlotter(sample_size=1000)
    saver = FigureSaver(tmp_path)
    for name, (fig, table) in {
        "b3": eda.fig_b3_class_balance(df),
        "c3": eda.fig_c3_default_by_category(df.assign(
            purpose=df["purpose"].astype(str))),
        "c4": eda.fig_c4_class_conditional(df),
    }.items():
        saver.save(fig, name)
        assert (tmp_path / f"{name}.png").exists()
        assert (tmp_path / f"{name}.pdf").exists()
        assert len(table) > 0
