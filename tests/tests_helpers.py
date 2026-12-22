"""Dados sintéticos partilhados pelos testes dos modelos e do clustering."""
import numpy as np

from conftest import make_model_frame


def synthetic_loans(n: int = 1500, seed: int = 0):
    df = make_model_frame(n, seed)
    rng = np.random.default_rng(seed)
    df["id"] = np.arange(n)
    df["target_class"] = rng.choice([0, 1, 2], n, p=[0.75, 0.05, 0.2])
    return df.sort_values("issue_d", kind="stable").reset_index(drop=True)
