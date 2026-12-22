import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lendingclub.models.torch_mlp import (TorchMLPClassifier,  # noqa: E402
                                          TorchMLPRegressor)

KW = dict(hidden=(32, 16), max_epochs=40, patience=5, batch_size=128,
          device="cpu", lr=3e-3)


def test_regressor_aprende_uma_funcao_simples():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 5)).astype(np.float32)
    y = 10 + 3 * X[:, 0] - 2 * X[:, 1] ** 2 + rng.normal(scale=0.1, size=3000)
    m = TorchMLPRegressor(**KW).fit(X, y)
    rmse = np.sqrt(np.mean((m.predict(X) - y) ** 2))
    assert rmse < 0.6 * y.std()
    assert m.best_epoch_ <= m.n_epochs_ == len(m.history_["val_loss"])


def test_classificador_probabilidades_e_pesos():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3000, 4)).astype(np.float32)
    y = np.select([X[:, 0] > 1.3, X[:, 1] > 0.5], [2, 1], 0)
    m = TorchMLPClassifier(class_weight="balanced", **KW).fit(X, y)
    p = m.predict_proba(X)
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
    assert list(m.classes_) == [0, 1, 2]
    assert (m.predict(X) == y).mean() > 0.85


def test_reprodutivel_e_gravavel():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(800, 3)).astype(np.float32)
    y = X[:, 0] * 2
    a = TorchMLPRegressor(**KW).fit(X, y).predict(X)
    m = TorchMLPRegressor(**KW).fit(X, y)
    np.testing.assert_allclose(a, m.predict(X), rtol=1e-4, atol=1e-4)
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_allclose(m.predict(X), m2.predict(X), atol=1e-5)
