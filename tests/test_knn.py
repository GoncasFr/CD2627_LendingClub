"""O kNN próprio é comparado com resultados exatos (força bruta simples) e,
apenas como referência de validação, com o kNN do scikit-learn. O enunciado
proíbe usar o kNN de bibliotecas NO MODELO; usá-lo num teste para confirmar
que a nossa implementação dá os mesmos vizinhos é legítimo."""
import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from lendingclub.models.knn import (BlockedBruteForce, KDTree, KNNClassifier,
                                    KNNRegressor)


def _naive(X, Q, k):
    d = np.sqrt(((Q[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    idx = np.argsort(d, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(d, idx, axis=1), idx


@pytest.mark.parametrize("structure", [BlockedBruteForce(block_size=37),
                                       KDTree(leaf_size=8)])
@pytest.mark.parametrize("dim", [2, 5, 12])
def test_vizinhos_iguais_a_forca_bruta(structure, dim):
    rng = np.random.default_rng(dim)
    X, Q = rng.normal(size=(500, dim)), rng.normal(size=(60, dim))
    d_ref, _ = _naive(X, Q, 7)
    d, idx = structure.fit(X).query(Q, 7)
    np.testing.assert_allclose(d, d_ref, rtol=1e-4, atol=1e-4)
    # os índices devolvidos correspondem às distâncias devolvidas
    recomputed = np.sqrt(((X[idx] - Q[:, None, :]) ** 2).sum(-1))
    np.testing.assert_allclose(recomputed, d, rtol=1e-4, atol=1e-4)


def test_k_maior_que_n_devolve_todos():
    X = np.arange(10, dtype=float).reshape(5, 2)
    d, idx = BlockedBruteForce().fit(X).query(X[:2], 50)
    assert idx.shape == (2, 5)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("algorithm", ["brute", "kd_tree"])
def test_regressor_igual_ao_scikit_learn(weights, algorithm):
    rng = np.random.default_rng(0)
    X, Q = rng.normal(size=(400, 4)), rng.normal(size=(50, 4))
    y = X[:, 0] * 3 + rng.normal(size=400)
    ours = KNNRegressor(9, weights=weights, algorithm=algorithm).fit(X, y)
    ref = KNeighborsRegressor(9, weights=weights, algorithm="brute").fit(X, y)
    np.testing.assert_allclose(ours.predict(Q), ref.predict(Q), rtol=1e-6)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_classificador_igual_ao_scikit_learn(weights):
    rng = np.random.default_rng(1)
    X, Q = rng.normal(size=(600, 3)), rng.normal(size=(80, 3))
    y = np.where(X[:, 0] + X[:, 1] > 0, 2, 0)
    y[rng.random(600) < 0.1] = 1                 # 3 classes, uma rara
    ours = KNNClassifier(11, weights=weights).fit(X, y)
    ref = KNeighborsClassifier(11, weights=weights).fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(Q), ref.predict_proba(Q),
                               atol=1e-4)  # float32 na pesquisa
    assert (ours.predict(Q) == ref.predict(Q)).mean() > 0.97
    assert list(ours.classes_) == [0, 1, 2]


def test_ponto_identico_com_pesos_por_distancia():
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    y = np.array([10.0, 20.0, 30.0])
    m = KNNRegressor(3, weights="distance").fit(X, y)
    assert m.predict(np.array([[1.0, 1.0]]))[0] == pytest.approx(20.0)


def test_funciona_num_pipeline_scikit_learn():
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 10))
    y = (X[:, 0] > 0).astype(int)
    pipe = make_pipeline(PCA(4), KNNClassifier(5)).fit(X, y)
    assert pipe.predict_proba(X[:5]).shape == (5, 2)


def test_conjunto_de_referencia_limitado():
    rng = np.random.default_rng(3)
    X, y = rng.normal(size=(1000, 3)), rng.normal(size=1000)
    m = KNNRegressor(5, max_reference=200).fit(X, y)
    assert len(m.y_) == 200
    m2 = KNNRegressor(5, max_reference=200).fit(X, y)    # mesma semente
    np.testing.assert_array_equal(m.y_, m2.y_)


def test_pesos_de_classe_ajudam_a_classe_rara():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(2000, 2))
    y = (X[:, 0] > 1.6).astype(int)                      # ~5% de 1
    plain = KNNClassifier(31).fit(X, y)
    bal = KNNClassifier(31, class_weight="balanced").fit(X, y)
    Q = X[y == 1]
    assert (bal.predict(Q) == 1).mean() > (plain.predict(Q) == 1).mean()
    np.testing.assert_allclose(bal.predict_proba(Q).sum(1), 1)
