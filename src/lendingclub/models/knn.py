"""k-Nearest Neighbours implementado de raiz com NumPy (requisito da Fase 4).

O enunciado exige: implementação própria com arrays NumPy e uma estrutura de
dados adequada, aplicada à regressão e à classificação, sem usar o kNN de
bibliotecas. Este módulo tem:

Estruturas de pesquisa de vizinhos (ambas devolvem distâncias e índices):

  BlockedBruteForce
      Calcula as distâncias a TODOS os pontos de referência, por blocos de
      consultas, com a identidade ||q - x||² = ||q||² + ||x||² - 2 q·x.
      O produto q·x é uma multiplicação de matrizes (BLAS, muito rápida) e
      `np.argpartition` escolhe os k menores em O(n) sem ordenar tudo.
      Custo O(n_consultas × n_referência × d), mas totalmente vetorizado.
      Os blocos limitam a memória: bloco × n_referência × 4 bytes.

  KDTree
      Árvore k-dimensional guardada em arrays (sem objetos por nó). Cada nó
      divide os pontos pela mediana da dimensão com maior amplitude. A
      pesquisa desce até à folha do ponto e só visita outros ramos se a
      distância ao hiperplano de corte for menor do que o k-ésimo vizinho
      já encontrado. Muito eficiente em dimensão baixa; em dimensão alta
      (> ~10–15) quase todos os ramos têm de ser visitados ("maldição da
      dimensionalidade") e perde para a pesquisa por blocos — comparamos
      as duas na Parte 2.

Estimadores (interface scikit-learn, podem entrar num Pipeline):

  KNNRegressor    previsão = média (ou média ponderada por 1/distância)
  KNNClassifier   probabilidades = voto (ou voto ponderado) por classe

Conjunto de referência: o kNN não "aprende" — guarda os pontos de treino e
compara cada consulta com todos eles. Com 1,7 milhões de pontos isso é
lento, por isso `max_reference` guarda só uma amostra aleatória (fixa pela
semente) de, por exemplo, 200 mil pontos.

Pesos de classe (só no classificador): com class_weight="balanced" o voto
de cada vizinho é multiplicado por n / (n_classes × n_c). Sem isto, a
classe At risk (~1% do treino) quase nunca ganharia uma votação.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Estruturas de pesquisa
# ---------------------------------------------------------------------------

class BlockedBruteForce:
    """Pesquisa exata dos k vizinhos por blocos vetorizados."""

    def __init__(self, block_size: int = 256, dtype=np.float32):
        self.block_size = block_size
        self.dtype = dtype

    def fit(self, X: np.ndarray) -> "BlockedBruteForce":
        self.X_ = np.ascontiguousarray(X, dtype=self.dtype)
        self.sq_norms_ = np.einsum("ij,ij->i", self.X_, self.X_)
        return self

    def query(self, Q: np.ndarray, k: int):
        Q = np.ascontiguousarray(Q, dtype=self.dtype)
        n_ref = self.X_.shape[0]
        k = min(k, n_ref)
        dist = np.empty((len(Q), k), dtype=np.float64)
        idx = np.empty((len(Q), k), dtype=np.int64)
        for start in range(0, len(Q), self.block_size):
            q = Q[start:start + self.block_size]
            q_sq = np.einsum("ij,ij->i", q, q)
            d2 = q_sq[:, None] + self.sq_norms_[None, :] - 2.0 * (q @ self.X_.T)
            np.maximum(d2, 0, out=d2)          # erros de arredondamento < 0
            if k < n_ref:
                part = np.argpartition(d2, k - 1, axis=1)[:, :k]
            else:
                part = np.tile(np.arange(n_ref), (len(q), 1))
            part_d = np.take_along_axis(d2, part, axis=1)
            order = np.argsort(part_d, axis=1)
            idx[start:start + len(q)] = np.take_along_axis(part, order, axis=1)
            dist[start:start + len(q)] = np.sqrt(
                np.take_along_axis(part_d, order, axis=1))
        return dist, idx


class KDTree:
    """Árvore k-d em arrays NumPy, com pesquisa exata dos k vizinhos.

    Arrays por nó (o nó i ocupa a posição i):
        start, end    intervalo de pontos do nó em `self.order_`
        split_dim     dimensão de corte (-1 numa folha)
        split_val     valor de corte (mediana)
        left, right   índices dos filhos (-1 numa folha)
    """

    def __init__(self, leaf_size: int = 40):
        self.leaf_size = leaf_size

    def fit(self, X: np.ndarray) -> "KDTree":
        self.X_ = np.ascontiguousarray(X, dtype=np.float64)
        n = len(self.X_)
        self.order_ = np.arange(n)
        cap = 2 * max(1, n // max(1, self.leaf_size)) * 2 + 1
        self.start_ = np.zeros(cap, np.int64)
        self.end_ = np.zeros(cap, np.int64)
        self.split_dim_ = np.full(cap, -1, np.int64)
        self.split_val_ = np.zeros(cap, np.float64)
        self.left_ = np.full(cap, -1, np.int64)
        self.right_ = np.full(cap, -1, np.int64)
        self.n_nodes_ = 0

        stack = [(self._new_node(0, n))]
        while stack:
            node = stack.pop()
            s, e = self.start_[node], self.end_[node]
            if e - s <= self.leaf_size:
                continue
            pts = self.X_[self.order_[s:e]]
            spread = pts.max(axis=0) - pts.min(axis=0)
            dim = int(np.argmax(spread))
            if spread[dim] == 0:               # pontos todos iguais: folha
                continue
            mid = (e - s) // 2
            part = np.argpartition(pts[:, dim], mid)
            self.order_[s:e] = self.order_[s:e][part]
            self.split_dim_[node] = dim
            self.split_val_[node] = self.X_[self.order_[s + mid], dim]
            self.left_[node] = self._new_node(s, s + mid)
            self.right_[node] = self._new_node(s + mid, e)
            stack.extend([self.left_[node], self.right_[node]])
        return self

    def _new_node(self, s: int, e: int) -> int:
        i = self.n_nodes_
        if i >= len(self.start_):              # aumenta a capacidade
            grow = len(self.start_)
            for name, fill in (("start_", 0), ("end_", 0), ("split_dim_", -1),
                               ("split_val_", 0.0), ("left_", -1),
                               ("right_", -1)):
                arr = getattr(self, name)
                setattr(self, name, np.concatenate(
                    [arr, np.full(grow, fill, arr.dtype)]))
        self.start_[i], self.end_[i] = s, e
        self.n_nodes_ += 1
        return i

    def _query_one(self, q: np.ndarray, k: int):
        best_d = np.full(k, np.inf)
        best_i = np.full(k, -1, np.int64)
        stack = [(0, 0.0)]                     # (nó, distância mínima ao nó)
        while stack:
            node, bound = stack.pop()
            if bound >= best_d[-1]:
                continue                       # poda: não pode melhorar
            dim = self.split_dim_[node]
            if dim < 0:                        # folha: distâncias exatas
                ids = self.order_[self.start_[node]:self.end_[node]]
                d = np.sqrt(((self.X_[ids] - q) ** 2).sum(axis=1))
                cand_d = np.concatenate([best_d, d])
                cand_i = np.concatenate([best_i, ids])
                top = np.argsort(cand_d, kind="stable")[:k]
                best_d, best_i = cand_d[top], cand_i[top]
                continue
            diff = q[dim] - self.split_val_[node]
            near, far = ((self.left_[node], self.right_[node]) if diff < 0
                         else (self.right_[node], self.left_[node]))
            # o ramo mais distante vai primeiro para a pilha (sai depois)
            stack.append((far, max(bound, abs(diff))))
            stack.append((near, bound))
        return best_d, best_i

    def query(self, Q: np.ndarray, k: int):
        Q = np.asarray(Q, dtype=np.float64)
        k = min(k, len(self.X_))
        dist = np.empty((len(Q), k))
        idx = np.empty((len(Q), k), np.int64)
        for i, q in enumerate(Q):
            dist[i], idx[i] = self._query_one(q, k)
        return dist, idx


# ---------------------------------------------------------------------------
# Estimadores
# ---------------------------------------------------------------------------

class _KNNBase(BaseEstimator):
    def __init__(self, n_neighbors: int = 15, weights: str = "uniform",
                 algorithm: str = "brute", block_size: int = 256,
                 leaf_size: int = 40, max_reference=None,
                 random_state: int = 42):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.algorithm = algorithm
        self.block_size = block_size
        self.leaf_size = leaf_size
        self.max_reference = max_reference
        self.random_state = random_state

    def _reference(self, X, y):
        """Amostra de referência (todas as linhas se max_reference=None)."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if self.max_reference is not None and len(X) > self.max_reference:
            rng = np.random.default_rng(self.random_state)
            keep = np.sort(rng.choice(len(X), self.max_reference,
                                      replace=False))
            X, y = X[keep], y[keep]
        return X, y

    def _fit_index(self, X):
        if self.weights not in ("uniform", "distance"):
            raise ValueError("weights deve ser 'uniform' ou 'distance'")
        if self.algorithm == "brute":
            self.index_ = BlockedBruteForce(self.block_size).fit(X)
        elif self.algorithm == "kd_tree":
            self.index_ = KDTree(self.leaf_size).fit(X)
        else:
            raise ValueError("algorithm deve ser 'brute' ou 'kd_tree'")
        self.n_features_in_ = X.shape[1]
        return X

    def _neighbours(self, X):
        dist, idx = self.index_.query(np.asarray(X, dtype=np.float64),
                                      self.n_neighbors)
        if self.weights == "uniform":
            w = np.ones_like(dist)
        else:
            w = 1.0 / (dist + _EPS)
            exact = dist < _EPS                # ponto igual a um vizinho:
            rows = exact.any(axis=1)           # só os vizinhos idênticos votam
            w[rows] = exact[rows].astype(float)
        return w, idx


class KNNRegressor(RegressorMixin, _KNNBase):
    """kNN para regressão: média (ponderada) dos alvos dos k vizinhos."""

    def fit(self, X, y):
        X, y = self._reference(X, y)
        self._fit_index(X)
        self.y_ = y.astype(np.float64)
        return self

    def predict(self, X):
        w, idx = self._neighbours(X)
        return (w * self.y_[idx]).sum(axis=1) / w.sum(axis=1)


class KNNClassifier(ClassifierMixin, _KNNBase):
    """kNN para classificação: voto (ponderado) dos k vizinhos."""

    def __init__(self, n_neighbors: int = 15, weights: str = "uniform",
                 algorithm: str = "brute", block_size: int = 256,
                 leaf_size: int = 40, max_reference=None,
                 random_state: int = 42, class_weight=None):
        super().__init__(n_neighbors, weights, algorithm, block_size,
                         leaf_size, max_reference, random_state)
        self.class_weight = class_weight

    def fit(self, X, y):
        X, y = self._reference(X, y)
        self._fit_index(X)
        self.classes_, self.y_codes_ = np.unique(y, return_inverse=True)
        counts = np.bincount(self.y_codes_, minlength=len(self.classes_))
        if self.class_weight is None:
            self.class_weights_ = np.ones(len(self.classes_))
        elif self.class_weight == "balanced":
            self.class_weights_ = len(y) / (len(self.classes_) * counts)
        else:
            raise ValueError("class_weight deve ser None ou 'balanced'")
        return self

    def predict_proba(self, X):
        w, idx = self._neighbours(X)
        codes = self.y_codes_[idx]
        proba = np.zeros((len(codes), len(self.classes_)))
        for c in range(len(self.classes_)):
            proba[:, c] = (w * (codes == c)).sum(axis=1) \
                * self.class_weights_[c]
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
