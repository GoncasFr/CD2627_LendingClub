"""Modelos da Fase 4 e respetivos espaços de hiperparâmetros.

Cada modelo é descrito por um ModelSpec:
    name      nome curto (usado nos ficheiros de resultados)
    family    família, para o relatório
    make      função params -> estimador novo
    space     espaço da pesquisa aleatória (listas ou funções rng -> valor)
    folds     "all" = todos os folds da validação temporal;
              "last2" = só os 2 mais recentes (modelos caros)
    n_iter    nº de configurações a experimentar (1 se não há o que afinar)

Escolhas comuns às duas tarefas:
  - baseline "Dummy": prevê a média / a classe mais frequente. Um modelo
    só tem valor se for claramente melhor do que isto;
  - um modelo linear (Ridge / regressão logística), interpretável;
  - uma árvore de decisão, interpretável e base dos dois ensembles;
  - bagging: floresta aleatória (árvores em amostras bootstrap, em
    paralelo, que reduzem a variância);
  - boosting: HistGradientBoosting (árvores em sequência, cada uma
    corrige os erros das anteriores, que reduzem o viés);
  - kNN próprio (NumPy) sobre componentes do PCA (ver D11);
  - rede neuronal (MLP) em PyTorch.

Na classificação, `class_weight` é um hiperparâmetro (None ou "balanced"):
a classe At risk é ~1% do treino mas ~10% do teste (ver D3), e a
pesquisa decide, com o F1 macro, se compensar o desequilíbrio ajuda.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ..config import RANDOM_STATE
from .knn import KNNClassifier, KNNRegressor
from .torch_mlp import TorchMLPClassifier, TorchMLPRegressor

SEED = RANDOM_STATE
KNN_REFERENCE = 200_000          # pontos de referência do kNN


def log_uniform(low: float, high: float) -> Callable:
    """Valor ao acaso em escala logarítmica entre low e high."""
    import numpy as np

    def draw(rng):
        return float(10 ** rng.uniform(np.log10(low), np.log10(high)))
    return draw


@dataclass
class ModelSpec:
    name: str
    family: str
    make: Callable[[dict], object]
    space: Dict[str, object]
    folds: str = "all"
    n_iter: int = 20

    def folds_for(self, cache) -> List[int]:
        return cache.last(2) if self.folds == "last2" else cache.fold_ids


# -- espaços partilhados -----------------------------------------------------

TREE_SPACE = {"max_depth": [6, 8, 10, 12, 15, 20],
              "min_samples_leaf": [20, 50, 100, 200, 500, 1000]}

FOREST_SPACE = {"n_estimators": [100, 200, 300],
                "max_depth": [12, 16, 20, 25],
                "min_samples_leaf": [5, 10, 20, 50],
                "max_features": [0.2, 0.33, 0.5, "sqrt"],
                "max_samples": [0.1, 0.2, 0.3]}

HGB_SPACE = {"learning_rate": log_uniform(0.02, 0.2),
             "max_iter": [200, 400, 800],
             "max_leaf_nodes": [15, 31, 63, 127],
             "min_samples_leaf": [20, 50, 100, 200],
             "l2_regularization": log_uniform(1e-3, 10)}

KNN_SPACE = {"n_components": [10, 20, 30],
             "n_neighbors": [5, 15, 31, 51, 101],
             "weights": ["uniform", "distance"]}

MLP_SPACE = {"hidden": [(128, 64), (256, 128, 64), (512, 256, 128)],
             "dropout": [0.1, 0.2, 0.3],
             "lr": log_uniform(3e-4, 3e-3),
             "weight_decay": log_uniform(1e-5, 1e-3),
             "batch_size": [512, 1024, 2048]}


def _knn(estimator_cls, p: dict, **extra):
    p = dict(p)
    n_comp = p.pop("n_components")
    return Pipeline([
        ("pca", PCA(n_components=n_comp, random_state=SEED)),
        ("knn", estimator_cls(max_reference=KNN_REFERENCE,
                              random_state=SEED, **p, **extra))])


def _hgb(cls, p: dict):
    # paragem antecipada interna: 10% do treino, para não gastar iterações
    return cls(early_stopping=True, validation_fraction=0.1,
               n_iter_no_change=20, random_state=SEED, **p)


# -- regressão ---------------------------------------------------------------

def regression_models() -> List[ModelSpec]:
    return [
        ModelSpec("dummy", "baseline",
                  lambda p: DummyRegressor(**p),
                  {"strategy": ["mean", "median"]}, n_iter=2),
        ModelSpec("ridge", "linear",
                  lambda p: Ridge(**p),
                  {"alpha": log_uniform(1e-3, 1e3)}, n_iter=10),
        ModelSpec("arvore", "árvore de decisão",
                  lambda p: DecisionTreeRegressor(random_state=SEED, **p),
                  TREE_SPACE),
        ModelSpec("floresta", "bagging",
                  lambda p: RandomForestRegressor(random_state=SEED,
                                                  n_jobs=-1, **p),
                  FOREST_SPACE, folds="last2", n_iter=12),
        ModelSpec("hgb", "boosting",
                  lambda p: _hgb(HistGradientBoostingRegressor, p),
                  HGB_SPACE),
        ModelSpec("knn", "kNN próprio (NumPy)",
                  lambda p: _knn(KNNRegressor, p),
                  KNN_SPACE, folds="last2", n_iter=12),
        ModelSpec("mlp", "rede neuronal (PyTorch)",
                  lambda p: TorchMLPRegressor(random_state=SEED, **p),
                  MLP_SPACE, folds="last2", n_iter=12),
    ]


# -- classificação -----------------------------------------------------------

BALANCE = {"class_weight": [None, "balanced"]}


def classification_models() -> List[ModelSpec]:
    return [
        ModelSpec("dummy", "baseline",
                  lambda p: DummyClassifier(random_state=SEED, **p),
                  {"strategy": ["prior", "stratified"]}, n_iter=2),
        ModelSpec("logistica", "linear",
                  lambda p: LogisticRegression(max_iter=2000, **p),
                  {"C": log_uniform(1e-3, 1e2), **BALANCE}, n_iter=10),
        ModelSpec("arvore", "árvore de decisão",
                  lambda p: DecisionTreeClassifier(random_state=SEED, **p),
                  {**TREE_SPACE, **BALANCE}),
        ModelSpec("floresta", "bagging",
                  lambda p: RandomForestClassifier(random_state=SEED,
                                                   n_jobs=-1, **p),
                  {**FOREST_SPACE,
                   "class_weight": [None, "balanced_subsample"]},
                  folds="last2", n_iter=12),
        ModelSpec("hgb", "boosting",
                  lambda p: _hgb(HistGradientBoostingClassifier, p),
                  {**HGB_SPACE, **BALANCE}),
        ModelSpec("knn", "kNN próprio (NumPy)",
                  lambda p: _knn(KNNClassifier, p),
                  {**KNN_SPACE, **BALANCE}, folds="last2", n_iter=12),
        ModelSpec("mlp", "rede neuronal (PyTorch)",
                  lambda p: TorchMLPClassifier(random_state=SEED, **p),
                  {**MLP_SPACE, **BALANCE}, folds="last2", n_iter=12),
    ]


def models_for(task: str) -> List[ModelSpec]:
    """task: 'regression' ou 'classification'."""
    return regression_models() if task == "regression" \
        else classification_models()
