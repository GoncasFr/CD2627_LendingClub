"""Cada modelo do registo treina e prevê sobre dados já pré-processados
(teste de fumo: apanha nomes de parâmetros errados antes da corrida longa)."""
import numpy as np
import pytest

from lendingclub.evaluation import ParamSampler, aligned_proba
from lendingclub.models import registry
from lendingclub.models.torch_mlp import torch_available
from lendingclub.preprocessing import build_preprocessor
from tests_helpers import synthetic_loans


@pytest.fixture(scope="module")
def data():
    df = synthetic_loans(900)
    out = {}
    for tarefa, target in (("regressao", "int_rate"),
                           ("classificacao", "target_class")):
        X = build_preprocessor(tarefa).fit_transform(df).astype(np.float32)
        out[tarefa] = (X, df[target].to_numpy())
    return out


def _specs(task):
    return [s for s in registry.models_for(task)
            if s.name != "mlp" or torch_available()]


@pytest.mark.parametrize("spec", _specs("regression"), ids=lambda s: s.name)
def test_regressao(spec, data, monkeypatch):
    monkeypatch.setattr(registry, "KNN_REFERENCE", 500)
    X, y = data["regressao"]
    for params in ParamSampler(spec.space, 2, 1):
        if spec.name == "mlp":
            params["max_epochs"] = 3
        pred = spec.make(params).fit(X, y).predict(X)
        assert pred.shape == (len(X),) and np.isfinite(pred).all()


@pytest.mark.parametrize("spec", _specs("classification"),
                         ids=lambda s: s.name)
def test_classificacao(spec, data):
    X, y = data["classificacao"]
    for params in ParamSampler(spec.space, 2, 1):
        if spec.name == "mlp":
            params["max_epochs"] = 3
        p = aligned_proba(spec.make(params).fit(X, y), X, [0, 1, 2])
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
