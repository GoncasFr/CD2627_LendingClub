"""Rede neuronal (perceptrão multicamada) em PyTorch, com interface scikit-learn.

Arquitetura (por defeito 256-128-64):

    entrada -> [Linear -> BatchNorm -> ReLU -> Dropout] x camadas -> saída

  Linear       combinação linear das entradas (os pesos aprendidos)
  BatchNorm    normaliza as ativações de cada mini-lote: treino mais estável
  ReLU         não-linearidade max(0, x)
  Dropout      desliga ao acaso uma fração dos neurónios em cada passo do
               treino; obriga a rede a não depender de poucos neurónios
               (regularização)

Treino:
  - otimizador AdamW (Adam com decaimento de pesos, outra regularização);
  - mini-lotes, função de perda MSE (regressão) ou entropia cruzada
    (classificação, com pesos de classe opcionais para a classe rara);
  - paragem antecipada (early stopping): os últimos `val_fraction` das
    linhas de treino — as mais RECENTES, porque os dados vêm ordenados
    por data — servem para decidir quando parar; guardam-se os pesos da
    melhor época, não os da última;
  - na regressão o alvo é padronizado (média 0, desvio 1) durante o treino
    e convertido de volta na previsão.

Os dados vão todos para a placa gráfica (GPU) de uma vez, se houver uma:
1,7 milhões × 130 colunas em float32 são ~0,9 GB, que cabem nos 12 GB da
RTX 5070. Sem GPU, corre no processador (mais lento, mas igual).

`history_` guarda a perda de treino e de validação por época, para a figura
das curvas de aprendizagem.
"""

from __future__ import annotations

import copy
import io
from typing import Optional, Sequence

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

try:
    import torch
    from torch import nn
except ImportError:                     # o resto do projeto funciona sem torch
    torch = None
    nn = None


def torch_available() -> bool:
    return torch is not None


def _device(name: str):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _build_net(n_in: int, hidden: Sequence[int], n_out: int, dropout: float):
    layers, prev = [], n_in
    for width in hidden:
        layers += [nn.Linear(prev, width), nn.BatchNorm1d(width), nn.ReLU(),
                   nn.Dropout(dropout)]
        prev = width
    layers.append(nn.Linear(prev, n_out))
    return nn.Sequential(*layers)


class _TorchMLPBase(BaseEstimator):
    def __init__(self, hidden: Sequence[int] = (256, 128, 64),
                 dropout: float = 0.2, lr: float = 1e-3,
                 weight_decay: float = 1e-4, batch_size: int = 1024,
                 max_epochs: int = 60, patience: int = 6,
                 val_fraction: float = 0.1, device: str = "auto",
                 random_state: int = 42, verbose: bool = False):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.device = device
        self.random_state = random_state
        self.verbose = verbose

    # -- subclasses definem ------------------------------------------------
    def _n_out(self) -> int: ...
    def _loss(self): ...
    def _prepare_y(self, y): ...

    # -- treino ------------------------------------------------------------
    def fit(self, X, y):
        if torch is None:
            raise ImportError("PyTorch não está instalado (ver README).")
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        dev = _device(self.device)
        self.device_ = str(dev)
        X = np.asarray(X, dtype=np.float32)
        y_t = self._prepare_y(y)
        self.n_features_in_ = X.shape[1]

        n_val = int(len(X) * self.val_fraction)
        if n_val < 1:
            raise ValueError("Poucas linhas para a validação interna.")
        Xt = torch.from_numpy(X).to(dev)
        yt = torch.from_numpy(y_t).to(dev)
        X_fit, y_fit = Xt[:-n_val], yt[:-n_val]
        X_val, y_val = Xt[-n_val:], yt[-n_val:]

        self.net_ = _build_net(X.shape[1], self.hidden, self._n_out(),
                               self.dropout).to(dev)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        loss_fn = self._loss().to(dev)
        gen = torch.Generator(device=dev).manual_seed(self.random_state)

        best, best_state, bad = np.inf, None, 0
        self.history_ = {"train_loss": [], "val_loss": []}
        for epoch in range(self.max_epochs):
            self.net_.train()
            order = torch.randperm(len(X_fit), device=dev, generator=gen)
            total, n_seen = 0.0, 0
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                if len(idx) < 2:              # BatchNorm precisa de ≥ 2 linhas
                    continue
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(self.net_(X_fit[idx]), y_fit[idx])
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
                n_seen += len(idx)
            val_loss = self._eval_loss(X_val, y_val, loss_fn)
            self.history_["train_loss"].append(total / max(n_seen, 1))
            self.history_["val_loss"].append(val_loss)
            if self.verbose:
                print(f"    época {epoch + 1}: treino {total / n_seen:.4f} "
                      f"| validação {val_loss:.4f}", flush=True)
            if val_loss < best - 1e-5:
                best, bad = val_loss, 0
                best_state = copy.deepcopy(self.net_.state_dict())
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.best_epoch_ = int(np.argmin(self.history_["val_loss"])) + 1
        self.n_epochs_ = len(self.history_["val_loss"])
        self.net_.eval()
        return self

    @torch.no_grad() if torch is not None else (lambda f: f)
    def _eval_loss(self, X, y, loss_fn) -> float:
        self.net_.eval()
        total = 0.0
        for start in range(0, len(X), 8192):
            out = self.net_(X[start:start + 8192])
            total += loss_fn(out, y[start:start + 8192]).item() * len(out)
        return total / len(X)

    @torch.no_grad() if torch is not None else (lambda f: f)
    def _forward(self, X) -> np.ndarray:
        dev = next(self.net_.parameters()).device
        self.net_.eval()
        X = torch.from_numpy(np.array(X, dtype=np.float32))  # cópia gravável
        outs = [self.net_(X[s:s + 8192].to(dev)).float().cpu()
                for s in range(0, len(X), 8192)]
        return torch.cat(outs).numpy()

    # -- gravação: os pesos passam para CPU, para abrir sem GPU ---------------
    def __getstate__(self):
        state = self.__dict__.copy()
        if "net_" in state:
            buf = io.BytesIO()
            torch.save(self.net_.to("cpu").state_dict(), buf)
            state["net_"] = buf.getvalue()
        return state

    def __setstate__(self, state):
        net_bytes = state.get("net_")
        self.__dict__.update(state)
        if isinstance(net_bytes, (bytes, bytearray)):
            self.net_ = _build_net(self.n_features_in_, self.hidden,
                                   self._n_out(), self.dropout)
            self.net_.load_state_dict(torch.load(io.BytesIO(net_bytes)))
            self.net_.eval()


class TorchMLPRegressor(RegressorMixin, _TorchMLPBase):
    """MLP para regressão (perda MSE sobre o alvo padronizado)."""

    def _n_out(self) -> int:
        return 1

    def _loss(self):
        return nn.MSELoss()

    def _prepare_y(self, y):
        y = np.asarray(y, dtype=np.float64)
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std() or 1.0)
        return ((y - self.y_mean_) / self.y_std_).astype(np.float32)[:, None]

    def predict(self, X):
        return self._forward(X)[:, 0] * self.y_std_ + self.y_mean_


class TorchMLPClassifier(ClassifierMixin, _TorchMLPBase):
    """MLP para classificação (entropia cruzada, pesos de classe opcionais)."""

    def __init__(self, hidden: Sequence[int] = (256, 128, 64),
                 dropout: float = 0.2, lr: float = 1e-3,
                 weight_decay: float = 1e-4, batch_size: int = 1024,
                 max_epochs: int = 60, patience: int = 6,
                 val_fraction: float = 0.1, device: str = "auto",
                 random_state: int = 42, verbose: bool = False,
                 class_weight: Optional[str] = None):
        super().__init__(hidden, dropout, lr, weight_decay, batch_size,
                         max_epochs, patience, val_fraction, device,
                         random_state, verbose)
        self.class_weight = class_weight

    def _n_out(self) -> int:
        return len(self.classes_)

    def _loss(self):
        w = None
        if self.class_weight == "balanced":
            w = torch.tensor(self.class_weights_, dtype=torch.float32)
        elif self.class_weight is not None:
            raise ValueError("class_weight deve ser None ou 'balanced'")
        return nn.CrossEntropyLoss(weight=w)

    def _prepare_y(self, y):
        y = np.asarray(y)
        self.classes_, codes = np.unique(y, return_inverse=True)
        counts = np.bincount(codes, minlength=len(self.classes_))
        self.class_weights_ = len(y) / (len(self.classes_) * counts)
        return codes.astype(np.int64)

    def predict_proba(self, X):
        logits = torch.from_numpy(self._forward(X))
        return torch.softmax(logits, dim=1).numpy().astype(np.float64)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
