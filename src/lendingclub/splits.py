"""Partições temporais: teste final e validação cruzada (decisão D3).

TemporalSplitter
    Divide uma coorte em treino e teste por uma data de calendário
    explícita (nunca pela ordem das linhas no ficheiro).

PeriodExpandingCV
    Validação cruzada que respeita o tempo, dentro do treino. Os dados são
    agrupados em períodos de calendário (semestres, por defeito); cada fold
    treina com TODOS os períodos anteriores e valida no período seguinte:

        fold 1: treino [2013S1 .. 2014S2] -> valida 2015S1
        fold 2: treino [2013S1 .. 2015S1] -> valida 2015S2
        ...

    Registos do mesmo mês ficam sempre no mesmo período (o enunciado pede
    "keep same-month records together"). É compatível com scikit-learn:
    pode ser passado como cv=... a cross_validate ou GridSearchCV.
"""

from __future__ import annotations

from typing import Iterator, Optional, Tuple

import numpy as np
import pandas as pd


class TemporalSplitter:
    """Treino = datas < test_start; teste = datas >= test_start."""

    def __init__(self, date_col: str = "issue_d"):
        self.date_col = date_col

    def split(self, df: pd.DataFrame, test_start: pd.Timestamp
              ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        dates = df[self.date_col]
        train = df.loc[dates < test_start]
        test = df.loc[dates >= test_start]
        if len(train) and len(test):
            assert train[self.date_col].max() < test[self.date_col].min(), \
                "Sobreposição temporal entre treino e teste"
        return train, test


class PeriodExpandingCV:
    """Validação cruzada com janela crescente por períodos de calendário.

    Parâmetros
    ----------
    dates : datas de cada linha, pela MESMA ordem das linhas de X.
    freq : "half" (semestre), "quarter" (trimestre) ou "year".
    min_train_periods : nº mínimo de períodos no primeiro treino.
    """

    _PER_YEAR = {"year": 1, "half": 2, "quarter": 4}

    def __init__(self, dates: pd.Series, freq: str = "half",
                 min_train_periods: int = 4):
        if freq not in self._PER_YEAR:
            raise ValueError(f"freq deve ser um de {list(self._PER_YEAR)}")
        self.dates = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
        self.freq = freq
        self.min_train_periods = min_train_periods
        self._periods = self._period_index(self.dates)
        self._unique = np.sort(np.unique(self._periods))
        if len(self._unique) <= min_train_periods:
            raise ValueError(
                f"Só há {len(self._unique)} períodos; são precisos mais de "
                f"{min_train_periods} para haver pelo menos um fold.")

    def _period_index(self, dates: pd.Series) -> np.ndarray:
        k = self._PER_YEAR[self.freq]
        months_per = 12 // k
        return (dates.dt.year * k
                + (dates.dt.month - 1) // months_per).to_numpy()

    def _label(self, p: int) -> str:
        k = self._PER_YEAR[self.freq]
        year, part = divmod(int(p), k)
        return {"year": f"{year}", "half": f"{year}S{part + 1}",
                "quarter": f"{year}T{part + 1}"}[self.freq]

    # -- interface scikit-learn ------------------------------------------
    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return len(self._unique) - self.min_train_periods

    def split(self, X=None, y=None, groups=None
              ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        if X is not None and len(X) != len(self.dates):
            raise ValueError("X e dates têm tamanhos diferentes")
        for i in range(self.min_train_periods, len(self._unique)):
            val_period = self._unique[i]
            train_idx = np.flatnonzero(self._periods < val_period)
            val_idx = np.flatnonzero(self._periods == val_period)
            yield train_idx, val_idx

    # -- documentação dos folds para o relatório -------------------------
    def describe(self) -> pd.DataFrame:
        rows = []
        for k, (tr, va) in enumerate(self.split(), 1):
            rows.append({
                "fold": k,
                "treino_de": self._label(self._periods[tr].min()),
                "treino_ate": self._label(self._periods[tr].max()),
                "validacao": self._label(self._periods[va][0]),
                "n_treino": len(tr), "n_validacao": len(va),
            })
        return pd.DataFrame(rows)
