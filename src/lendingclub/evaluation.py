"""Avaliação comum a todos os modelos da Parte 2 (Fase 4).

Todos os modelos passam exatamente pelo mesmo processo, para que a
comparação seja justa:

  1. Afinação (escolha de hiperparâmetros) numa AMOSTRA do treino,
     estratificada por semestre (e por classe, na classificação), com a
     validação cruzada temporal PeriodExpandingCV. Os semestres mantêm o
     peso relativo que têm no treino completo.
  2. Pesquisa aleatória de configurações (ParamSampler). Cada configuração
     avaliada é escrita logo num CSV (ResultsLog): se a corrida noturna
     parar a meio, volta a correr e salta o que já está feito.
  3. A melhor configuração (critério fixado ANTES de ver o teste:
     RMSE na regressão, F1 macro na classificação) é treinada no treino
     completo e avaliada UMA vez no teste.
  4. No teste, intervalos de confiança a 95% por bootstrap, para saber se
     as diferenças entre modelos são maiores do que o acaso.

Métricas pedidas no enunciado:
  regressão       MAE, RMSE, R²
  classificação   matriz de confusão, precisão/sensibilidade/F1 macro e
                  micro, AUC (um-contra-todos, macro) e exatidão
"""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             mean_absolute_error, mean_squared_error,
                             precision_recall_fscore_support, r2_score,
                             roc_auc_score)

from .config import RANDOM_STATE
from .splits import PeriodExpandingCV

# métrica de seleção e sentido ("min" = menor é melhor)
SELECTION = {"regression": ("rmse", "min"),
             "classification": ("f1_macro", "max")}


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------

def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    return {"mae": mean_absolute_error(y_true, y_pred),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "r2": r2_score(y_true, y_pred)}


def classification_metrics(y_true, proba: np.ndarray,
                           labels: Sequence[int]) -> Dict[str, float]:
    """Métricas a partir das probabilidades (colunas pela ordem de labels).

    A classe prevista é a de maior probabilidade. Inclui as métricas por
    classe (f1_c0, recall_c1, ...) porque a média macro pode esconder
    uma classe rara mal prevista.
    """
    y_true = np.asarray(y_true)
    labels = np.asarray(labels)
    proba = np.asarray(proba, float)
    y_pred = labels[np.argmax(proba, axis=1)]
    out = {"accuracy": accuracy_score(y_true, y_pred)}
    for avg in ("macro", "micro"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=avg, zero_division=0)
        out.update({f"precision_{avg}": p, f"recall_{avg}": r,
                    f"f1_{avg}": f})
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    for i, c in enumerate(labels):
        out.update({f"precision_c{c}": p[i], f"recall_c{c}": r[i],
                    f"f1_c{c}": f[i]})
    out["auc_macro"] = _auc_ovr(y_true, proba, labels)
    onehot = (y_true[:, None] == labels[None, :]).astype(int)
    out["auc_micro"] = (float(roc_auc_score(onehot.ravel(), proba.ravel()))
                        if 0 < onehot.sum() < onehot.size else float("nan"))
    return out


def _auc_ovr(y_true, proba, labels) -> float:
    """AUC um-contra-todos, média macro; NaN se faltar alguma classe."""
    present = np.isin(labels, np.unique(y_true))
    if present.sum() < 2:
        return float("nan")
    aucs = [roc_auc_score(y_true == c, proba[:, i])
            for i, c in enumerate(labels) if present[i]]
    return float(np.mean(aucs))


def confusion_table(y_true, y_pred, labels: Sequence[int],
                    names: Optional[Dict[int, str]] = None,
                    normalize: Optional[str] = None) -> pd.DataFrame:
    """Matriz de confusão com nomes (linhas = real, colunas = previsto).

    normalize="true" divide cada linha pelo seu total (= sensibilidade
    de cada classe na diagonal).
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
    names = names or {c: str(c) for c in labels}
    idx = [names[c] for c in labels]
    return pd.DataFrame(cm, index=pd.Index(idx, name="real"),
                        columns=pd.Index(idx, name="previsto"))


def task_metrics(task: str, y_true, output, labels=None) -> Dict[str, float]:
    if task == "regression":
        return regression_metrics(y_true, output)
    return classification_metrics(y_true, output, labels)


def is_better(task: str, a: float, b: float) -> bool:
    """True se o valor a da métrica de seleção é melhor do que b."""
    _, sense = SELECTION[task]
    return a < b if sense == "min" else a > b


# ---------------------------------------------------------------------------
# Amostra de afinação
# ---------------------------------------------------------------------------

def tuning_sample(df: pd.DataFrame, n: int, date_col: str = "issue_d",
                  stratify: Optional[str] = None,
                  random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Amostra de ~n linhas estratificada por semestre (e por `stratify`).

    Cada estrato contribui na mesma proporção que tem no treino completo,
    por isso a distribuição temporal e a das classes não mudam. A saída
    vem ordenada por data (os índices originais mantêm-se).
    """
    if n >= len(df):
        return df.sort_values(date_col, kind="stable")
    frac = n / len(df)
    dates = df[date_col]
    keys = [dates.dt.year.rename("_ano"),
            ((dates.dt.month - 1) // 6).rename("_sem")]
    if stratify is not None:
        keys.append(df[stratify])
    sample = df.groupby(keys, group_keys=False, observed=True).sample(
        frac=frac, random_state=random_state)
    return sample.sort_values(date_col, kind="stable")


# ---------------------------------------------------------------------------
# Pesquisa aleatória de hiperparâmetros
# ---------------------------------------------------------------------------

class ParamSampler:
    """Gera n configurações distintas, de forma reprodutível.

    space: dicionário parâmetro -> lista de valores, ou função rng -> valor
    (por exemplo lambda rng: 10 ** rng.uniform(-4, -1) para escala log).
    """

    def __init__(self, space: Dict[str, object], n_iter: int,
                 random_state: int = RANDOM_STATE, max_tries: int = 50):
        self.space = space
        self.n_iter = n_iter
        self.random_state = random_state
        self.max_tries = max_tries

    def __iter__(self):
        rng = np.random.default_rng(self.random_state)
        seen, produced, tries = set(), 0, 0
        while produced < self.n_iter and tries < self.n_iter * self.max_tries:
            tries += 1
            params = {}
            for name, values in self.space.items():
                if callable(values):
                    params[name] = _plain(values(rng))
                else:
                    params[name] = _plain(values[rng.integers(len(values))])
            key = config_key("", params)
            if key in seen:
                continue
            seen.add(key)
            produced += 1
            yield params


def _plain(v):
    """Converte tipos NumPy em tipos Python (para JSON e para os modelos)."""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple)):
        return type(v)(_plain(x) for x in v)
    return v


def config_key(model: str, params: Dict[str, object]) -> str:
    return model + "|" + json.dumps(params, sort_keys=True, default=str)


class ResultsLog:
    """Registo em CSV, uma linha por configuração avaliada.

    A escrita é feita linha a linha (modo "append"), por isso nada se perde
    se a corrida for interrompida; `done()` diz o que já foi avaliado.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, row: Dict[str, object]) -> None:
        frame = pd.DataFrame([row])
        if self.path.exists():
            # mantém as colunas do ficheiro existente (e acrescenta novas)
            old_cols = pd.read_csv(self.path, nrows=0).columns.tolist()
            new = [c for c in frame.columns if c not in old_cols]
            if new:
                full = pd.concat([self.load(), frame], ignore_index=True)
                full.to_csv(self.path, index=False)
                return
            frame.reindex(columns=old_cols).to_csv(
                self.path, mode="a", header=False, index=False)
        else:
            frame.to_csv(self.path, index=False)

    def load(self) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame()
        return pd.read_csv(self.path)

    def done(self) -> set:
        df = self.load()
        if df.empty or "key" not in df:
            return set()
        return set(df.loc[df["status"] == "ok", "key"])


class FoldCache:
    """Folds temporais já pré-processados, reutilizados por todos os modelos.

    Para cada fold, o pré-processamento (imputação, cortes, escalas, ...) é
    aprendido SÓ no treino desse fold e aplicado à validação — exatamente
    como num Pipeline, sem fuga de informação. A diferença é que é feito
    uma única vez, em vez de uma vez por modelo e por configuração.
    Os valores ficam em float32 para poupar memória.

    make_preprocessor: função sem argumentos que devolve um transformador
    novo (None = usar as colunas tal como estão).
    """

    def __init__(self, X: pd.DataFrame, y, cv: PeriodExpandingCV,
                 make_preprocessor: Optional[Callable[[], object]] = None,
                 verbose: bool = False):
        X = X.reset_index(drop=True)
        y = pd.Series(y).reset_index(drop=True)
        self.n_rows = len(X)
        self.folds: Dict[int, tuple] = {}
        for k, (tr, va) in enumerate(cv.split(X), 1):
            t0 = time.perf_counter()
            if make_preprocessor is None:
                Xtr, Xva = X.iloc[tr], X.iloc[va]
            else:
                pre = make_preprocessor()
                Xtr = pre.fit_transform(X.iloc[tr])
                Xva = pre.transform(X.iloc[va])
            self.folds[k] = (_as_float32(Xtr), y.iloc[tr].to_numpy(),
                             _as_float32(Xva), y.iloc[va].to_numpy())
            if verbose:
                print(f"  fold {k}: treino {len(tr):,} | validação "
                      f"{len(va):,} ({time.perf_counter() - t0:.0f}s)",
                      flush=True)

    @property
    def fold_ids(self) -> List[int]:
        return sorted(self.folds)

    def last(self, n: int) -> List[int]:
        """Os n folds mais recentes."""
        return self.fold_ids[-n:]


def _as_float32(X) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.astype(np.float32)
    return pd.DataFrame(np.asarray(X, dtype=np.float32))


def baseline_rmse(cache: "FoldCache",
                  folds: Optional[Iterable[int]] = None) -> float:
    """RMSE médio do Dummy (prever a média do treino) nos folds dados."""
    use = cache.fold_ids if folds is None else list(folds)
    vals = []
    for k in use:
        _, ytr, _, yva = cache.folds[k]
        vals.append(np.sqrt(np.mean((np.asarray(yva, float)
                                     - np.mean(ytr)) ** 2)))
    return float(np.mean(vals))


def evaluate_cv(make_estimator: Callable[[], object], cache: FoldCache,
                task: str, labels: Optional[Sequence[int]] = None,
                folds: Optional[Iterable[int]] = None) -> List[Dict]:
    """Avalia um modelo em cada fold da cache; devolve uma lista de dicts.

    folds: números dos folds a usar (1 = o mais antigo). Por defeito todos;
    os modelos caros (floresta, kNN, MLP) usam só os mais recentes.
    """
    use = cache.fold_ids if folds is None else list(folds)
    rows = []
    for k in use:
        Xtr, ytr, Xva, yva = cache.folds[k]
        model = make_estimator()
        t0 = time.perf_counter()
        model.fit(Xtr, ytr)
        t1 = time.perf_counter()
        if task == "regression":
            out = model.predict(Xva)
        else:
            out = aligned_proba(model, Xva, labels)
        t2 = time.perf_counter()
        m = task_metrics(task, yva, out, labels)
        m.update({"fold": k, "fit_s": t1 - t0, "predict_s": t2 - t1,
                  "n_train": len(ytr), "n_val": len(yva)})
        rows.append(m)
    return rows


def aligned_proba(model, X, labels) -> np.ndarray:
    """predict_proba com as colunas pela ordem de `labels` (0 se faltar)."""
    proba = model.predict_proba(X)
    classes = list(getattr(model, "classes_", labels))
    out = np.zeros((len(proba), len(labels)))
    for j, c in enumerate(labels):
        if c in classes:
            out[:, j] = proba[:, classes.index(c)]
    return out


def random_search(model_name: str, make_estimator: Callable[[dict], object],
                  space: Dict[str, object], n_iter: int, cache: FoldCache,
                  task: str, log: ResultsLog, labels: Optional[Sequence[int]] = None,
                  folds: Optional[Iterable[int]] = None,
                  random_state: int = RANDOM_STATE,
                  verbose: bool = True) -> pd.DataFrame:
    """Pesquisa aleatória com retoma. Devolve as linhas deste modelo.

    Uma configuração que dê erro (memória, divergência numérica, ...)
    fica registada com status="erro" e a pesquisa continua: numa corrida
    noturna, um erro não pode parar tudo.
    """
    metric, _ = SELECTION[task]
    done = log.done()
    for i, params in enumerate(ParamSampler(space, n_iter, random_state), 1):
        key = config_key(model_name, params)
        if key in done:
            continue
        row = {"model": model_name, "task": task, "key": key,
               "params": json.dumps(params, sort_keys=True, default=str),
               "n_rows": cache.n_rows}
        t0 = time.perf_counter()
        try:
            for attempt in (1, 2):
                try:
                    fold_rows = evaluate_cv(lambda: make_estimator(params),
                                            cache, task, labels, folds)
                    value = float(np.mean([r[metric] for r in fold_rows]))
                    # pior do que o Dummy (prever a média do treino) =
                    # resultado impossível: dados corrompidos (ver D18)
                    limit = baseline_rmse(cache, folds)
                    if (task == "regression" and model_name != "dummy"
                            and not (np.isfinite(value) and value <= limit)):
                        raise ValueError(f"{metric} impossível: {value:.4g}"
                                         f" > {limit:.4g} (prever a média)")
                    break
                except Exception:                      # noqa: BLE001
                    # falhas transitórias (ver D18): uma nova tentativa
                    if attempt == 2:
                        raise
                    print(f"  [{model_name}] config {i}: falhou, nova "
                          "tentativa", flush=True)
            folds_df = pd.DataFrame(fold_rows)
            means = folds_df.drop(columns=["fold"]).mean()
            row.update({k: float(v) for k, v in means.items()})
            row[f"{metric}_std"] = float(folds_df[metric].std(ddof=0))
            row["folds"] = ",".join(str(f) for f in folds_df["fold"])
            row[f"{metric}_por_fold"] = ",".join(
                f"{v:.5f}" for v in folds_df[metric])
            row["status"] = "ok"
        except Exception as exc:                       # noqa: BLE001
            row["status"] = "erro"
            row["erro"] = f"{type(exc).__name__}: {exc}"[:300]
            if verbose:
                traceback.print_exc()
        row["total_s"] = time.perf_counter() - t0
        log.append(row)
        if verbose:
            score = row.get(metric, float("nan"))
            print(f"  [{model_name}] config {i}/{n_iter}: {metric}="
                  f"{score:.4f} ({row['total_s']:.0f}s) {params}", flush=True)
    df = log.load()
    return df[df["model"] == model_name] if not df.empty else df


def best_params(log_df: pd.DataFrame, model_name: str, task: str) -> dict:
    """Melhor configuração de um modelo segundo a métrica de seleção."""
    metric, sense = SELECTION[task]
    rows = log_df[(log_df["model"] == model_name)
                  & (log_df["status"] == "ok")]
    if rows.empty:
        raise ValueError(f"Nenhuma configuração válida para {model_name}")
    best = rows.sort_values(metric, ascending=(sense == "min")).iloc[0]
    return json.loads(best["params"])


# ---------------------------------------------------------------------------
# Intervalos de confiança no teste (bootstrap)
# ---------------------------------------------------------------------------

def bootstrap_ci(task: str, y_true, output, labels=None, n_boot: int = 200,
                 alpha: float = 0.05, random_state: int = RANDOM_STATE,
                 metrics: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """IC por bootstrap (percentis) das métricas no teste.

    Reamostra as linhas do teste com reposição n_boot vezes e recalcula as
    métricas. Devolve: métrica, valor no teste, limite inferior, superior.
    """
    y_true = np.asarray(y_true)
    output = np.asarray(output)
    point = task_metrics(task, y_true, output, labels)
    names = list(metrics) if metrics else list(point)
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    draws = {m: [] for m in names}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        m = task_metrics(task, y_true[idx], output[idx], labels)
        for name in names:
            draws[name].append(m[name])
    rows = []
    for name in names:
        lo, hi = np.nanpercentile(draws[name], [100 * alpha / 2,
                                                100 * (1 - alpha / 2)])
        rows.append({"metrica": name, "valor": point[name],
                     "ic_inf": lo, "ic_sup": hi})
    return pd.DataFrame(rows)


def paired_bootstrap_diff(task: str, y_true, out_a, out_b, metric: str,
                          labels=None, n_boot: int = 200,
                          random_state: int = RANDOM_STATE) -> Dict[str, float]:
    """Diferença (A - B) numa métrica, com as MESMAS reamostragens.

    Comparar ICs separados é conservador; o bootstrap emparelhado responde
    diretamente "o modelo A é melhor do que o B neste teste?".
    """
    y_true, out_a, out_b = map(np.asarray, (y_true, out_a, out_b))
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a = task_metrics(task, y_true[idx], out_a[idx], labels)[metric]
        b = task_metrics(task, y_true[idx], out_b[idx], labels)[metric]
        diffs.append(a - b)
    point = (task_metrics(task, y_true, out_a, labels)[metric]
             - task_metrics(task, y_true, out_b, labels)[metric])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"metrica": metric, "diferenca": point, "ic_inf": lo, "ic_sup": hi}
