"""Análises de sensibilidade: testam as SUPOSIÇÕES do desenho (D17).

Cada experiência responde a uma hipótese registada no decisoes.md ANTES de
correr. Nenhuma muda os modelos finais nem usa o teste para escolher.

  A  divisão aleatória vs. temporal          (a temporal é necessária?)
  B  Current tratados como Good standing     (excluí-los era correto?)
  F  5 sementes nos modelos finais           (os resultados dependem do acaso?)
  G  afinação própria na coorte madura       (era preciso afinar lá?)
  C  curvas de aprendizagem (+ kNN)          (os dados chegam?)
  D  validação cruzada com o treino completo (a amostra de 300 mil chega?)
  E  pesquisa 3× maior                       (20 configurações chegam?)
  H  clustering com todos os mutuários       (a amostra de 100 mil chega?)
  I  rótulos observáveis na data do treino   (o estado de 2019 enviesa? D21)

Todas gravam linha a linha (ResultsLog com chave): se a corrida parar,
volta a correr-se o mesmo comando e cada experiência continua onde ficou.
"""

from __future__ import annotations

import gc
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .clustering import BorrowerClustering
from .complementary import binary_eval, mature_36m
from .config import RANDOM_STATE, Paths
from .evaluation import (SELECTION, FoldCache, ResultsLog, aligned_proba,
                         baseline_rmse, config_key, evaluate_cv, random_search,
                         task_metrics, tuning_sample)
from .models.registry import models_for
from .models.torch_mlp import torch_available
from .preprocessing import build_preprocessor
from .splits import PeriodExpandingCV

TASK = {"regressao": "regression", "classificacao": "classification"}
TARGET = {"regressao": "int_rate", "classificacao": "target_class"}
LABELS = {"regressao": None, "classificacao": [0, 1, 2]}


@dataclass
class Settings:
    """Tamanhos das experiências (a corrida real e o piloto)."""
    max_rows: Optional[int] = None            # limita os dados (piloto)
    seeds: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])
    curve_seeds: List[int] = field(default_factory=lambda: [1, 2, 3])
    fractions: List[float] = field(
        default_factory=lambda: [0.02, 0.05, 0.10, 0.25, 0.50, 1.0])
    knn_refs: List[int] = field(
        default_factory=lambda: [50_000, 100_000, 200_000, 500_000,
                                 1_000_000])
    knn_queries: int = 50_000
    top_configs: int = 5
    search_factor: int = 3
    tuning_rows: int = 300_000
    mature_iter: Dict[str, int] = field(
        default_factory=lambda: {"hgb": 20, "logistica": 10})
    cluster_boot: int = 10

    @classmethod
    def pilot(cls) -> "Settings":
        return cls(max_rows=40_000, seeds=[1], curve_seeds=[1],
                   fractions=[0.1, 1.0], knn_refs=[5_000, 10_000],
                   knn_queries=2_000, top_configs=1, search_factor=1,
                   tuning_rows=20_000, mature_iter={"hgb": 1, "logistica": 1},
                   cluster_boot=2)


@dataclass
class Context:
    paths: Paths
    out: Path
    settings: Settings
    pilot: bool = False

    def log(self, name: str) -> ResultsLog:
        return ResultsLog(self.out / f"{name}.csv")


# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------

def load(ctx: Context, name: str, part: str,
         columns: Optional[List[str]] = None) -> pd.DataFrame:
    df = pd.read_parquet(ctx.paths.processed_dir / f"{name}_{part}.parquet",
                         columns=columns)
    if ctx.settings.max_rows and len(df) > ctx.settings.max_rows:
        df = df.sample(ctx.settings.max_rows, random_state=RANDOM_STATE)
    return df.sort_values("issue_d", kind="stable").reset_index(drop=True)


def final_params(ctx: Context, tarefa: str) -> Dict[str, dict]:
    t = pd.read_csv(ctx.paths.root / "outputs" / "models" / tarefa
                    / "teste_resumo.csv").drop_duplicates("modelo", keep="last")
    return {m: json.loads(p) for m, p in zip(t["modelo"], t["params"])}


def specs(task: str) -> Dict[str, object]:
    return {s.name: s for s in models_for(task)}


def make(task: str, name: str, params: dict, seed: Optional[int] = None):
    model = specs(task)[name].make(dict(params))
    if seed is not None and "random_state" in model.get_params():
        model.set_params(random_state=seed)
    return model


def available(models: List[str]) -> List[str]:
    return [m for m in models if m != "mlp" or torch_available()]


def preprocess(tarefa: str, train: pd.DataFrame, *others: pd.DataFrame):
    pre = build_preprocessor(tarefa).fit(train)
    return [pre.transform(d).astype(np.float32) for d in (train, *others)]


def target(tarefa: str, df: pd.DataFrame) -> np.ndarray:
    y = df[TARGET[tarefa]].to_numpy()
    return y.astype(int) if tarefa == "classificacao" else y.astype(float)


def evaluate(tarefa: str, model, X: pd.DataFrame, y) -> Dict[str, float]:
    """Métricas no conjunto dado (+ AUC bom vs. mau na classificação)."""
    if tarefa == "regressao":
        return task_metrics("regression", y, model.predict(X))
    P = aligned_proba(model, X, LABELS[tarefa])
    m = task_metrics("classification", y, P, LABELS[tarefa])
    keep = ["f1_macro", "auc_macro", "accuracy", "recall_c0", "recall_c1",
            "recall_c2", "precision_c1", "precision_c2"]
    out = {k: m[k] for k in keep}
    out["auc_mau"] = roc_auc_score(np.asarray(y) != 0, P[:, 1] + P[:, 2])
    return out


# Regra de plausibilidade (D18): um modelo treinado nunca é PIOR do que o
# Dummy (prever sempre a média do treino). Acima disso, o resultado só pode
# vir de dados corrompidos na memória.

def plausible(tarefa: str, metrics: Dict[str, float],
              baseline: Optional[float] = None) -> bool:
    if tarefa == "regressao":
        r = metrics.get("rmse", np.nan)
        limit = baseline if baseline is not None else np.inf
        return bool(np.isfinite(r) and r <= limit)
    return bool(np.isfinite(metrics.get("f1_macro", np.nan)))


def fit_eval(ctx, log: ResultsLog, key: str, tarefa: str, model, Xtr, ytr,
             Xte, yte, info: dict) -> None:
    """Treina, avalia e grava UMA linha (salta se a chave já existe).

    Se o resultado for impossível (ver plausible), tenta outra vez; se
    continuar impossível, grava status="suspeito" (refeito depois com
    --refazer-suspeitos, num processo novo e com os dados recarregados).
    """
    if key in log.done():
        return
    for attempt in (1, 2):
        t0 = time.perf_counter()
        model.fit(Xtr, ytr)
        t1 = time.perf_counter()
        metrics = evaluate(tarefa, model, Xte, yte)
        base = (float(np.sqrt(np.mean((np.asarray(yte, float)
                                       - np.mean(ytr)) ** 2)))
                if tarefa == "regressao" else None)
        if plausible(tarefa, metrics, base):
            status = "ok"
            break
        status = "suspeito"
        print(f"    {key}: resultado impossível (tentativa {attempt})",
              flush=True)
    row = {"key": key, **info, **metrics,
           "fit_s": t1 - t0, "n_treino": len(ytr), "n_aval": len(yte),
           "status": status}
    log.append(row)
    metric = "rmse" if tarefa == "regressao" else "f1_macro"
    print(f"    {key}: {metric}={row[metric]:.4f} ({t1 - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------------
# A. Divisão aleatória vs. temporal
# ---------------------------------------------------------------------------

EXP_A_MODELS = {"regressao": ["hgb", "ridge"],
                "classificacao": ["logistica", "hgb"]}


def exp_a(ctx: Context) -> None:
    log = ctx.log("A_divisao_aleatoria")
    for tarefa, models in EXP_A_MODELS.items():
        train, test = load(ctx, tarefa, "treino"), load(ctx, tarefa, "teste")
        test_frac = len(test) / (len(train) + len(test))
        pool = pd.concat([train, test], ignore_index=True)
        del train, test
        strat = pool[TARGET[tarefa]] if tarefa == "classificacao" else None
        tr, te = train_test_split(pool, test_size=test_frac,
                                  random_state=RANDOM_STATE, stratify=strat)
        tr = tr.sort_values("issue_d", kind="stable")
        Xtr, Xte = preprocess(tarefa, tr, te)
        ytr, yte = target(tarefa, tr), target(tarefa, te)
        params = final_params(ctx, tarefa)
        print(f"  {tarefa}: divisão aleatória {len(tr):,} / {len(te):,} "
              f"({100 * test_frac:.1f}% teste)", flush=True)
        for m in available(models):
            fit_eval(ctx, log, f"A|{tarefa}|{m}", tarefa,
                     make(TASK[tarefa], m, params[m]), Xtr, ytr, Xte, yte,
                     {"tarefa": tarefa, "modelo": m, "divisao": "aleatoria"})
        del pool, tr, te, Xtr, Xte
        gc.collect()


# ---------------------------------------------------------------------------
# B. Current como Good standing
# ---------------------------------------------------------------------------

def exp_b(ctx: Context) -> None:
    log = ctx.log("B_current_como_bons")
    train = load(ctx, "classificacao", "treino")
    test = load(ctx, "classificacao", "teste")
    reg = load(ctx, "regressao", "treino")
    if "loan_status" not in reg.columns:
        raise KeyError("regressao_treino.parquet não tem loan_status")
    cur = reg[(reg["loan_status"] == "Current")
              & (reg["issue_d"] < train["issue_d"].max()
                 + pd.offsets.MonthBegin(1))].copy()
    del reg
    missing = sorted(set(train.columns) - set(cur.columns) - {"target_class"})
    if missing:
        raise KeyError(f"Colunas em falta nos Current: {missing[:10]}")
    cur["target_class"] = 0
    trb = pd.concat([train, cur[train.columns]], ignore_index=True)
    trb = trb.sort_values("issue_d", kind="stable").reset_index(drop=True)
    prior = np.bincount(trb["target_class"].astype(int), minlength=3) / len(trb)
    print(f"  treino + {len(cur):,} Current = {len(trb):,} "
          f"(Good {100 * prior[0]:.1f}% / At risk {100 * prior[1]:.2f}% / "
          f"Default {100 * prior[2]:.1f}%)", flush=True)
    Xtr, Xte = preprocess("classificacao", trb, test)
    ytr, yte = target("classificacao", trb), target("classificacao", test)
    params = final_params(ctx, "classificacao")
    for m in ("logistica", "hgb"):
        fit_eval(ctx, log, f"B|{m}", "classificacao",
                 make("classification", m, params[m]), Xtr, ytr, Xte, yte,
                 {"tarefa": "classificacao", "modelo": m,
                  "treino": "com Current como Good standing",
                  "n_current": len(cur), "pct_good_treino": 100 * prior[0]})


# ---------------------------------------------------------------------------
# F. Sementes
# ---------------------------------------------------------------------------

EXP_F_MODELS = {"regressao": ["hgb", "mlp", "floresta"],
                "classificacao": ["hgb", "mlp", "floresta"]}


def exp_f(ctx: Context) -> None:
    log = ctx.log("F_sementes")
    for tarefa, models in EXP_F_MODELS.items():
        keys = [f"F|{tarefa}|{m}|{s}" for m in available(models)
                for s in ctx.settings.seeds]
        if set(keys) <= log.done():
            continue
        train, test = load(ctx, tarefa, "treino"), load(ctx, tarefa, "teste")
        Xtr, Xte = preprocess(tarefa, train, test)
        ytr, yte = target(tarefa, train), target(tarefa, test)
        del train, test
        params = final_params(ctx, tarefa)
        for m in available(models):
            for s in ctx.settings.seeds:
                fit_eval(ctx, log, f"F|{tarefa}|{m}|{s}", tarefa,
                         make(TASK[tarefa], m, params[m], seed=s),
                         Xtr, ytr, Xte, yte,
                         {"tarefa": tarefa, "modelo": m, "semente": s})
        del Xtr, Xte
        gc.collect()


# ---------------------------------------------------------------------------
# G. Afinação própria na coorte madura
# ---------------------------------------------------------------------------

def exp_g(ctx: Context) -> None:
    log_cv = ctx.log("G_madura_cv")
    log = ctx.log("G_madura_afinada")
    tr0 = load(ctx, "madura", "treino")
    te0 = load(ctx, "madura", "teste")
    train, test, _ = mature_36m(tr0, te0)
    train = train.reset_index(drop=True)
    y = train["target_default"].to_numpy().astype(int)
    cv = PeriodExpandingCV(train["issue_d"], "half", 2)
    cache = FoldCache(train, y, cv, lambda: build_preprocessor(
        "classificacao"), verbose=True)
    sp = specs("classification")
    for m, n_iter in ctx.settings.mature_iter.items():
        random_search(m, sp[m].make, sp[m].space, n_iter, cache,
                      "classification", log_cv, [0, 1])
    del cache
    gc.collect()
    cvdf = log_cv.load()
    Xtr, Xte = preprocess("classificacao", train, test)
    yte = test["target_default"].to_numpy().astype(int)
    for m in ctx.settings.mature_iter:
        key = f"G|{m}"
        if key in log.done():
            continue
        rows = cvdf[(cvdf["model"] == m) & (cvdf["status"] == "ok")]
        best = rows.sort_values("auc_macro", ascending=False).iloc[0]
        params = json.loads(best["params"])
        model = make("classification", m, params).fit(Xtr, y)
        score = aligned_proba(model, Xte, [0, 1])[:, 1]
        r = binary_eval(yte, score, n_boot=200)
        log.append({"key": key, "modelo": m, "params": best["params"],
                    "auc_vc": best["auc_macro"], **r, "status": "ok"})
        print(f"    {key}: AUC {r['auc']:.4f} (afinado na madura)", flush=True)


# ---------------------------------------------------------------------------
# C. Curvas de aprendizagem
# ---------------------------------------------------------------------------

EXP_C_MODELS = {"regressao": ["ridge", "hgb", "mlp", "floresta"],
                "classificacao": ["logistica", "hgb", "mlp", "floresta"]}
HOLDOUT_START = {"regressao": "2017-07-01", "classificacao": "2016-07-01"}


def exp_c(ctx: Context) -> None:
    """Treino com frações crescentes; avaliação no último semestre do treino
    (não no teste). Cada fração tira uma amostra aleatória por semente."""
    log = ctx.log("C_curvas")
    st = ctx.settings
    for tarefa, models in EXP_C_MODELS.items():
        train = load(ctx, tarefa, "treino")
        cut = pd.Timestamp(HOLDOUT_START[tarefa])
        pool = train[train["issue_d"] < cut].reset_index(drop=True)
        hold = train[train["issue_d"] >= cut].reset_index(drop=True)
        del train
        params = final_params(ctx, tarefa)
        yh = target(tarefa, hold)
        for frac in st.fractions:
            for seed in st.curve_seeds:
                keys = [f"C|{tarefa}|{m}|{frac}|{seed}"
                        for m in available(models)]
                if set(keys) <= log.done():
                    continue
                sub = (pool if frac >= 1 else pool.sample(
                    frac=frac, random_state=seed).sort_values(
                    "issue_d", kind="stable"))
                Xs, Xh = preprocess(tarefa, sub, hold)
                ys = target(tarefa, sub)
                for m, key in zip(available(models), keys):
                    fit_eval(ctx, log, key, tarefa,
                             make(TASK[tarefa], m, params[m], seed=seed),
                             Xs, ys, Xh, yh,
                             {"tarefa": tarefa, "modelo": m, "fracao": frac,
                              "semente": seed})
                del Xs, Xh, sub
                gc.collect()
        # kNN: tamanho do conjunto de referência
        if "knn" in params:
            q = hold.sample(min(st.knn_queries, len(hold)),
                            random_state=RANDOM_STATE)
            Xp, Xq = preprocess(tarefa, pool, q)
            yp, yq = target(tarefa, pool), target(tarefa, q)
            for ref in st.knn_refs:
                if ref > len(Xp):
                    continue
                model = make(TASK[tarefa], "knn", params["knn"])
                model.set_params(knn__max_reference=ref, knn__block_size=128)
                fit_eval(ctx, log, f"C|{tarefa}|knn|ref{ref}", tarefa, model,
                         Xp, yp, Xq, yq,
                         {"tarefa": tarefa, "modelo": "knn",
                          "referencia": ref})
            del Xp, Xq
        del pool, hold
        gc.collect()


# ---------------------------------------------------------------------------
# D. Validação cruzada com o treino completo
# ---------------------------------------------------------------------------

EXP_D_MODELS = {"regressao": {"hgb": None, "ridge": 3},
                "classificacao": {"logistica": None, "hgb": None}}


def exp_d(ctx: Context) -> None:
    """As melhores configurações da pesquisa (feita na amostra de 300 mil)
    são reavaliadas na validação cruzada com o treino COMPLETO."""
    log = ctx.log("D_vc_completa")
    st = ctx.settings
    for tarefa, models in EXP_D_MODELS.items():
        task = TASK[tarefa]
        metric, sense = SELECTION[task]
        cv0 = pd.read_csv(ctx.paths.root / "outputs" / "models" / tarefa
                          / "cv_resultados.csv")
        cv0 = cv0[cv0["status"] == "ok"]
        todo = []
        for m, k in models.items():
            k = min(k or st.top_configs, st.top_configs)
            rows = cv0[cv0["model"] == m].sort_values(
                metric, ascending=(sense == "min")).head(k)
            for rank, (_, r) in enumerate(rows.iterrows(), 1):
                todo.append((m, rank, r["params"], r[metric]))
        if all(f"D|{tarefa}|{m}|{rank}" in log.done()
               for m, rank, _, _ in todo):
            continue
        train = load(ctx, tarefa, "treino")
        cv = PeriodExpandingCV(train["issue_d"], "half", 4)
        print(f"  {tarefa}: validação cruzada com {len(train):,} linhas, "
              f"{cv.get_n_splits()} folds", flush=True)
        cache = FoldCache(train, target(tarefa, train), cv,
                          lambda: build_preprocessor(tarefa), verbose=True)
        del train
        gc.collect()
        for m, rank, ptxt, sample_metric in todo:
            key = f"D|{tarefa}|{m}|{rank}"
            if key in log.done():
                continue
            p = json.loads(ptxt)
            t0 = time.perf_counter()
            for attempt in (1, 2):
                rows = evaluate_cv(lambda: make(task, m, p), cache, task,
                                   LABELS[tarefa])
                full = float(np.mean([r[metric] for r in rows]))
                ok = plausible(tarefa, {metric: full},
                               baseline_rmse(cache)
                               if tarefa == "regressao" else None)
                if ok:
                    break
                print(f"    {key}: resultado impossível (tentativa "
                      f"{attempt})", flush=True)
            log.append({"key": key, "tarefa": tarefa, "modelo": m,
                        "posicao_na_amostra": rank, "params": ptxt,
                        f"{metric}_vc_amostra": sample_metric,
                        f"{metric}_vc_completa": full,
                        "total_s": time.perf_counter() - t0,
                        "status": "ok" if ok else "suspeito"})
            print(f"    {key}: {metric} amostra {sample_metric:.4f} → "
                  f"completa {full:.4f}", flush=True)
        del cache
        gc.collect()


# ---------------------------------------------------------------------------
# E. Pesquisa 3× maior
# ---------------------------------------------------------------------------

EXP_E_MODELS = {"regressao": ["hgb", "mlp", "floresta"],
                "classificacao": ["hgb", "logistica", "mlp", "floresta"]}


def exp_e(ctx: Context) -> None:
    """Continua a pesquisa original (mesma amostra, mesmas configurações
    iniciais: o gerador é determinístico) até 3× mais configurações.
    Só validação cruzada: o teste não é usado."""
    st = ctx.settings
    for tarefa, models in EXP_E_MODELS.items():
        task = TASK[tarefa]
        log_path = ctx.out / f"E_pesquisa_{tarefa}.csv"
        original = (ctx.paths.root / "outputs" / "models" / tarefa
                    / "cv_resultados.csv")
        if not log_path.exists() and not ctx.pilot:
            shutil.copy(original, log_path)      # reaproveita o já calculado
        log = ResultsLog(log_path)
        sp = specs(task)
        targets = {m: (1 if ctx.pilot else sp[m].n_iter * st.search_factor)
                   for m in available(models)}
        done = log.done()
        from .evaluation import ParamSampler
        pending = any(config_key(m, p) not in done
                      for m, n in targets.items()
                      for p in ParamSampler(sp[m].space, n, RANDOM_STATE))
        if not pending:
            continue
        train = load(ctx, tarefa, "treino")
        sample = tuning_sample(train, st.tuning_rows,
                               stratify=("target_class"
                                         if tarefa == "classificacao"
                                         else None),
                               random_state=RANDOM_STATE)
        del train
        cv = PeriodExpandingCV(sample["issue_d"], "half", 4)
        y = sample[TARGET[tarefa]].astype(
            int if tarefa == "classificacao" else float)
        cache = FoldCache(sample, y, cv, lambda: build_preprocessor(tarefa),
                          verbose=True)
        for m, n in targets.items():
            print(f"  [{tarefa}] {m}: até {n} configurações", flush=True)
            random_search(m, sp[m].make, sp[m].space, n, cache, task, log,
                          LABELS[tarefa], folds=sp[m].folds_for(cache))
        del cache, sample
        gc.collect()


# ---------------------------------------------------------------------------
# H. Clustering com todos os mutuários
# ---------------------------------------------------------------------------

def exp_h(ctx: Context) -> None:
    out_sel = ctx.out / "H_selecao_k.csv"
    train = load(ctx, "regressao", "treino")
    outcome = load(ctx, "classificacao", "treino",
                   columns=["id", "issue_d", "target_class"]).set_index(
        "id")["target_class"]
    bc = BorrowerClustering(n_init=10)
    res = bc.prepare(train)
    del train
    gc.collect()
    print(f"  {res.Z.shape[0]:,} mutuários × {res.Z.shape[1]} variáveis",
          flush=True)
    if not out_sel.exists():
        sel = bc.select_k(res, gmm=False)
        sel.round(4).to_csv(out_sel, index=False)
        print(sel[["k", "silhueta", "calinski_harabasz", "davies_bouldin",
                   "menor_grupo_pct"]].round(3).to_string(index=False))
    for k in (2, 3):
        f_stab = ctx.out / f"H_estabilidade_k{k}.csv"
        f_prof = ctx.out / f"H_perfil_k{k}.csv"
        if f_stab.exists() and f_prof.exists():
            continue
        bc.fit(res, k)
        stab = bc.stability(res, n_boot=ctx.settings.cluster_boot)
        stab.round(4).to_csv(f_stab, index=False)
        bc.profile(res, outcome).to_csv(f_prof)
        print(f"    k={k}: ARI médio {stab['ari'].mean():.3f}, mínimo "
              f"{stab['ari'].min():.3f}", flush=True)


def mark_suspects(out: Path, max_rmse: float) -> Dict[str, int]:
    """Marca como "suspeito" as linhas gravadas com resultados impossíveis.

    max_rmse: RMSE do Dummy na validação cruzada original (prever a
    mediana); nenhum modelo treinado pode ser pior do que isso.

    Devolve {letra da experiência: nº de linhas a refazer} (inclui as
    linhas com erro que nunca chegaram a ter um resultado válido). As
    linhas marcadas deixam de contar como feitas, por isso a experiência
    volta a calculá-las (e só elas) na próxima corrida.
    """
    todo: Dict[str, int] = {}
    for f in sorted(out.glob("[A-H]_*.csv")):
        df = pd.read_csv(f)
        if df.empty or "status" not in df or "key" not in df:
            continue
        bad = pd.Series(False, index=df.index)
        for col in df.columns:
            if col == "rmse" or col in ("rmse_vc_amostra",
                                        "rmse_vc_completa"):
                v = pd.to_numeric(df[col], errors="coerce")
                bad |= v.notna() & (v > max_rmse)
        if "model" in df:                       # o próprio Dummy fica
            bad &= df["model"] != "dummy"
        if "modelo" in df:
            bad &= df["modelo"] != "dummy"
        bad &= df["status"] == "ok"
        df.loc[bad, "status"] = "suspeito"
        ok_keys = set(df.loc[df["status"] == "ok", "key"])
        pending = df.loc[(df["status"] != "ok")
                         & ~df["key"].isin(ok_keys), "key"].nunique()
        if bad.any():
            df.to_csv(f, index=False)
        if pending:
            letter = f.name[0]
            todo[letter] = todo.get(letter, 0) + int(pending)
    return todo


# ---------------------------------------------------------------------------
# I. Rótulos observáveis na data do treino (D21)
# ---------------------------------------------------------------------------

I_MODELS = ["logistica", "hgb"]


def exp_i(ctx: Context) -> None:
    """Treino com o estado de cada empréstimo a 1/1/2017 (não o de 2019).

    1. Valida a regra de reconstrução na própria fotografia (abril de 2019
       como data de observação); se falhar o critério da D21, pára aqui.
    2. Reconstrói o estado dos empréstimos de treino (2013-2016) no fim de
       2016 e treina a logística e o HGB com os hiperparâmetros da corrida
       principal (sem nova afinação); avalia no MESMO teste.
    """
    from .config import StudyDates
    from .label_availability import (LabelAsOf, attach_last_payment,
                                     read_last_payment, rule_accepted,
                                     validate_rule)
    dates = StudyDates()
    last = read_last_payment(ctx.paths)
    cols = ["id", "issue_d", "loan_status"]
    # todos os empréstimos emitidos (sem amostrar, mesmo no piloto: são só
    # 3 colunas e cada id do treino da classificação tem de ser encontrado)
    allr = pd.concat([pd.read_parquet(
        ctx.paths.processed_dir / f"regressao_{p}.parquet", columns=cols)
        for p in ("treino", "teste")], ignore_index=True)
    allr = attach_last_payment(allr, last)
    print(f"  last_pymnt_d encontrado em "
          f"{100 * allr['last_pymnt_d'].notna().mean():.1f}% dos empréstimos",
          flush=True)

    # 1. validação na fotografia
    snapshot_as_of = dates.snapshot_month + pd.DateOffset(months=1)
    val = validate_rule(allr, snapshot_as_of)
    val.round(2).to_csv(ctx.out / "I_validacao_regra.csv", index=False)
    ok, rates = rule_accepted(val)
    print("  validação da regra na fotografia (% por estado real):\n"
          + val.round(1).to_string(index=False), flush=True)
    print(f"  critério D21: Charged Off/Default -> Default "
          f"{100 * rates['Charged Off / Default']:.1f}% (mín. 95%); "
          f"Late -> At risk {100 * rates['Late']:.1f}% (mín. 80%): "
          f"{'ACEITE' if ok else 'REJEITADA'}", flush=True)
    if not ok:
        print("  Regra rejeitada: a análise I pára aqui (D21).", flush=True)
        return

    # 2. estado a 1/1/2017 dos empréstimos de treino
    as_of = dates.classification_test_start
    allr["classe_a_data"] = LabelAsOf(as_of).status(allr)
    lab = allr.assign(id=pd.to_numeric(allr["id"], errors="coerce")
                      .astype("Int64")).set_index("id")["classe_a_data"]
    train = load(ctx, "classificacao", "treino")
    test = load(ctx, "classificacao", "teste")
    key = pd.to_numeric(train["id"], errors="coerce").astype("Int64")
    y_t = key.map(lab)
    tri = train[y_t.notna().to_numpy()].copy()
    tri["target_class"] = y_t[y_t.notna()].astype(int).to_numpy()
    tri = tri.sort_values("issue_d", kind="stable").reset_index(drop=True)
    rows = []
    for name, d in (("principal (estado em 2019)", train),
                    ("análise I (estado no fim de 2016)", tri)):
        p = np.bincount(d["target_class"].astype(int), minlength=3) / len(d)
        rows.append({"desenho": name, "n": len(d),
                     "pct_good": 100 * p[0], "pct_at_risk": 100 * p[1],
                     "pct_default": 100 * p[2],
                     "emitidos_ate": str(d["issue_d"].max().date())})
    props = pd.DataFrame(rows)
    props.round(3).to_csv(ctx.out / "I_rotulos_treino.csv", index=False)
    print("  rótulos de treino:\n" + props.round(2).to_string(index=False),
          flush=True)
    # por ano de emissão: quanto de cada vintage já estava resolvido
    by_year = (tri.groupby(tri["issue_d"].dt.year)["target_class"]
               .value_counts(normalize=False).unstack(fill_value=0))
    by_year["n_principal"] = train.groupby(train["issue_d"].dt.year).size()
    by_year.to_csv(ctx.out / "I_rotulos_por_ano.csv")

    Xtr, Xte = preprocess("classificacao", tri, test)
    ytr, yte = target("classificacao", tri), target("classificacao", test)
    params = final_params(ctx, "classificacao")
    log = ctx.log("I_rotulos_a_data")
    for m in I_MODELS:
        fit_eval(ctx, log, f"I|{m}", "classificacao",
                 make("classification", m, params[m]), Xtr, ytr, Xte, yte,
                 {"tarefa": "classificacao", "modelo": m,
                  "treino": "estado a " + str(as_of.date()),
                  "pct_at_risk_treino": 100 * float(np.mean(ytr == 1))})


EXPERIMENTS = [("A", "divisão aleatória vs. temporal", exp_a),
               ("B", "Current como Good standing", exp_b),
               ("F", "sementes", exp_f),
               ("G", "afinação na coorte madura", exp_g),
               ("C", "curvas de aprendizagem", exp_c),
               ("D", "validação cruzada com o treino completo", exp_d),
               ("E", "pesquisa 3× maior", exp_e),
               ("H", "clustering com todos os mutuários", exp_h),
               ("I", "rótulos observáveis na data do treino", exp_i)]
