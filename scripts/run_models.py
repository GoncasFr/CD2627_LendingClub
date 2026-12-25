"""Fase 4: afinação, treino final e avaliação no teste (regressão e classificação).

Etapas
------
pesquisa  Amostra de afinação (~300 mil linhas, estratificada por semestre e
          classe), folds temporais pré-processados uma vez (FoldCache) e
          pesquisa aleatória de hiperparâmetros para cada modelo. Cada
          configuração fica logo escrita em cv_resultados.csv: se a corrida
          parar, volta a correr o mesmo comando e ela continua onde ficou.
final     Para cada modelo, a melhor configuração é treinada no treino
          COMPLETO e avaliada UMA vez no teste (métricas + IC por bootstrap).
          Também retoma: modelos com previsões já gravadas são saltados.

Modo piloto (--piloto)
----------------------
Uma configuração por modelo, só no fold mais recente (o maior), para medir
tempos e apanhar erros antes da corrida longa. Estima a duração total da
corrida real e grava em outputs/models/piloto/. Não toca nos resultados reais.

Como correr (raiz do projeto, .venv ativo)
-------------------------------------------
    python scripts/run_models.py --piloto
    python scripts/run_models.py                              # tudo
    python scripts/run_models.py --tarefa regressao --etapa pesquisa
    python scripts/run_models.py --modelos hgb,mlp

Saídas (outputs/models/<tarefa>/)
---------------------------------
    cv_resultados.csv        uma linha por configuração avaliada
    teste_resumo.csv         métricas no teste de cada modelo final
    teste_ic_<modelo>.csv    IC a 95% (bootstrap) das métricas no teste
    confusao_<modelo>.csv    matriz de confusão (classificação)
    previsoes_<modelo>.parquet   previsões no teste (id, real, previsto)
    mlp_historia.csv         perdas por época da rede neuronal final
    preprocessador.joblib, modelo_<modelo>.joblib   para a Fase 6
    registo_*.txt            cópia de tudo o que foi escrito no ecrã
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from lendingclub.config import CLASS_NAMES, Paths, RANDOM_STATE
from lendingclub.evaluation import (SELECTION, FoldCache, ParamSampler,
                                    ResultsLog, aligned_proba, best_params,
                                    bootstrap_ci, confusion_table,
                                    evaluate_cv, random_search, task_metrics,
                                    tuning_sample)
from lendingclub.models.registry import models_for
from lendingclub.models.torch_mlp import torch_available
from lendingclub.preprocessing import build_preprocessor
from lendingclub.splits import PeriodExpandingCV

TASKS = {
    "regressao": {"task": "regression", "target": "int_rate",
                  "labels": None, "stratify": None},
    "classificacao": {"task": "classification", "target": "target_class",
                      "labels": [0, 1, 2], "stratify": "target_class"},
}
MIN_TRAIN_PERIODS = 4          # igual à etapa 1 (6 folds reg., 4 class.)


class Tee:
    """Escreve no ecrã e num ficheiro ao mesmo tempo."""

    def __init__(self, path: Path):
        self.file = open(path, "a", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def load(paths: Paths, name: str, part: str) -> pd.DataFrame:
    df = pd.read_parquet(paths.processed_dir / f"{name}_{part}.parquet")
    # ordem por data: a paragem antecipada da MLP usa as linhas finais
    return df.sort_values("issue_d", kind="stable").reset_index(drop=True)


def build_cache(train: pd.DataFrame, cfg: dict, tarefa: str, n: int
                ) -> FoldCache:
    sample = tuning_sample(train, n, stratify=cfg["stratify"],
                           random_state=RANDOM_STATE)
    cv = PeriodExpandingCV(sample["issue_d"], "half", MIN_TRAIN_PERIODS)
    print(f"Amostra de afinação: {len(sample):,} linhas, "
          f"{cv.get_n_splits()} folds", flush=True)
    t0 = time.perf_counter()
    cache = FoldCache(sample, sample[cfg["target"]].astype(float
                      if cfg["task"] == "regression" else int), cv,
                      lambda: build_preprocessor(tarefa), verbose=True)
    print(f"Folds pré-processados em {time.perf_counter() - t0:.0f}s",
          flush=True)
    return cache


def selected_specs(task: str, wanted):
    specs = models_for(task)
    if wanted:
        unknown = set(wanted) - {s.name for s in specs}
        if unknown:
            raise SystemExit(f"Modelos desconhecidos: {sorted(unknown)}")
        specs = [s for s in specs if s.name in wanted]
    if not torch_available():
        print("AVISO: PyTorch não instalado, a MLP é saltada.")
        specs = [s for s in specs if s.name != "mlp"]
    return specs


# ---------------------------------------------------------------------------
# Piloto
# ---------------------------------------------------------------------------

def run_pilot(paths, tarefa, cfg, specs, n_sample, out_dir):
    train = load(paths, tarefa, "treino")
    n_full, n_test = len(train), len(pd.read_parquet(
        paths.processed_dir / f"{tarefa}_teste.parquet", columns=["id"]))
    t0 = time.perf_counter()
    cache = build_cache(train, cfg, tarefa, n_sample)
    t_cache = time.perf_counter() - t0
    del train
    gc.collect()
    last = cache.last(1)
    _, ytr, _, yva = cache.folds[last[0]]
    rows = []
    for spec in specs:
        params = next(iter(ParamSampler(spec.space, 1, RANDOM_STATE)))
        print(f"[piloto] {spec.name} {params}", flush=True)
        try:
            r = evaluate_cv(lambda: spec.make(params), cache, cfg["task"],
                            cfg["labels"], folds=last)[0]
            n_folds = len(spec.folds_for(cache))
            per_cfg = (r["fit_s"] + r["predict_s"]) * n_folds
            final = (r["fit_s"] * n_full / len(ytr)
                     + r["predict_s"] * n_test / len(yva))
            metric = SELECTION[cfg["task"]][0]
            rows.append({"modelo": spec.name, "fit_s": r["fit_s"],
                         "predict_s": r["predict_s"], metric: r[metric],
                         "n_iter": spec.n_iter, "folds": n_folds,
                         "estimativa_pesquisa_min":
                             per_cfg * spec.n_iter / 60,
                         "estimativa_final_min": final / 60,
                         "status": "ok"})
        except Exception as exc:                          # noqa: BLE001
            import traceback
            traceback.print_exc()
            rows.append({"modelo": spec.name, "status":
                         f"erro: {type(exc).__name__}: {exc}"[:200]})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"tempos_{tarefa}.csv", index=False)
    ok = df[df["status"] == "ok"]
    total = (t_cache / 60 + ok["estimativa_pesquisa_min"].sum()
             + ok["estimativa_final_min"].sum())
    print(f"\n=== Piloto {tarefa} ===")
    print(df.round(2).to_string(index=False))
    print(f"Pré-processamento dos folds: {t_cache / 60:.1f} min")
    print(f"ESTIMATIVA da corrida real ({tarefa}): {total / 60:.1f} horas "
          "(aproximada: extrapolação linear)\n", flush=True)
    return total


# ---------------------------------------------------------------------------
# Corrida real
# ---------------------------------------------------------------------------

def run_search(paths, tarefa, cfg, specs, n_sample, out_dir):
    train = load(paths, tarefa, "treino")
    cache = build_cache(train, cfg, tarefa, n_sample)
    del train
    gc.collect()
    log = ResultsLog(out_dir / "cv_resultados.csv")
    for spec in specs:
        print(f"\n--- Pesquisa: {spec.name} ({spec.family}), "
              f"{spec.n_iter} configurações, folds "
              f"{spec.folds_for(cache)} ---", flush=True)
        random_search(spec.name, spec.make, spec.space, spec.n_iter, cache,
                      cfg["task"], log, cfg["labels"],
                      folds=spec.folds_for(cache))


def run_final(paths, tarefa, cfg, specs, out_dir, n_boot):
    log_df = ResultsLog(out_dir / "cv_resultados.csv").load()
    if log_df.empty:
        raise SystemExit("Sem cv_resultados.csv: corre primeiro a pesquisa.")
    task, labels = cfg["task"], cfg["labels"]
    todo = [s for s in specs
            if not (out_dir / f"previsoes_{s.name}.parquet").exists()]
    if not todo:
        print("Todos os modelos finais já estão feitos.")
        return
    train = load(paths, tarefa, "treino")
    test = load(paths, tarefa, "teste")
    y_tr = train[cfg["target"]].to_numpy()
    y_te = test[cfg["target"]].to_numpy()
    if task == "classification":
        y_tr, y_te = y_tr.astype(int), y_te.astype(int)
    ids = test["id"].to_numpy()

    pre_path = out_dir / "preprocessador.joblib"
    t0 = time.perf_counter()
    pre = build_preprocessor(tarefa).fit(train)
    X_tr = pre.transform(train).astype(np.float32)
    X_te = pre.transform(test).astype(np.float32)
    joblib.dump(pre, pre_path, compress=3)
    del train, test
    gc.collect()
    print(f"Pré-processamento completo: {X_tr.shape[0]:,} treino, "
          f"{X_te.shape[0]:,} teste, {X_tr.shape[1]} colunas "
          f"({time.perf_counter() - t0:.0f}s)", flush=True)

    summary_path = out_dir / "teste_resumo.csv"
    for spec in todo:
        try:
            params = best_params(log_df, spec.name, task)
        except ValueError as exc:
            print(f"[final] {spec.name}: {exc}")
            continue
        print(f"\n--- Final: {spec.name} {params} ---", flush=True)
        model = spec.make(params)
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        t_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        if task == "regression":
            out = model.predict(X_te)
            pred = pd.DataFrame({"id": ids, "real": y_te, "previsto": out})
        else:
            out = aligned_proba(model, X_te, labels)
            pred = pd.DataFrame({"id": ids, "real": y_te,
                                 "previsto": np.asarray(labels)[
                                     out.argmax(axis=1)]})
            for j, c in enumerate(labels):
                pred[f"p_{c}"] = out[:, j]
        t_pred = time.perf_counter() - t0

        metrics = task_metrics(task, y_te, out, labels)
        ci = bootstrap_ci(task, y_te, out, labels, n_boot=n_boot,
                          metrics=_ci_metrics(task))
        ci.to_csv(out_dir / f"teste_ic_{spec.name}.csv", index=False)
        if task == "classification":
            confusion_table(y_te, pred["previsto"], labels,
                            CLASS_NAMES).to_csv(
                out_dir / f"confusao_{spec.name}.csv")
        if hasattr(model, "history_"):
            pd.DataFrame(model.history_).rename_axis("epoca").to_csv(
                out_dir / f"{spec.name}_historia.csv")
        joblib.dump(model, out_dir / f"modelo_{spec.name}.joblib",
                    compress=3)
        row = {"modelo": spec.name, "familia": spec.family,
               "params": json.dumps(params, sort_keys=True, default=str),
               "fit_s": t_fit, "predict_s": t_pred, **metrics}
        metric = SELECTION[task][0]
        sel = ci.set_index("metrica").loc[metric]
        row.update({f"{metric}_ic_inf": sel["ic_inf"],
                    f"{metric}_ic_sup": sel["ic_sup"]})
        ResultsLog(summary_path).append(row)
        # previsões por último: a sua existência marca o modelo como feito
        pred.to_parquet(out_dir / f"previsoes_{spec.name}.parquet",
                        index=False)
        print(f"[final] {spec.name}: " + ", ".join(
            f"{k}={metrics[k]:.4f}" for k in _ci_metrics(task)) +
            f" | treino {t_fit:.0f}s, previsão {t_pred:.0f}s", flush=True)
        del model
        gc.collect()


def _ci_metrics(task: str):
    if task == "regression":
        return ["mae", "rmse", "r2"]
    return ["f1_macro", "f1_micro", "precision_macro", "recall_macro",
            "auc_macro", "accuracy", "recall_c1", "recall_c2"]


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tarefa", choices=["regressao", "classificacao",
                                         "ambas"], default="ambas",
                    help="tarefa a correr (defeito: ambas)")
    ap.add_argument("--etapa", choices=["pesquisa", "final", "tudo"],
                    default="tudo",
                    help="pesquisa = VC temporal; final = treino completo e "
                         "teste; tudo = as duas (defeito)")
    ap.add_argument("--piloto", action="store_true",
                    help="1 configuração por modelo, no fold mais recente, "
                         "para estimar os tempos da corrida completa")
    ap.add_argument("--modelos", default="",
                    help="lista separada por vírgulas (por defeito todos)")
    ap.add_argument("--amostra", type=int, default=300_000,
                    help="linhas da amostra de afinação")
    ap.add_argument("--n-boot", type=int, default=200,
                    help="reamostragens do bootstrap dos IC no teste "
                         "(defeito 200)")
    args = ap.parse_args()

    paths = Paths()
    base = paths.root / "outputs" / "models"
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    sys.stdout = Tee(base / f"registo_{stamp}"
                     f"{'_piloto' if args.piloto else ''}.txt")
    print(f"Início: {datetime.now():%Y-%m-%d %H:%M} | {vars(args)}")
    if torch_available():
        import torch
        print(f"PyTorch {torch.__version__}, GPU: "
              f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'não (CPU)'}")

    tarefas = (["regressao", "classificacao"] if args.tarefa == "ambas"
               else [args.tarefa])
    wanted = [m.strip() for m in args.modelos.split(",") if m.strip()]
    total_h = 0.0
    for tarefa in tarefas:
        cfg = TASKS[tarefa]
        specs = selected_specs(cfg["task"], wanted)
        print(f"\n######## {tarefa.upper()} ########", flush=True)
        if args.piloto:
            out_dir = base / "piloto"
            out_dir.mkdir(parents=True, exist_ok=True)
            total_h += run_pilot(paths, tarefa, cfg, specs, args.amostra,
                                 out_dir) / 60
            continue
        out_dir = base / tarefa
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.etapa in ("pesquisa", "tudo"):
            run_search(paths, tarefa, cfg, specs, args.amostra, out_dir)
        if args.etapa in ("final", "tudo"):
            run_final(paths, tarefa, cfg, specs, out_dir, args.n_boot)
    if args.piloto:
        print(f"ESTIMATIVA TOTAL (todas as tarefas): {total_h:.1f} horas")
    print(f"Fim: {datetime.now():%Y-%m-%d %H:%M}")


if __name__ == "__main__":
    main()
