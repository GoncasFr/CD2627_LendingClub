"""Etapa 1: dos CSV brutos às coortes prontas a usar.

Corre uma vez (≈ 2-4 minutos). Lê os ficheiros do Kaggle, aplica a limpeza
determinística, constrói as três coortes, divide-as em treino/teste por
datas de calendário e grava tudo. Os notebooks passam a ler os ficheiros
parquet, muito mais rápidos do que o CSV de 1,6 GB.

Como correr (a partir da raiz do projeto, com o pacote instalado):
    python scripts/build_datasets.py
    python scripts/build_datasets.py --skip-rejected

Saídas
------
datasets/processed/ (ignorado pelo Git: ficheiros grandes)
    regressao_treino.parquet, regressao_teste.parquet
    classificacao_treino.parquet, classificacao_teste.parquet
    madura_treino.parquet, madura_teste.parquet
    rejected_amostra.parquet
outputs/tables/ (pequenas: vão para o Git e para o relatório)
    eligibility_matrix.csv      papel e elegibilidade das 151 colunas
    eligibility_summary.csv     resumo por grupo
    exclusions.csv              cada filtro aplicado, por conjunto
    replacements.csv            sentinelas substituídos por omisso
    split_summary.csv           tamanho, período e alvo de cada partição
    cv_folds.csv                folds da validação cruzada temporal
    states_aggregates.csv       base do clustering de estados
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from lendingclub.cleaning import (DeterministicCleaner, ExclusionLog,
                                  ReplacementLog)
from lendingclub.cohorts import Cohort, CohortBuilder
from lendingclub.config import (CLASS_NAMES, REJECTED_SAMPLE_FRAC, Paths,
                               ProjectConfig)
from lendingclub.eligibility import ColumnEligibility
from lendingclub.loaders import AcceptedLoader, RejectedLoader
from lendingclub.splits import PeriodExpandingCV, TemporalSplitter

# Configuração das partições por coorte: data de início do teste e nº
# mínimo de semestres no primeiro fold de treino da validação cruzada.
SPLIT_PLAN = {
    "regressao": ("regression_test_start", 4),
    "classificacao": ("classification_test_start", 4),
    "madura": ("mature_test_start", 2),
}


def describe_split(cohort: Cohort, part: str, df: pd.DataFrame) -> dict:
    row = {
        "coorte": cohort.name, "particao": part, "n": len(df),
        "emissao_de": f"{df['issue_d'].min():%Y-%m}" if len(df) else "",
        "emissao_ate": f"{df['issue_d'].max():%Y-%m}" if len(df) else "",
    }
    y = df[cohort.target]
    if cohort.target == "int_rate":
        row.update({"alvo_media": round(y.mean(), 3),
                    "alvo_desvio": round(y.std(), 3)})
    else:
        pct = y.value_counts(normalize=True).sort_index() * 100
        for k, v in pct.items():
            label = (CLASS_NAMES.get(int(k), str(k))
                     if cohort.target == "target_class"
                     else ("Default" if k == 1 else "Fully Paid"))
            row[f"pct_{label}"] = round(v, 2)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=None,
                        help="Raiz alternativa do projeto (para testes)")
    parser.add_argument("--skip-rejected", action="store_true")
    args = parser.parse_args()

    cfg = ProjectConfig(paths=Paths(args.root) if args.root else Paths())
    paths, dates = cfg.paths, cfg.dates
    paths.ensure()
    t0 = time.perf_counter()

    # 1. Matriz de elegibilidade ---------------------------------------
    eligibility = ColumnEligibility()
    header = pd.read_csv(paths.accepted_csv, nrows=0).columns
    eligibility.check_covers(header)
    eligibility.to_frame(header).to_csv(
        paths.tables_dir / "eligibility_matrix.csv", index=False)
    eligibility.summary().to_csv(paths.tables_dir / "eligibility_summary.csv")
    print(f"-> Matriz de elegibilidade: {len(header)} colunas classificadas")

    # 2. Leitura e limpeza do accepted ---------------------------------
    replacements = ReplacementLog()
    cleaner = DeterministicCleaner(replacements)
    accepted_log = ExclusionLog("accepted_limpeza")
    df = AcceptedLoader(paths.accepted_csv, eligibility).load(accepted_log)
    df = cleaner.clean_accepted(df, accepted_log)
    print(f"-> Após limpeza: {len(df):,} empréstimos")

    # 3. Coortes --------------------------------------------------------
    cohorts = CohortBuilder(df, dates).build_all()
    del df

    # 4. Partições, CV e gravação -------------------------------------
    splitter = TemporalSplitter("issue_d")
    logs = [accepted_log.to_frame()]
    split_rows, fold_tables = [], []
    for name, cohort in cohorts.items():
        attr, min_train = SPLIT_PLAN[name]
        test_start = getattr(dates, attr)
        train, test = splitter.split(cohort.data, test_start)
        for part, data in (("treino", train), ("teste", test)):
            data.to_parquet(paths.processed_dir / f"{name}_{part}.parquet",
                            index=False)
            split_rows.append(describe_split(cohort, part, data))
        cv = PeriodExpandingCV(train["issue_d"], freq="half",
                               min_train_periods=min_train)
        folds = cv.describe()
        folds.insert(0, "coorte", name)
        fold_tables.append(folds)
        logs.append(cohort.log.to_frame())
        print(f"-> Coorte '{name}': treino {len(train):,} | teste "
              f"{len(test):,} | {len(folds)} folds de validação")

    # 5. Ficheiro rejected e agregados por estado ----------------------
    if not args.skip_rejected:
        rej_log = ExclusionLog("rejected")
        rloader = RejectedLoader(paths.rejected_csv, cleaner)
        summary = rloader.load(dates.cohort_start, dates.cohort_end,
                               sample_frac=REJECTED_SAMPLE_FRAC,
                               random_state=cfg.random_state,
                               exclusions=rej_log)
        rloader.record_replacements(summary, replacements)
        summary.sample.to_parquet(
            paths.processed_dir / "rejected_amostra.parquet", index=False)
        logs.append(rej_log.to_frame())

        reg = cohorts["regressao"].data
        acc = reg.groupby("addr_state").agg(
            n_aceites=("id", "size"),
            montante_medio_aceites=("loan_amnt", "mean"),
            fico_medio_aceites=("fico_range_low", "mean"),
            dti_medio_aceites=("dti", "mean"))
        clf = cohorts["classificacao"].data
        acc["taxa_default_pct"] = (
            clf.groupby("addr_state")["target_class"]
            .apply(lambda s: 100 * (s == 2).mean()))
        states = acc.join(summary.by_state, how="outer")
        states["taxa_aprovacao_pct"] = 100 * states["n_aceites"] / (
            states["n_aceites"] + states["n_rejeitados"])
        states.round(3).to_csv(paths.tables_dir / "states_aggregates.csv")
        print(f"-> Agregados de {len(states)} estados gravados")

    # 6. Tabelas de auditoria -------------------------------------------
    pd.concat(logs, ignore_index=True).to_csv(
        paths.tables_dir / "exclusions.csv", index=False)
    replacements.to_frame().to_csv(paths.tables_dir / "replacements.csv",
                                   index=False)
    pd.DataFrame(split_rows).to_csv(paths.tables_dir / "split_summary.csv",
                                    index=False)
    pd.concat(fold_tables, ignore_index=True).to_csv(
        paths.tables_dir / "cv_folds.csv", index=False)

    print("\n" + "=" * 70)
    print("RESUMO DAS PARTIÇÕES")
    print("=" * 70)
    print(pd.DataFrame(split_rows).to_string(index=False))
    print(f"\nConcluído em {time.perf_counter() - t0:.0f}s. Tabelas em: "
          f"{paths.tables_dir}")


if __name__ == "__main__":
    main()
