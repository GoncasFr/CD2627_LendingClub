"""Funções de análise partilhadas pelo script run_eda.py e pelo notebook.

Existem para que o notebook e os scripts façam EXATAMENTE os mesmos
cálculos, sem código copiado entre eles:

    load_eda_data     carrega as partições de treino e as tabelas do profiling
    numeric_columns   colunas numéricas que entram nos modelos (por tarefa)
    raw_numeric       as mesmas, sem as features novas (para comparação)
    states_2013_2016  agregados por estado (base da figura F3 e do clustering)
    run_hypotheses    os seis testes de hipóteses H1-H6, com correção de Holm
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import pandas as pd

from .config import REJECTED_SAMPLE_FRAC, RISK_SCORE_CHANGE, Paths
from .features import feature_names
from .hypothesis import HypothesisTester
from .preprocessing import column_plan

# Fim do período comum aos dois treinos: a EDA dos rejeitados e as hipóteses
# que os usam ficam em 2013-2016, fora dos testes das duas tarefas.
EDA_END = pd.Timestamp("2017-01-01")


@dataclass
class EDAData:
    train_reg: pd.DataFrame          # treino da regressão (2013-2017)
    train_clf: pd.DataFrame          # treino da classificação (2013-2016)
    rejected: pd.DataFrame           # amostra 1% do rejected, 2013-2016
    acc_1316: pd.DataFrame           # aceites 2013-2016 (coorte de regressão)
    missing_by_year: pd.DataFrame    # profiling: % omissos por ano
    rejected_by_year: pd.Series      # profiling: contagens completas


def load_eda_data(paths: Paths) -> EDAData:
    train_reg = pd.read_parquet(paths.processed_dir / "regressao_treino.parquet")
    train_clf = pd.read_parquet(
        paths.processed_dir / "classificacao_treino.parquet")
    rejected = pd.read_parquet(paths.processed_dir / "rejected_amostra.parquet")
    rejected = rejected[rejected["application_date"] < EDA_END]
    prof = paths.root / "outputs" / "profiling"
    return EDAData(
        train_reg=train_reg,
        train_clf=train_clf,
        rejected=rejected,
        acc_1316=train_reg[train_reg["issue_d"] < EDA_END],
        missing_by_year=pd.read_csv(prof / "accepted_missing_by_year.csv"),
        rejected_by_year=pd.read_csv(prof / "rejected_by_year.csv",
                                     index_col=0).iloc[:, 0],
    )


def numeric_columns(task: str) -> List[str]:
    plan = column_plan(task)
    return (plan["nunca"] + plan["montantes"] + plan["contagens"]
            + plan["continuas"])


def raw_numeric(task: str) -> List[str]:
    return [c for c in numeric_columns(task) if c not in feature_names(task)]


def states_2013_2016(d: EDAData) -> pd.DataFrame:
    """Aceites, default e rejeitados por estado (só dados de treino).

    O nº de rejeitados é ESTIMADO a partir da amostra de 1% (contagem / 0,01).
    """
    acc = d.acc_1316
    states = acc.groupby("addr_state").agg(
        n_aceites=("id", "size"), montante_medio_aceites=("loan_amnt", "mean"))
    states["taxa_default_pct"] = d.train_clf.groupby("addr_state")[
        "target_class"].apply(lambda s: 100 * (s == 2).mean())
    rg = d.rejected.groupby("addr_state")
    states["n_rejeitados_est"] = rg.size() / REJECTED_SAMPLE_FRAC
    states["montante_medio_rejeitados"] = rg["amount_requested"].mean()
    states["taxa_aprovacao_pct"] = 100 * states["n_aceites"] / (
        states["n_aceites"] + states["n_rejeitados_est"])
    return states


def run_hypotheses(d: EDAData, random_state: int = 42,
                   sample_size: int = 100_000,
                   n_boot: int = 500) -> HypothesisTester:
    """Executa H1-H6 e aplica a correção de Holm."""
    ht = HypothesisTester(sample_size=sample_size, n_boot=n_boot,
                          random_state=random_state)
    clf = d.train_clf
    c0 = clf[clf["target_class"] == 0]
    c2 = clf[clf["target_class"] == 2]

    ht.mann_whitney(
        "H1", "Mutuários com DTI mais alto entram mais em default?",
        "A distribuição do DTI é igual em Default e Good standing.",
        "O DTI tende a ser maior em Default.",
        c2["dti"], c0["dti"], ("Default", "Good standing"), "greater",
        data=f"{len(clf):,} empréstimos do treino da classificação")

    two = clf[clf["target_class"] != 1]
    purpose = two["purpose"].astype(str)
    rare = purpose.value_counts(normalize=True) < 0.01
    purpose = purpose.where(~purpose.isin(rare[rare].index), "outras (<1%)")
    ht.chi2("H2", "A finalidade do empréstimo está associada ao default?",
            "Finalidade e desfecho (Default vs Good) são independentes.",
            "Existe associação entre finalidade e desfecho.",
            purpose, two["target_class"].map({0: "Good", 2: "Default"}),
            data="treino da classificação, sem a classe At risk; "
                 "finalidades com <1% agrupadas")

    ht.mann_whitney(
        "H3", "O montante pedido difere entre aceites e rejeitados?",
        "Montantes pedidos têm a mesma distribuição nos dois grupos.",
        "As distribuições diferem.",
        d.acc_1316["loan_amnt"], d.rejected["amount_requested"],
        ("Aceites", "Rejeitados"), "two-sided", data="pedidos 2013–2016")

    rej_w = d.rejected[(d.rejected["application_date"]
                        >= pd.Timestamp("2013-01-01"))
                       & (d.rejected["application_date"] < RISK_SCORE_CHANGE)]
    acc_w = d.acc_1316[d.acc_1316["issue_d"] < pd.Timestamp("2013-11-01")]
    ht.mann_whitney(
        "H4", "Candidatos com pontuação mais baixa são mais rejeitados?",
        "A pontuação tem a mesma distribuição em rejeitados e aceites.",
        "A pontuação dos rejeitados tende a ser menor.",
        rej_w["risk_score"],
        (acc_w["fico_range_low"] + acc_w["fico_range_high"]) / 2,
        ("Rejeitados", "Aceites"), "less",
        data="jan–out 2013, onde Risk_Score = FICO (escala comparável)")

    reg = d.train_reg
    ht.welch_t(
        "H5", "Empréstimos a 60 meses têm taxas mais altas?",
        "A taxa média é igual a 36 e a 60 meses.",
        "A taxa média é maior a 60 meses.",
        reg.loc[reg["term"] == 60, "int_rate"],
        reg.loc[reg["term"] == 36, "int_rate"],
        ("60 meses", "36 meses"), "greater", data="treino da regressão")

    ht.mann_whitney(
        "H6", "Mutuários em default têm FICO mais baixo?",
        "O FICO tem a mesma distribuição em Good standing e Default.",
        "O FICO tende a ser maior em Good standing.",
        c0["fico_range_low"], c2["fico_range_low"],
        ("Good standing", "Default"), "greater",
        data="treino da classificação")

    ht.apply_holm()
    return ht
