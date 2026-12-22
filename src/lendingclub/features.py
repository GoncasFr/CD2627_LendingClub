"""Engenharia de features (Fase 3) com elegibilidade por momento de previsão.

Cada feature é descrita por um FeatureSpec com tudo o que o enunciado pede:
colunas de origem, fórmula, razão, tratamento de omissos e elegibilidade
para a regressão (pré-precificação) e para a classificação (originação).
O catálogo é exportado como tabela para o relatório.

Todas as fórmulas são determinísticas, linha a linha: nenhuma aprende
estatísticas com os dados. Por isso o FeatureEngineer tem um fit() vazio e
pode ser usado dentro de um Pipeline do scikit-learn sem risco de leakage.
As transformações aprendidas (imputação, clipping, escalas) estão em
preprocessing.py.

Definições confirmadas no dicionário de dados da LendingClub:
    dti       pagamentos mensais de dívida EXCLUINDO hipoteca e o empréstimo
              pedido, a dividir pelo rendimento mensal declarado.
    dti_joint idem, com o rendimento conjunto dos co-mutuários.
    total_bal_ex_mort  saldo total de crédito excluindo hipoteca.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TASKS = ("regressao", "classificacao")

# Notas de grau da LendingClub (ordinais por construção: A melhor, G pior)
_GRADES = "ABCDEFG"
GRADE_MAP = {g: i + 1 for i, g in enumerate(_GRADES)}
SUB_GRADE_MAP = {f"{g}{k}": i * 5 + k
                 for i, g in enumerate(_GRADES) for k in range(1, 6)}


def safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    """Divisão que devolve NaN quando o denominador é omisso ou <= 0."""
    num = pd.to_numeric(num, errors="coerce").astype("float64")
    den = pd.to_numeric(den, errors="coerce").astype("float64")
    return num / den.where(den > 0)


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    sources: str
    formula: str
    rationale: str
    missing: str
    regressao: bool
    classificacao: bool
    func: Callable[[pd.DataFrame, str], pd.Series]


# ---------------------------------------------------------------------------
# Funções de cálculo (recebem o DataFrame já com income_eff e dti_eff)
# ---------------------------------------------------------------------------

def _loan_to_income(d, task):
    return safe_div(d["loan_amnt"], d["income_eff"])


def _disposable_income(d, task):
    return d["income_eff"] / 12 * (1 - d["dti_eff"] / 100)


def _nonmortgage_dti(d, task):
    return safe_div(d["total_bal_ex_mort"], d["income_eff"])


def _revol_to_income(d, task):
    return safe_div(d["revol_bal"], d["income_eff"])


def _mortgage_share(d, task):
    total = d["tot_cur_bal"].astype("float64")
    share = safe_div(total - d["total_bal_ex_mort"], total)
    share = share.where(total != 0, 0.0)   # sem dívida -> 0% hipoteca
    return share.clip(0, 1)


def _avg_revolving_balance(d, task):
    return safe_div(d["revol_bal"], d["num_op_rev_tl"])


def _avg_card_limit(d, task):
    lim = safe_div(d["total_bc_limit"], d["num_bc_tl"])
    return lim.where(d["num_bc_tl"] != 0, 0.0)   # sem cartões -> limite 0


def _open_to_total(d, task):
    return safe_div(d["open_acc"], d["total_acc"]).clip(0, 1)


def _recent_share(d, task):
    return safe_div(d["acc_open_past_24mths"], d["total_acc"]).clip(0, 1)


def _adverse_records(d, task):
    cols = ["pub_rec", "collections_12_mths_ex_med",
            "chargeoff_within_12_mths", "tax_liens"]
    return d[cols].astype("float64").sum(axis=1, min_count=1)


def _has_emp_title(d, task):
    t = d["emp_title"].astype("string").str.strip()
    return (t.notna() & (t != "")).astype("int8")


def _credit_history_years(d, task):
    # originação: relativa ao mês de emissão (enunciado, Secção 3)
    days = (d["issue_d"] - d["earliest_cr_line"]).dt.days
    return (days / 365.25).clip(lower=0)


def _revol_limit_to_income(d, task):
    return safe_div(d["total_rev_hi_lim"], d["income_eff"])


def _loan_to_revol_limit(d, task):
    return safe_div(d["loan_amnt"], d["total_rev_hi_lim"])


def _dti_post_loan(d, task):
    return d["dti_eff"] + 100 * safe_div(d["installment"], d["income_eff"] / 12)


def _installment_to_disposable(d, task):
    disp = _disposable_income(d, task)
    inst = d["installment"].astype("float64")
    # Se a prestação >= rendimento livre (ou este <= 0), o valor é 1:
    # "a prestação consome todo o rendimento livre".
    return (inst / np.maximum(disp, inst)).where(disp.notna() & inst.notna())


CATALOG: List[FeatureSpec] = [
    FeatureSpec("loan_to_income", "loan_amnt, rendimento efetivo",
                "loan_amnt / income_eff",
                "Peso do empréstimo face ao rendimento anual.",
                "Rendimento omisso -> omisso (imputado no pipeline).",
                True, True, _loan_to_income),
    FeatureSpec("nonmortgage_debt_to_income",
                "total_bal_ex_mort, rendimento efetivo",
                "total_bal_ex_mort / income_eff",
                "Endividamento sem garantia (sem hipoteca), o mais arriscado.",
                "Denominador omisso ou <= 0 -> omisso.",
                True, True, _nonmortgage_dti),
    FeatureSpec("revol_bal_to_income", "revol_bal, rendimento efetivo",
                "revol_bal / income_eff",
                "Dependência de crédito rotativo (cartões) face ao rendimento.",
                "Denominador omisso ou <= 0 -> omisso.",
                True, True, _revol_to_income),
    FeatureSpec("mortgage_debt_share", "tot_cur_bal, total_bal_ex_mort",
                "(tot_cur_bal - total_bal_ex_mort) / tot_cur_bal, em [0, 1]",
                "Fração da dívida que é hipoteca (com garantia): distingue "
                "proprietários endividados de quem depende de cartões.",
                "Sem dívida -> 0; omissos -> omisso.",
                True, True, _mortgage_share),
    FeatureSpec("avg_revolving_balance", "revol_bal, num_op_rev_tl",
                "revol_bal / num_op_rev_tl",
                "Saldo médio por conta rotativa aberta (concentração).",
                "0 contas abertas -> omisso.",
                True, True, _avg_revolving_balance),
    FeatureSpec("avg_card_limit", "total_bc_limit, num_bc_tl",
                "total_bc_limit / num_bc_tl",
                "Limites altos sinalizam confiança de outros credores.",
                "0 cartões -> 0; omissos -> omisso.",
                True, True, _avg_card_limit),
    FeatureSpec("open_to_total_acc_ratio", "open_acc, total_acc",
                "open_acc / total_acc, em [0, 1]",
                "Fração do historial de crédito que está ativa.",
                "Denominador omisso -> omisso.",
                True, True, _open_to_total),
    FeatureSpec("recent_accounts_share", "acc_open_past_24mths, total_acc",
                "acc_open_past_24mths / total_acc, em [0, 1]",
                "Abertura recente de muitas contas pode indicar aperto.",
                "Denominador omisso -> omisso.",
                True, True, _recent_share),
    FeatureSpec("adverse_records_total",
                "pub_rec, collections_12_mths_ex_med, "
                "chargeoff_within_12_mths, tax_liens",
                "soma das quatro contagens",
                "Indicador único de registos negativos prévios no bureau.",
                "Soma dos disponíveis; todos omissos -> omisso.",
                True, True, _adverse_records),
    FeatureSpec("has_emp_title", "emp_title",
                "1 se a profissão foi declarada, senão 0",
                "Substitui o texto livre de 512 mil valores (decisão D4).",
                "Nunca omisso.",
                True, True, _has_emp_title),
    FeatureSpec("credit_history_years", "issue_d, earliest_cr_line",
                "(issue_d - earliest_cr_line) em anos",
                "Idade do historial de crédito à data de emissão. Só na "
                "classificação: na regressão a versão possível seria "
                "mo_sin_old_rev_tl_op / 12, uma mera mudança de escala de uma "
                "coluna que já existe (diagnóstico D2).",
                "Origem omissa -> omisso.",
                False, True, _credit_history_years),
    FeatureSpec("revol_limit_to_income", "total_rev_hi_lim, rendimento efetivo",
                "total_rev_hi_lim / income_eff",
                "Crédito rotativo disponível face ao rendimento: acesso a "
                "crédito concedido por outros credores.",
                "Denominador omisso ou <= 0 -> omisso.",
                True, True, _revol_limit_to_income),
    FeatureSpec("loan_to_revol_limit", "loan_amnt, total_rev_hi_lim",
                "loan_amnt / total_rev_hi_lim",
                "Tamanho do empréstimo face às linhas de crédito que o "
                "cliente já tem (relevante na consolidação de dívida).",
                "Limite omisso ou 0 -> omisso.",
                True, True, _loan_to_revol_limit),
    FeatureSpec("dti_post_loan", "dti efetivo, installment, rendimento",
                "dti_eff + 100 * installment / (income_eff / 12)",
                "DTI incluindo a nova prestação (o dti original exclui-a).",
                "Rendimento omisso -> omisso.",
                False, True, _dti_post_loan),
    FeatureSpec("installment_to_disposable",
                "installment, rendimento e DTI efetivos",
                "installment / max(rendimento livre, installment), em (0, 1]",
                "Fração do rendimento livre consumida pela nova prestação; "
                "1 = consome tudo. O rendimento livre (rendimento/12 × "
                "(1 − DTI/100)) é calculado por dentro mas não é feature "
                "própria: tem correlação 0,97 com annual_inc (D2).",
                "Rendimento/DTI omisso -> omisso.",
                False, True, _installment_to_disposable),
]

# Colunas auxiliares criadas antes das features (também determinísticas)
HELPER_COLUMNS = ["is_joint", "term_60", "grade_num", "sub_grade_num"]


def catalog_frame(task: str | None = None) -> pd.DataFrame:
    """Tabela do catálogo (Tabela de features do relatório)."""
    rows = []
    for s in CATALOG:
        if task and not getattr(s, task):
            continue
        rows.append({
            "feature": s.name, "colunas_origem": s.sources,
            "formula": s.formula, "razao": s.rationale,
            "tratamento_omissos": s.missing,
            "regressao": "sim" if s.regressao else "não",
            "classificacao": "sim" if s.classificacao else "não",
        })
    return pd.DataFrame(rows)


def feature_names(task: str) -> List[str]:
    return [s.name for s in CATALOG if getattr(s, task)]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Transformer do scikit-learn que acrescenta as features da tarefa.

    Também resolve os pedidos conjuntos (regra fixa, não aprendida): nos
    pedidos individuais, annual_inc_joint e dti_joint recebem o valor
    individual ("o rendimento do agregado é o do próprio") e nunca zero.
    """

    def __init__(self, task: str = "regressao"):
        self.task = task

    def fit(self, X: pd.DataFrame, y=None):
        if self.task not in TASKS:
            raise ValueError(f"task deve ser um de {TASKS}")
        return self   # nada a aprender: tudo é determinístico

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        d = X.copy()
        is_joint = d["application_type"].astype("string").eq("Joint App")
        d["is_joint"] = is_joint.astype("int8")
        d.loc[~is_joint, "annual_inc_joint"] = d.loc[~is_joint, "annual_inc"]
        d.loc[~is_joint, "dti_joint"] = d.loc[~is_joint, "dti"]
        # Pedido conjunto sem valor conjunto registado (raro): recorre-se
        # ao valor individual em vez de deixar o rácio indefinido.
        d["income_eff"] = d["annual_inc_joint"].astype("float64").fillna(
            d["annual_inc"].astype("float64"))
        d["dti_eff"] = d["dti_joint"].astype("float64").fillna(
            d["dti"].astype("float64"))
        d["term_60"] = (pd.to_numeric(d["term"], errors="coerce") == 60
                        ).astype("int8")
        if self.task == "classificacao":
            d["grade_num"] = d["grade"].map(GRADE_MAP).astype("float64")
            d["sub_grade_num"] = d["sub_grade"].map(SUB_GRADE_MAP).astype(
                "float64")
            for raw, num in (("grade", "grade_num"),
                             ("sub_grade", "sub_grade_num")):
                unknown = d[raw].notna() & d[num].isna()
                if unknown.any():
                    raise ValueError(
                        f"Valores de {raw} desconhecidos: "
                        f"{sorted(d.loc[unknown, raw].unique())[:5]}")
            if "verification_status_joint" in d.columns:
                d["verification_status_joint"] = (
                    d["verification_status_joint"].astype("object")
                    .where(is_joint, "Não aplicável"))
        for spec in CATALOG:
            if getattr(spec, self.task):
                d[spec.name] = spec.func(d, self.task)
        return d.drop(columns=["income_eff", "dti_eff"])
