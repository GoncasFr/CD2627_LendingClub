"""Matriz de elegibilidade das colunas por tarefa (decisões D2, D4, D5).

Para cada uma das 151 colunas do ficheiro accepted, esta classe responde:
    - a que grupo pertence (leakage, bureau, preço, ...);
    - se pode ser preditor na REGRESSÃO (momento pré-precificação);
    - se pode ser preditor na CLASSIFICAÇÃO (momento da originação);
    - que papel tem (preditor, alvo, data de partição, só para derivar
      features, só para análise de equidade, ou excluída);
    - porquê (texto que vai diretamente para a tabela do relatório).

É a ÚNICA fonte de verdade: o relatório (tabela exportada) e os modelos
(listas de colunas) usam esta mesma classe, por isso não podem divergir.
Se o ficheiro tiver uma coluna que não está aqui classificada, o código
pára com erro: nenhuma coluna entra "por acaso".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

import pandas as pd

# Papéis possíveis de uma coluna
FEATURE = "preditor"
TARGET = "alvo"
SPLIT_DATE = "data_particao"
DERIVE_ONLY = "so_para_derivar"
FAIRNESS = "equidade_e_clustering"
EXCLUDED = "excluida"


@dataclass(frozen=True)
class ColumnRule:
    grupo: str
    regressao: bool
    classificacao: bool
    papel: str
    motivo: str


def _rule(cols: Iterable[str], **kw) -> Dict[str, ColumnRule]:
    return {c: ColumnRule(**kw) for c in cols}


# ---------------------------------------------------------------------------
# Grupos de colunas (listas explícitas: nada é decidido por adivinhação)
# ---------------------------------------------------------------------------

LEAKAGE = [
    "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv",
    "total_rec_prncp", "total_rec_int", "total_rec_late_fee", "recoveries",
    "collection_recovery_fee", "last_pymnt_d", "last_pymnt_amnt",
    "next_pymnt_d", "last_credit_pull_d", "last_fico_range_high",
    "last_fico_range_low", "hardship_flag", "hardship_type",
    "hardship_reason", "hardship_status", "deferral_term", "hardship_amount",
    "hardship_start_date", "hardship_end_date", "payment_plan_start_date",
    "hardship_length", "hardship_dpd", "hardship_loan_status",
    "orig_projected_additional_accrued_interest",
    "hardship_payoff_balance_amount", "hardship_last_payment_amount",
    "debt_settlement_flag", "debt_settlement_flag_date", "settlement_status",
    "settlement_date", "settlement_amount", "settlement_percentage",
    "settlement_term",
]

ADMIN = ["id", "member_id", "url", "desc", "policy_code", "pymnt_plan",
         "title"]

PROCESS = ["funded_amnt", "funded_amnt_inv", "initial_list_status",
           "disbursement_method"]

PRICING = ["grade", "sub_grade", "int_rate", "installment"]

APPLICATION = ["loan_amnt", "term", "purpose", "home_ownership",
               "annual_inc", "emp_length", "dti"]

# Historial de bureau disponível desde 2013 (completo a partir dessa data)
BUREAU = [
    "fico_range_low", "fico_range_high", "delinq_2yrs", "inq_last_6mths",
    "open_acc", "total_acc", "pub_rec", "pub_rec_bankruptcies", "mort_acc",
    "revol_bal", "revol_util", "tot_cur_bal", "tot_hi_cred_lim", "bc_util",
    "bc_open_to_buy", "mo_sin_old_rev_tl_op", "num_actv_rev_tl",
    "pct_tl_nvr_dlq", "tax_liens", "collections_12_mths_ex_med",
    "chargeoff_within_12_mths", "acc_now_delinq", "tot_coll_amt",
    "mths_since_last_delinq", "mths_since_last_record",
    "mths_since_last_major_derog", "total_rev_hi_lim",
    "acc_open_past_24mths", "avg_cur_bal", "delinq_amnt",
    "mo_sin_old_il_acct", "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl",
    "mths_since_recent_bc", "mths_since_recent_bc_dlq",
    "mths_since_recent_inq", "mths_since_recent_revol_delinq",
    "num_accts_ever_120_pd", "num_actv_bc_tl", "num_bc_sats", "num_bc_tl",
    "num_il_tl", "num_op_rev_tl", "num_rev_accts", "num_rev_tl_bal_gt_0",
    "num_sats", "num_tl_120dpd_2m", "num_tl_30dpd", "num_tl_90g_dpd_24m",
    "num_tl_op_past_12m", "percent_bc_gt_75", "total_bal_ex_mort",
    "total_bc_limit", "total_il_high_credit_limit",
]

# Bloco B: só existe a partir de 2016 (D2)
BLOCK_B = [
    "open_acc_6m", "open_act_il", "open_il_12m", "open_il_24m",
    "mths_since_rcnt_il", "total_bal_il", "il_util", "open_rv_12m",
    "open_rv_24m", "max_bal_bc", "all_util", "inq_fi", "total_cu_tl",
    "inq_last_12m",
]

SEC_APP = [
    "revol_bal_joint", "sec_app_fico_range_low", "sec_app_fico_range_high",
    "sec_app_earliest_cr_line", "sec_app_inq_last_6mths", "sec_app_mort_acc",
    "sec_app_open_acc", "sec_app_revol_util", "sec_app_open_act_il",
    "sec_app_num_rev_accts", "sec_app_chargeoff_within_12_mths",
    "sec_app_collections_12_mths_ex_med",
    "sec_app_mths_since_last_major_derog",
]

JOINT = ["application_type", "annual_inc_joint", "dti_joint"]


def _build_rules() -> Dict[str, ColumnRule]:
    r: Dict[str, ColumnRule] = {}
    r.update(_rule(
        LEAKAGE, grupo="leakage_pos_originacao", regressao=False,
        classificacao=False, papel=EXCLUDED,
        motivo="Informação posterior à originação (pagamentos, cobranças, "
               "hardship, settlement); proibida pelo enunciado."))
    r.update(_rule(
        ADMIN, grupo="administrativa", regressao=False, classificacao=False,
        papel=EXCLUDED,
        motivo="Identificador, texto livre, constante ou redundante com "
               "purpose; sem valor preditivo legítimo."))
    r.update(_rule(
        PROCESS, grupo="processo_de_financiamento", regressao=False,
        classificacao=False, papel=EXCLUDED,
        motivo="Depende do processo de financiamento; disponibilidade no "
               "momento de previsão incerta (enunciado: excluir)."))
    r.update(_rule(
        PRICING, grupo="preco_atribuido", regressao=False,
        classificacao=True, papel=FEATURE,
        motivo="Fixado pela plataforma na precificação: proibido na "
               "regressão (trivializa/inverte int_rate), permitido após "
               "precificação na classificação."))
    r.update(_rule(
        APPLICATION, grupo="candidatura", regressao=True, classificacao=True,
        papel=FEATURE,
        motivo="Declarado pelo candidato no pedido; disponível antes da "
               "precificação."))
    r.update(_rule(
        BUREAU, grupo="historial_bureau", regressao=True, classificacao=True,
        papel=FEATURE,
        motivo="Historial de crédito anterior ao pedido; completo desde 2013 "
               "(D1). Nomes com 'delinq' descrevem o passado, não o "
               "desfecho deste empréstimo."))
    r.update(_rule(
        BLOCK_B, grupo="bureau_bloco_B_2016", regressao=False,
        classificacao=False, papel=EXCLUDED,
        motivo="Só recolhido a partir de 2016; incluí-lo obrigaria a cortar "
               "a coorte (D2)."))
    r.update(_rule(
        SEC_APP, grupo="segundo_mutuario_2017", regressao=False,
        classificacao=False, papel=EXCLUDED,
        motivo="Só recolhido a partir de 2017 e apenas em pedidos conjuntos "
               "(D2)."))
    r.update(_rule(
        JOINT, grupo="pedido_conjunto", regressao=True, classificacao=True,
        papel=FEATURE,
        motivo="Disponível na candidatura. Nos pedidos individuais o omisso "
               "significa 'não aplicável' (nunca substituído por zero)."))
    r["verification_status"] = ColumnRule(
        "verificacao", False, True, FEATURE,
        "A verificação de rendimento pode ocorrer depois da precificação: "
        "excluída na regressão, permitida na originação (D5).")
    r["verification_status_joint"] = ColumnRule(
        "verificacao", False, True, FEATURE,
        "Igual a verification_status, para pedidos conjuntos (D5).")
    r["loan_status"] = ColumnRule(
        "alvo", False, False, TARGET,
        "Define o alvo da classificação; nunca é preditor.")
    r["issue_d"] = ColumnRule(
        "data", False, False, SPLIT_DATE,
        "Mês de financiamento: usado para coortes e partições temporais, "
        "não como preditor.")
    r["earliest_cr_line"] = ColumnRule(
        "data", False, False, DERIVE_ONLY,
        "Data bruta; usada apenas para derivar a idade do historial na "
        "classificação (relativa a issue_d).")
    r["addr_state"] = ColumnRule(
        "geografia_sensivel", False, False, FAIRNESS,
        "Proxy geográfico sensível: fora dos modelos; usado na análise de "
        "equidade e no clustering de estados (D4).")
    r["zip_code"] = ColumnRule(
        "geografia_sensivel", False, False, EXCLUDED,
        "Proxy geográfico sensível de alta cardinalidade (956 valores) (D4).")
    r["emp_title"] = ColumnRule(
        "texto_livre", False, False, DERIVE_ONLY,
        "512 mil valores de texto livre: só se deriva a flag has_emp_title "
        "(D4).")
    return r


class ColumnEligibility:
    """Consulta e exporta a matriz de elegibilidade."""

    TASKS = ("regressao", "classificacao")

    def __init__(self) -> None:
        self.rules = _build_rules()

    # -- validação -----------------------------------------------------------
    def check_covers(self, columns: Iterable[str]) -> None:
        """Garante que todas as colunas do ficheiro estão classificadas."""
        unknown = [c for c in columns if c not in self.rules]
        if unknown:
            raise ValueError(
                "Colunas sem regra de elegibilidade (classificar em "
                f"eligibility.py antes de continuar): {unknown}"
            )

    # -- consultas -----------------------------------------------------------
    def features_for(self, task: str) -> List[str]:
        """Colunas originais que podem ser preditores na tarefa indicada."""
        if task not in self.TASKS:
            raise ValueError(f"Tarefa desconhecida: {task}. Use {self.TASKS}")
        return [c for c, r in self.rules.items()
                if getattr(r, task) and r.papel == FEATURE]

    def columns_to_load(self) -> List[str]:
        """Colunas a ler do CSV: preditores de qualquer tarefa + alvo +
        datas + colunas usadas para derivar features ou para equidade."""
        keep_roles = {FEATURE, TARGET, SPLIT_DATE, DERIVE_ONLY, FAIRNESS}
        cols = [c for c, r in self.rules.items() if r.papel in keep_roles]
        return ["id"] + cols  # id mantém-se para rastreabilidade

    def is_allowed(self, column: str, task: str) -> bool:
        r = self.rules[column]
        return bool(getattr(r, task)) and r.papel == FEATURE

    # -- exportação para o relatório ----------------------------------------
    def to_frame(self, column_order: Iterable[str] | None = None) -> pd.DataFrame:
        order = (list(column_order) if column_order is not None
                 else list(self.rules))
        rows = []
        for c in order:
            r = self.rules[c]
            rows.append({
                "coluna": c, "grupo": r.grupo, "papel": r.papel,
                "regressao": "sim" if r.regressao else "não",
                "classificacao": "sim" if r.classificacao else "não",
                "motivo": r.motivo,
            })
        return pd.DataFrame(rows)

    def summary(self) -> pd.DataFrame:
        """Contagem de colunas por grupo e por tarefa (tabela-resumo)."""
        df = self.to_frame()
        return (
            df.groupby("grupo")
            .agg(n_colunas=("coluna", "size"),
                 regressao=("regressao", lambda s: (s == "sim").sum()),
                 classificacao=("classificacao",
                                lambda s: (s == "sim").sum()))
            .sort_values("n_colunas", ascending=False)
        )
