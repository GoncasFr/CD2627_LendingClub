"""Pipelines de pré-processamento por tarefa (transformações APRENDIDAS).

build_preprocessor(task) devolve um Pipeline do scikit-learn:

    FeatureEngineer  (determinístico: features novas, pedidos conjuntos)
          |
    ColumnTransformer, um ramo por tipo de coluna:
      nunca      mths_since_*  -> flag "nunca aconteceu" + máximo do treino
      montantes  montantes e rácios muito assimétricos:
                 log(1+x) -> mediana -> clipping p0.5/p99.5 -> z-score
      contagens  log(1+x) -> mediana -> z-score (sem clipping: são quase
                 sempre 0 e o clipping apagaria os casos positivos)
      continuas  mediana -> clipping p0.5/p99.5 -> z-score
      flags      passam tal como estão (0/1)
      omissos    flag de omisso para as colunas com omissos no treino
      categorias categoria "Desconhecido" -> one-hot (raras agrupadas)

Tudo o que é "aprendido" (medianas, máximos, percentis, médias, desvios,
categorias) é estimado em fit() e só com os dados passados a fit(). Dentro
de cross_validate/GridSearchCV isto acontece em cada fold, exatamente como
o enunciado exige ("fit imputers, scalers, encoders ... only on the
training portion").

COLUMN_PLAN declara explicitamente o destino de CADA coluna elegível
(usada num ramo, substituída por uma versão derivada, ou descartada com
motivo). Um teste garante que nenhuma coluna elegível fica esquecida e que
nenhuma coluna não elegível entra no modelo.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .features import FeatureEngineer, feature_names

# ---------------------------------------------------------------------------
# Transformers próprios
# ---------------------------------------------------------------------------


class QuantileClipper(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Limita cada coluna aos percentis [lower, upper] APRENDIDOS no treino.

    Substitui os limites arbitrários da versão antiga (ex.: 3,0) por limites
    estimados nos dados de treino de cada fold.
    """

    def __init__(self, lower: float = 0.005, upper: float = 0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        if hasattr(X, "columns"):        # preserva os nomes das colunas
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X = np.asarray(X, dtype="float64")
        self.n_features_in_ = X.shape[1]
        self.low_ = np.nanquantile(X, self.lower, axis=0)
        self.high_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype="float64"), self.low_, self.high_)


class NeverEventImputer(BaseEstimator, TransformerMixin):
    """Para colunas "meses desde o último X", onde omisso = nunca aconteceu.

    Para cada coluna devolve duas: o valor (omisso preenchido com o MÁXIMO
    do treino, i.e. "há muito tempo") e a flag <coluna>_never (1 = nunca).
    Imputar a mediana seria errado: diria que quem nunca teve um atraso
    teve um há ~31 meses.
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X).astype("float64")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.fill_ = X.max(axis=0).fillna(0).to_numpy()
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_).astype("float64")
        never = X.isna().astype("float64").to_numpy()
        values = X.fillna(pd.Series(self.fill_, index=X.columns)).to_numpy()
        return np.hstack([values, never])

    def get_feature_names_out(self, input_features=None):
        cols = list(self.feature_names_in_)
        return np.asarray(cols + [f"{c}_never" for c in cols], dtype=object)


def _log1p_nonneg(X):
    return np.log1p(np.clip(np.asarray(X, dtype="float64"), 0, None))


# ---------------------------------------------------------------------------
# Plano de colunas: destino explícito de cada coluna elegível
# ---------------------------------------------------------------------------

NEVER = ["mths_since_last_delinq", "mths_since_last_record",
         "mths_since_last_major_derog", "mths_since_recent_bc_dlq",
         "mths_since_recent_revol_delinq", "mths_since_recent_inq"]

MONEY = ["loan_amnt", "annual_inc", "annual_inc_joint", "revol_bal",
         "tot_cur_bal", "tot_hi_cred_lim", "total_rev_hi_lim", "avg_cur_bal",
         "bc_open_to_buy", "total_bal_ex_mort", "total_bc_limit",
         "total_il_high_credit_limit", "avg_revolving_balance",
         "avg_card_limit", "revol_limit_to_income", "loan_to_revol_limit"]

COUNTS = ["delinq_2yrs", "inq_last_6mths", "open_acc", "total_acc", "pub_rec",
          "pub_rec_bankruptcies", "mort_acc", "num_actv_rev_tl", "tax_liens",
          "collections_12_mths_ex_med", "chargeoff_within_12_mths",
          "acc_now_delinq", "acc_open_past_24mths", "num_accts_ever_120_pd",
          "num_actv_bc_tl", "num_bc_sats", "num_bc_tl", "num_il_tl",
          "num_op_rev_tl", "num_rev_accts", "num_rev_tl_bal_gt_0", "num_sats",
          "num_tl_120dpd_2m", "num_tl_30dpd", "num_tl_90g_dpd_24m",
          "num_tl_op_past_12m", "tot_coll_amt", "delinq_amnt",
          "adverse_records_total"]

CONTINUOUS = ["dti", "dti_joint", "revol_util", "bc_util", "percent_bc_gt_75",
              "pct_tl_nvr_dlq", "fico_range_low", "emp_length_years",
              "mo_sin_old_il_acct", "mo_sin_old_rev_tl_op",
              "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl",
              "mths_since_recent_bc", "loan_to_income",
              "nonmortgage_debt_to_income",
              "revol_bal_to_income", "mortgage_debt_share",
              "open_to_total_acc_ratio", "recent_accounts_share"]

FLAGS = ["is_joint", "term_60", "has_emp_title"]

CATEGORICAL = ["purpose", "home_ownership"]

# Só na classificação (permitidas após a precificação / na originação)
CLF_MONEY = ["installment"]
CLF_CONTINUOUS = ["int_rate", "grade_num", "sub_grade_num", "dti_post_loan",
                  "installment_to_disposable", "credit_history_years"]
CLF_CATEGORICAL = ["verification_status", "verification_status_joint"]

# Colunas elegíveis substituídas por uma versão derivada (mesma informação)
REPLACED = {
    "term": "term_60 (flag 60 meses)",
    "emp_length": "emp_length_years (anos, numérica)",
    "application_type": "is_joint (flag)",
    "grade": "grade_num (ordinal A=1..G=7)",
    "sub_grade": "sub_grade_num (ordinal A1=1..G5=35)",
}
# Colunas elegíveis descartadas, com motivo
DROPPED = {
    "fico_range_high": "Redundante: é sempre fico_range_low + 4.",
}


def column_plan(task: str) -> Dict[str, List[str]]:
    """Colunas de cada ramo do pipeline para a tarefa."""
    plan = {
        "nunca": list(NEVER),
        "montantes": list(MONEY),
        "contagens": list(COUNTS),
        "continuas": list(CONTINUOUS),
        "flags": list(FLAGS),
        "categorias": list(CATEGORICAL),
    }
    if task == "classificacao":
        plan["montantes"] += CLF_MONEY
        plan["continuas"] += CLF_CONTINUOUS
        plan["categorias"] += CLF_CATEGORICAL
    return plan


def model_input_columns(task: str) -> List[str]:
    return [c for cols in column_plan(task).values() for c in cols]


# ---------------------------------------------------------------------------
# Construção do pipeline
# ---------------------------------------------------------------------------

def build_preprocessor(task: str, clip_lower: float = 0.005,
                       clip_upper: float = 0.995) -> Pipeline:
    """Pipeline completo: features + pré-processamento aprendido."""
    plan = column_plan(task)
    numeric_for_missing = (plan["montantes"] + plan["contagens"]
                           + plan["continuas"])

    def clipper():
        return QuantileClipper(clip_lower, clip_upper)

    def log():
        return FunctionTransformer(_log1p_nonneg,
                                   feature_names_out="one-to-one")

    columns = ColumnTransformer(
        transformers=[
            ("nunca", Pipeline([("imputar", NeverEventImputer()),
                                ("escalar", StandardScaler())]),
             plan["nunca"]),
            ("montantes", Pipeline([("log", log()),
                                    ("imputar", SimpleImputer(strategy="median")),
                                    ("clip", clipper()),
                                    ("escalar", StandardScaler())]),
             plan["montantes"]),
            ("contagens", Pipeline([("log", log()),
                                    ("imputar", SimpleImputer(strategy="median")),
                                    ("escalar", StandardScaler())]),
             plan["contagens"]),
            ("continuas", Pipeline([("imputar", SimpleImputer(strategy="median")),
                                    ("clip", clipper()),
                                    ("escalar", StandardScaler())]),
             plan["continuas"]),
            ("flags", "passthrough", plan["flags"]),
            ("omissos", MissingIndicator(features="missing-only",
                                         error_on_new=False),
             numeric_for_missing),
            ("categorias", Pipeline([
                ("imputar", SimpleImputer(strategy="constant",
                                          fill_value="Desconhecido")),
                ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                         min_frequency=0.005,
                                         sparse_output=False))]),
             plan["categorias"]),
        ],
        remainder="drop",            # tudo o que não está no plano é ignorado
        verbose_feature_names_out=True,
    )
    pipe = Pipeline([("features", FeatureEngineer(task=task)),
                     ("colunas", columns)])
    columns.set_output(transform="pandas")
    return pipe


def plan_table(task: str) -> pd.DataFrame:
    """Destino de cada coluna (para o relatório)."""
    rows = []
    for branch, cols in column_plan(task).items():
        for c in cols:
            origem = "feature nova" if c in feature_names(task) else (
                "derivada" if c in ("is_joint", "term_60", "grade_num",
                                    "sub_grade_num", "emp_length_years")
                else "original")
            rows.append({"coluna": c, "ramo": branch, "origem": origem})
    for c, why in REPLACED.items():
        if task == "regressao" and c in ("grade", "sub_grade"):
            continue
        rows.append({"coluna": c, "ramo": "substituida", "origem": why})
    for c, why in DROPPED.items():
        rows.append({"coluna": c, "ramo": "descartada", "origem": why})
    return pd.DataFrame(rows)
