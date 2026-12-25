"""Fase 6: usar os modelos gravados para prever empréstimos novos.

Peças
-----
InputSchema
    Que colunas cada modelo aceita, quais são obrigatórias e quais são
    PROIBIDAS no momento da previsão. Vem da matriz de elegibilidade
    (eligibility.py), a mesma fonte de verdade do treino.
LoanScorer
    Carrega o pré-processamento e o modelo gravados pelo run_models.py e
    aplica a um empréstimo novo exatamente o mesmo caminho do treino:
        dados brutos -> parsing (AcceptedLoader.parse) -> regras de valor
        (DeterministicCleaner) -> pipeline gravado (features + transformações
        aprendidas no treino) -> modelo.
    Aceita os dados tal como vêm do ficheiro da LendingClub (" 36 months",
    "13.5%", "Aug-2003", "10+ years") ou já convertidos.
build_model_card
    Ficha técnica de cada modelo de produção (entradas, pré-processamento,
    desempenho, limites, versões), em JSON e em Markdown.

Momentos de previsão (D3, D16)
-----------------------------
- Regressão: PRÉ-PRECIFICAÇÃO. A candidatura foi submetida, mas a
  LendingClub ainda não atribuiu grau nem taxa. O modelo estima a taxa a
  partir do perfil do candidato. Grau, sub-grau, taxa, prestação e
  verificação de rendimento são PROIBIDOS.
- Classificação: CONCESSÃO. Depois da precificação (grau, taxa e prestação
  conhecidos), antes do financiamento. O modelo estima a probabilidade de
  cada desfecho. Tudo o que é posterior (pagamentos, cobranças, estado do
  empréstimo) é PROIBIDO.
"""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

import joblib
import numpy as np
import pandas as pd

from .cleaning import DeterministicCleaner, ReplacementLog
from .config import CLASS_NAMES, Paths
from .eligibility import FEATURE, TARGET, ColumnEligibility
from .evaluation import aligned_proba
from .parsing import (parse_emp_length, parse_month_year, parse_percent,
                      parse_term_months)
from .preprocessing import DROPPED, build_preprocessor, column_plan

TASKS = ("regressao", "classificacao")
TASK_EN = {"regressao": "regression", "classificacao": "classification"}
LABELS = [0, 1, 2]

# Modelos escolhidos para produção (D16)
PRODUCTION = {"regressao": "hgb", "classificacao": "logistica"}

PREDICTION_POINT = {
    "regressao": "Pré-precificação: candidatura submetida, antes de a "
                 "LendingClub atribuir grau e taxa de juro.",
    "classificacao": "Concessão: depois da precificação (grau, sub-grau, "
                     "taxa e prestação conhecidos) e antes do "
                     "financiamento.",
}

# Mínimo indispensável: sem isto o pedido não está completo. O resto pode
# faltar (é imputado como no treino), mas fica registado como aviso.
REQUIRED = {
    "regressao": ["loan_amnt", "term", "annual_inc", "dti", "purpose",
                  "home_ownership", "fico_range_low"],
}
REQUIRED["classificacao"] = REQUIRED["regressao"] + [
    "grade", "sub_grade", "int_rate", "installment"]

# Colunas que não são preditores mas são precisas para derivar features
DERIVE = {"regressao": ["emp_title"],
          "classificacao": ["emp_title", "earliest_cr_line", "issue_d"]}

JOINT_ONLY = {"annual_inc_joint", "dti_joint", "verification_status_joint"}
NEVER_COLUMNS = set(column_plan("regressao")["nunca"])
CATEGORICAL_INPUTS = {"purpose", "home_ownership", "application_type",
                      "verification_status", "verification_status_joint",
                      "grade", "sub_grade", "emp_title", "emp_length"}
DATE_INPUTS = {"earliest_cr_line", "issue_d"}
PERCENT_INPUTS = {"int_rate", "revol_util"}


def _versions() -> Dict[str, str]:
    import sklearn
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__}


# ---------------------------------------------------------------------------
# Esquema de entrada
# ---------------------------------------------------------------------------

@dataclass
class InputCheck:
    """Resultado da validação de um lote de pedidos."""

    em_falta_obrigatorias: List[str] = field(default_factory=list)
    em_falta_opcionais: List[str] = field(default_factory=list)
    proibidas_presentes: List[str] = field(default_factory=list)
    ignoradas: List[str] = field(default_factory=list)
    invalidas: List[str] = field(default_factory=list)
    # aviso, não erro: o pedido é pontuado, mas fora do domínio do treino
    fora_do_dominio: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.em_falta_obrigatorias or self.proibidas_presentes
                    or self.invalidas)

    def summary(self, only_problems: bool = False) -> str:
        parts = []
        for name, items in asdict(self).items():
            if only_problems and name in ("em_falta_opcionais", "ignoradas",
                                          "fora_do_dominio"):
                continue
            if items:
                shown = ", ".join(items[:8]) + (" ..." if len(items) > 8
                                                else "")
                parts.append(f"{name.replace('_', ' ')} ({len(items)}): "
                             f"{shown}")
        return "; ".join(parts) if parts else "sem problemas"


class InputSchema:
    """Colunas aceites, obrigatórias e proibidas de cada modelo."""

    def __init__(self, task: str):
        if task not in TASKS:
            raise ValueError(f"Tarefa desconhecida: {task}. Use {TASKS}")
        self.task = task
        el = ColumnEligibility()
        self.allowed = el.features_for(task) + DERIVE[task]
        self.required = list(REQUIRED[task])
        # opcionais: as que o pipeline usa (fico_range_high é descartada)
        self.optional = [c for c in self.allowed
                         if c not in self.required and c not in DROPPED]
        # Proibidas: o alvo, a informação posterior à originação e os
        # preditores que só são legítimos na OUTRA tarefa (ex.: a taxa na
        # regressão). As restantes colunas do ficheiro são só ignoradas.
        forbidden = [c for c, r in el.rules.items()
                     if c not in self.allowed and (
                         r.papel == TARGET
                         or r.grupo == "leakage_pos_originacao"
                         or r.papel == FEATURE)]
        # primeiro as mais "tentadoras" (preço na regressão), depois o alvo
        rank = {FEATURE: 0, TARGET: 1}
        self.forbidden = sorted(forbidden, key=lambda c: (
            rank.get(el.rules[c].papel, 2), c))

    def check(self, df: pd.DataFrame) -> InputCheck:
        cols = set(df.columns)
        chk = InputCheck()
        # emp_length pode chegar já convertido em anos
        alias = {"emp_length": "emp_length_years"}
        for c in self.required:
            if c not in cols or df[c].isna().all():
                chk.em_falta_obrigatorias.append(c)
            elif df[c].isna().any():
                chk.invalidas.append(f"{c} omisso em "
                                     f"{int(df[c].isna().sum())} pedido(s)")
        # nos pedidos individuais, as colunas do pedido conjunto não se aplicam
        joint = ("application_type" in cols and df["application_type"]
                 .astype("string").eq("Joint App").any())
        for c in self.optional:
            if c in JOINT_ONLY and not joint:
                continue
            if c in NEVER_COLUMNS:   # omisso = "nunca aconteceu" (informativo)
                continue
            if c not in cols and alias.get(c) not in cols:
                chk.em_falta_opcionais.append(c)
        chk.proibidas_presentes = [c for c in self.forbidden if c in cols
                                   and df[c].notna().any()]
        known = set(self.allowed) | set(self.forbidden) | {
            "id", "emp_length_years"}
        chk.ignoradas = sorted(cols - known)
        return chk

    def to_frame(self) -> pd.DataFrame:
        el = ColumnEligibility()
        rows = []
        for c in self.allowed:
            r = el.rules[c]
            rows.append({"coluna": c, "obrigatoria": c in self.required,
                         "grupo": r.grupo, "papel": r.papel})
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Previsão
# ---------------------------------------------------------------------------

class LoanScorer:
    """Previsão para empréstimos novos com os modelos gravados.

    Exemplo
    -------
    >>> s = LoanScorer.load("classificacao", Path("outputs/models/classificacao"))
    >>> s.predict({"loan_amnt": 10000, "term": " 36 months", ...})
    """

    def __init__(self, task: str, preprocessor, model, model_name: str,
                 card: Optional[dict] = None):
        self.task = task
        self.preprocessor = preprocessor
        self.model = model
        self.model_name = model_name
        self.card = card or {}
        self.schema = InputSchema(task)
        self._cleaner = DeterministicCleaner(ReplacementLog())

    # -- carregar --------------------------------------------------------
    @classmethod
    def load(cls, task: str, model_dir: Path,
             model_name: Optional[str] = None) -> "LoanScorer":
        """A partir de outputs/models/<tarefa>/ (gravado pelo run_models)."""
        model_dir = Path(model_dir)
        name = model_name or PRODUCTION[task]
        pre = joblib.load(model_dir / "preprocessador.joblib")
        model = joblib.load(model_dir / f"modelo_{name}.joblib")
        card_path = model_dir / f"ficha_{name}.json"
        card = (json.loads(card_path.read_text(encoding="utf-8"))
                if card_path.exists() else None)
        return cls(task, pre, model, name, card)

    @classmethod
    def from_package(cls, package_dir: Path, task: str) -> "LoanScorer":
        """A partir do pacote de produção (pasta <pacote>/<tarefa>/)."""
        d = Path(package_dir) / task
        card = json.loads((d / "ficha.json").read_text(encoding="utf-8"))
        return cls(task, joblib.load(d / "preprocessador.joblib"),
                   joblib.load(d / "modelo.joblib"), card["modelo"], card)

    # -- preparar os dados ------------------------------------------------
    def standardize(self, data: Union[dict, List[dict], pd.DataFrame],
                    today: Optional[pd.Timestamp] = None) -> pd.DataFrame:
        """Põe os pedidos no formato dos dados processados do treino."""
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        elif isinstance(data, list):
            df = pd.DataFrame(data)
        else:
            df = data.copy()
        df = df.replace({"": np.nan})
        if "term" in df and not pd.api.types.is_numeric_dtype(df["term"]):
            df["term"] = parse_term_months(df["term"])
        for c in PERCENT_INPUTS & set(df.columns):
            df[c] = parse_percent(df[c])
        if "emp_length" in df and "emp_length_years" not in df:
            df["emp_length_years"] = parse_emp_length(df["emp_length"])
        for c in DATE_INPUTS & set(df.columns):
            if not pd.api.types.is_datetime64_any_dtype(df[c]):
                parsed = parse_month_year(df[c])
                rest = parsed.isna() & df[c].notna()
                if rest.any():   # outros formatos (ex.: "2009-03-01")
                    parsed[rest] = pd.to_datetime(df.loc[rest, c],
                                                  errors="coerce")
                df[c] = parsed
        if self.task == "classificacao" and "issue_d" not in df:
            # pedido novo: a "data de emissão" é o mês corrente
            now = today if today is not None else pd.Timestamp(date.today())
            df["issue_d"] = now.to_period("M").to_timestamp()
        if "application_type" not in df:
            df["application_type"] = "Individual"
        df["application_type"] = df["application_type"].fillna("Individual")
        numeric = [c for c in self.schema.allowed + ["emp_length_years"]
                   if c in df and c not in CATEGORICAL_INPUTS | DATE_INPUTS]
        for c in numeric:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = self._cleaner.apply_value_rules(df)
        # colunas que faltam entram como omissas (imputadas pelo pipeline)
        for c in self.schema.allowed + ["emp_length_years"]:
            if c not in df:
                df[c] = np.nan
        return df

    def check(self, data) -> InputCheck:
        """Valida os pedidos (antes de qualquer conversão)."""
        df = (pd.DataFrame([data]) if isinstance(data, dict)
              else pd.DataFrame(data) if isinstance(data, list) else data)
        chk = self.schema.check(df)
        if self.task == "classificacao":
            from .features import GRADE_MAP, SUB_GRADE_MAP
            for c, valid in (("grade", GRADE_MAP), ("sub_grade",
                                                    SUB_GRADE_MAP)):
                if c in df:
                    bad = df[c].dropna()[~df[c].dropna().isin(valid)]
                    if len(bad):
                        chk.invalidas.append(
                            f"{c} desconhecido: {sorted(bad.unique())[:3]}")
        if "loan_amnt" in df:
            amt = pd.to_numeric(df["loan_amnt"], errors="coerce")
            if (amt <= 0).any():
                chk.invalidas.append("loan_amnt tem de ser positivo")
        if self.domain and chk.ok:
            flags = domain_flags(self.standardize(df), self.domain)
            chk.fora_do_dominio = [f"pedido {i}: {f}" for i, f in
                                   enumerate(flags) if f]
        return chk

    @property
    def domain(self) -> Optional[dict]:
        """Domínio de validade (gravado na ficha técnica)."""
        return self.card.get("dominio_de_validade")

    def transform(self, data, today=None) -> np.ndarray:
        df = self.standardize(data, today)
        return self.preprocessor.transform(df).astype(np.float32)

    def predict(self, data, strict: bool = True,
                today: Optional[pd.Timestamp] = None) -> pd.DataFrame:
        """Previsão para um ou mais pedidos.

        strict=True (por omissão) recusa pedidos com colunas proibidas ou
        sem as obrigatórias. strict=False descarta as proibidas (útil para
        pontuar um ficheiro inteiro da LendingClub, que traz tudo) e deixa o
        pipeline imputar o que falta.
        """
        chk = self.check(data)
        if strict and not chk.ok:
            raise ValueError(f"Pedido inválido para o modelo de {self.task}"
                             f" ({PREDICTION_POINT[self.task]}): "
                             f"{chk.summary(only_problems=True)}")
        df = self.standardize(data, today)
        df = df.drop(columns=[c for c in self.schema.forbidden if c in df])
        X = self.preprocessor.transform(df).astype(np.float32)
        out = pd.DataFrame(index=df.index)
        if "id" in df:
            out["id"] = df["id"].to_numpy()
        if self.task == "regressao":
            out["taxa_prevista"] = self.model.predict(X)
        else:
            P = aligned_proba(self.model, X, LABELS)
            for j, c in enumerate(LABELS):
                out[f"p_{c}"] = P[:, j]
            out["p_mau"] = P[:, 1] + P[:, 2]
            out["classe_prevista"] = np.asarray(LABELS)[P.argmax(axis=1)]
            out["classe_nome"] = out["classe_prevista"].map(CLASS_NAMES)
        if self.domain:
            # aviso por pedido: "" = dentro do domínio dos dados de treino
            out["fora_do_dominio"] = domain_flags(df, self.domain).to_numpy()
        return out.reset_index(drop=True)

    def explain(self, data, top: int = 8, by: str = "tema",
                today=None) -> pd.DataFrame:
        """Contribuições das variáveis para um pedido (só modelos lineares).

        Na logística multinomial, a contribuição de cada coluna para a razão
        de chances (log-odds) de At risk e de Default face a Good standing é
        (coef da classe − coef de Good standing) × valor padronizado.
        Positivo = aumenta o risco. As contribuições somam-se, por isso
        podem agrupar-se.

        by="tema" (por omissão) soma-as por tema. É a leitura recomendada:
        colunas muito correlacionadas (ex.: montante e prestação) recebem
        coeficientes grandes e de sinais opostos, que se anulam; isoladas,
        parecem enormes, mas o efeito líquido do tema é pequeno.
        by="coluna" mostra as `top` maiores por classe.
        """
        if not hasattr(self.model, "coef_"):
            raise TypeError("explain() só se aplica a modelos lineares")
        df = self.standardize(data, today).iloc[[0]]
        Xdf = self.preprocessor.transform(df)
        x = Xdf.to_numpy(dtype=float)[0]
        names = [_short_name(n) for n in Xdf.columns]
        coef = self.model.coef_
        classes = list(self.model.classes_)
        rows = []
        for c in (1, 2):
            if c not in classes:
                continue
            w = coef[classes.index(c)] - coef[classes.index(0)]
            for n, v in zip(names, w * x):
                rows.append({"classe": CLASS_NAMES[c], "variavel": n,
                             "tema": theme_of(n), "contribuicao": v})
        t = pd.DataFrame(rows)
        if by == "tema":
            g = (t.groupby(["classe", "tema"], as_index=False)
                 ["contribuicao"].sum())
            g["abs"] = g["contribuicao"].abs()
            return (g.sort_values(["classe", "abs"], ascending=[True, False])
                    .drop(columns="abs").reset_index(drop=True))
        t["abs"] = t["contribuicao"].abs()
        return (t.sort_values("abs", ascending=False).groupby("classe")
                .head(top).drop(columns="abs").reset_index(drop=True))


# Temas para agrupar as contribuições (explain)
THEMES = {
    "preço (grau e taxa)": {"int_rate", "grade_num", "sub_grade_num"},
    "montante e prestação": {"loan_amnt", "installment", "term_60",
                             "loan_to_income", "installment_to_disposable",
                             "dti_post_loan", "loan_to_revol_limit"},
    "rendimento e endividamento": {
        "annual_inc", "annual_inc_joint", "dti", "dti_joint",
        "nonmortgage_debt_to_income", "revol_bal_to_income",
        "revol_limit_to_income", "mortgage_debt_share", "is_joint",
        "verification_status", "verification_status_joint"},
    "perfil (finalidade, habitação, emprego)": {
        "purpose", "home_ownership", "emp_length_years", "has_emp_title"},
}
_CATEGORICAL = ["verification_status_joint", "verification_status",
                "home_ownership", "purpose"]


def _short_name(col: str) -> str:
    """Nome da coluna do pipeline sem o prefixo do ramo."""
    short = col.split("__", 1)[-1]
    if short.startswith("missingindicator_"):
        return short[len("missingindicator_"):] + " (omisso)"
    if col.startswith("categorias__"):
        base = next((c for c in _CATEGORICAL if short.startswith(c + "_")),
                    None)
        if base:
            return f"{base} = {short[len(base) + 1:]}"
    return short


def theme_of(name: str) -> str:
    if name.endswith(" (omisso)"):
        return "variáveis em falta"
    base = name.split(" = ")[0]
    if base.endswith("_never"):
        base = base[:-len("_never")]
    for theme, cols in THEMES.items():
        if base in cols:
            return theme
    return "historial de crédito (bureau)"


# ---------------------------------------------------------------------------
# Ficha técnica
# ---------------------------------------------------------------------------

LIMITS = {
    "regressao": [
        "Explica cerca de 45% da variação da taxa (R² 0,446 em 2018): o "
        "resto é a política de preços da LendingClub, que não está nos "
        "dados do candidato.",
        "Deriva temporal: no 2.º semestre de 2018 passa a subestimar a taxa "
        "(cerca de −0,5 p.p.) e o erro sobe. É preciso monitorizar e "
        "retreinar com dados recentes.",
        "Erra mais nos graus extremos: sobrestima o A e subestima muito "
        "o G.",
        "Válido para pedidos como os de 2013–2017 (mesmo esquema de bureau);"
        " não usar para outros produtos ou mercados.",
        "Viés de seleção: só aprendeu com os pedidos que a LendingClub "
        "aceitou (8–15% do total). Fora do domínio dos dados de treino "
        "(aviso 'fora_do_dominio') a previsão é uma extrapolação.",
    ],
    "classificacao": [
        "Separa bons de maus com AUC ≈ 0,70 (da mesma ordem na coorte "
        "madura), mas quase não distingue At risk de Default.",
        "As probabilidades estão descalibradas e as proporções das classes "
        "mudam com o tempo: recalibrar com dados recentes antes de usar "
        "limiares absolutos.",
        "Treinado só com empréstimos já resolvidos em março de 2019; a "
        "exclusão dos Current não é neutra (análise de sensibilidade B).",
        "Equidade: por região sem diferenças relevantes; os arrendatários "
        "bons são marcados como maus mais vezes (efeito da taxa base). Não "
        "há atributos protegidos para uma auditoria completa.",
        "Viés de seleção: só aprendeu com empréstimos aceites (8–15% dos "
        "pedidos); não há desfechos dos recusados. Não usar para aprovar "
        "pedidos fora do domínio dos dados de treino (aviso "
        "'fora_do_dominio') nem para avaliar um alargamento da política "
        "sem uma experiência controlada.",
        "É um apoio à decisão, não uma decisão automática.",
    ],
}

# ---------------------------------------------------------------------------
# Domínio de validade (viés de seleção: o modelo só viu pedidos aceites)
# ---------------------------------------------------------------------------

DOMAIN_NUMERIC = {
    "regressao": ["loan_amnt", "annual_inc", "dti", "fico_range_low",
                  "revol_util"],
    "classificacao": ["loan_amnt", "annual_inc", "dti", "fico_range_low",
                      "revol_util", "int_rate", "installment"],
}
DOMAIN_CATEGORICAL = {
    "regressao": ["term", "purpose", "home_ownership"],
    "classificacao": ["term", "purpose", "home_ownership"],
}
DOMAIN_QUANTILE = 0.001          # intervalo onde estão 99,8% do treino


def _cat_str(a) -> str:
    """Categoria em texto comparável (36.0 e 36 dão "36")."""
    if isinstance(a, (float, np.floating)) and float(a).is_integer():
        return str(int(a))
    if isinstance(a, (int, np.integer)):
        return str(int(a))
    return str(a)


def training_domain(train: pd.DataFrame, task: str,
                    q: float = DOMAIN_QUANTILE) -> dict:
    """Intervalo de cada variável numérica (quantis q e 1−q) e categorias
    vistas no treino. Fora disto, o modelo extrapola: a LendingClub só
    aceitou pedidos dentro da sua política (FICO, DTI, ...), e o modelo
    nunca viu o desfecho de outros."""
    num = {c: [float(train[c].quantile(q)), float(train[c].quantile(1 - q))]
           for c in DOMAIN_NUMERIC[task] if c in train}
    cat = {c: sorted({_cat_str(a) for a in train[c].dropna().unique()})
           for c in DOMAIN_CATEGORICAL[task] if c in train}
    return {"numericas": num, "categoricas": cat, "quantil": q}


def _fmt(x: float) -> str:
    """Número legível em português (20 140; 0,52; 39,94)."""
    if abs(x) >= 1000:
        return f"{x:,.0f}".replace(",", " ")
    t = f"{x:.2f}".rstrip("0").rstrip(".")
    return t.replace(".", ",")


def domain_flags(df: pd.DataFrame, domain: Optional[dict]) -> pd.Series:
    """Para cada pedido (já normalizado), as variáveis fora do domínio de
    treino, em texto ("" = dentro do domínio). Omissos não contam: são
    imputados como no treino."""
    out = pd.Series("", index=df.index, dtype="object")
    if not domain:
        return out
    parts = [[] for _ in range(len(df))]
    for c, (lo, hi) in domain.get("numericas", {}).items():
        if c not in df:
            continue
        x = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
        for i in np.flatnonzero((x < lo) | (x > hi)):
            parts[i].append(f"{c}={_fmt(x[i])} (treino {_fmt(lo)} a "
                            f"{_fmt(hi)})")
    for c, seen in domain.get("categoricas", {}).items():
        if c not in df:
            continue
        v = df[c]
        vs = v.map(_cat_str)
        bad = v.notna().to_numpy() & ~vs.isin(seen).to_numpy()
        for i in np.flatnonzero(bad):
            parts[i].append(f"{c}={vs.iloc[i]} (não visto no treino)")
    out[:] = ["; ".join(p) for p in parts]
    return out


def _metric_table(paths: Paths, task: str, model: str) -> Dict[str, dict]:
    ic_path = paths.root / "outputs" / "models" / task / f"teste_ic_{model}.csv"
    out = {}
    if ic_path.exists():
        for _, r in pd.read_csv(ic_path).iterrows():
            out[r["metrica"]] = {k: float(r[k]) for k in r.index
                                 if k != "metrica" and pd.notna(r[k])}
    return out


def _split_info(paths: Paths, task: str) -> pd.DataFrame:
    """n e datas do treino e do teste (do split_summary.csv, ou dos dados)."""
    f = paths.tables_dir / "split_summary.csv"
    if f.exists():
        split = pd.read_csv(f)
        return split[split["coorte"] == task].set_index("particao")
    rows = {}
    for part in ("treino", "teste"):
        d = pd.read_parquet(paths.processed_dir / f"{task}_{part}.parquet",
                            columns=["issue_d"])["issue_d"]
        rows[part] = {"n": len(d), "emissao_de": d.min().strftime("%Y-%m"),
                      "emissao_ate": d.max().strftime("%Y-%m")}
    return pd.DataFrame(rows).T


def _cv_summary(paths: Paths, task: str, model: str, params: str) -> dict:
    """Média e desvio-padrão da métrica de seleção na validação temporal."""
    from .evaluation import SELECTION, config_key
    f = paths.root / "outputs" / "models" / task / "cv_resultados.csv"
    if not f.exists():
        return {}
    cv = pd.read_csv(f)
    key = config_key(model, json.loads(params))
    hit = cv[(cv["key"] == key) & (cv.get("status", "ok") == "ok")]
    if hit.empty:
        return {}
    r = hit.iloc[-1]
    metric = SELECTION[TASK_EN[task]][0]
    return {"metrica": metric, "media": float(r[metric]),
            "desvio_padrao": float(r[f"{metric}_std"]),
            "folds": str(r["folds"]), "linhas_da_amostra": int(r["n_rows"])}


def _reference_metrics(paths: Paths, task: str, model: str) -> dict:
    """Métricas que servem de referência à monitorização."""
    out = {}
    t = paths.tables_dir
    if task == "classificacao":
        f = t / "resultados" / "classificacao_bom_vs_mau.csv"
        if f.exists():
            d = pd.read_csv(f).set_index("modelo")
            if model in d.index:
                out["auc_bom_vs_mau_teste"] = float(d.loc[model, "auc_mau"])
                out["taxa_mau_teste"] = float(d.loc[model, "taxa_mau_real"])
        f = t / "complementares" / "madura_resultados.csv"
        if f.exists():
            d = pd.read_csv(f).set_index("modelo")
            if model in d.index:
                out["auc_coorte_madura"] = float(d.loc[model, "auc"])
    return out


def build_model_card(paths: Paths, task: str,
                     model: Optional[str] = None) -> dict:
    """Ficha técnica de um modelo a partir dos resultados gravados."""
    model = model or PRODUCTION[task]
    base = paths.root / "outputs" / "models" / task
    summary = pd.read_csv(base / "teste_resumo.csv").drop_duplicates(
        "modelo", keep="last").set_index("modelo")
    if model not in summary.index:
        raise ValueError(f"Não há modelo final '{model}' em {base}")
    row = summary.loc[model]
    split = _split_info(paths, task)
    schema = InputSchema(task)
    plan = column_plan(task)
    test_metrics = {k: float(row[k]) for k in row.index
                    if k not in ("familia", "params", "fit_s", "predict_s")
                    and pd.notna(row[k]) and not k.endswith(("_ic_inf",
                                                             "_ic_sup"))}
    card = {
        "modelo": model,
        "tarefa": task,
        "alvo": ("int_rate (taxa de juro, p.p.)" if task == "regressao"
                 else "desfecho em 3 classes: 0 Good standing, 1 At risk, "
                      "2 Default; p_mau = p_1 + p_2"),
        "momento_da_previsao": PREDICTION_POINT[task],
        "hiperparametros": json.loads(row["params"]),
        "treino": {"n": int(split.loc["treino", "n"]),
                   "de": split.loc["treino", "emissao_de"],
                   "ate": split.loc["treino", "emissao_ate"]},
        "teste": {"n": int(split.loc["teste", "n"]),
                  "de": split.loc["teste", "emissao_de"],
                  "ate": split.loc["teste", "emissao_ate"]},
        "metricas_teste": test_metrics,
        "intervalos_95_bootstrap": _metric_table(paths, task, model),
        "validacao_cruzada": _cv_summary(paths, task, model, row["params"]),
        "metricas_de_referencia": _reference_metrics(paths, task, model),
        "entradas": {"obrigatorias": schema.required,
                     "opcionais": schema.optional,
                     "proibidas": schema.forbidden},
        "pre_processamento": {
            "features": "FeatureEngineer (rácios e flags determinísticos, "
                        "ver feature_catalog.csv)",
            "omissos_de_nunca_ocorreu": plan["nunca"],
            "montantes": "log1p -> mediana -> corte nos quantis 0,5%/99,5% "
                         "-> padronização",
            "contagens": "log1p -> mediana -> padronização",
            "continuas": "mediana -> corte nos quantis -> padronização",
            "categorias": "omisso = 'Desconhecido' -> one-hot (categorias "
                          "com < 0,5% agrupadas)",
            "indicadores_de_omisso": "uma coluna 0/1 por variável numérica "
                                     "com omissos no treino",
            "aprendido_em": "treino completo da tarefa (gravado em "
                            "preprocessador.joblib)",
        },
        "limites": LIMITS[task],
        "dominio_de_validade": _domain_from_train(paths, task),
        "versoes": _versions(),
        "gerado_em": date.today().isoformat(),
    }
    return card


def _domain_from_train(paths: Paths, task: str) -> Optional[dict]:
    f = paths.processed_dir / f"{task}_treino.parquet"
    if not f.exists():
        return None
    cols = DOMAIN_NUMERIC[task] + DOMAIN_CATEGORICAL[task]
    try:
        train = pd.read_parquet(f, columns=cols)
    except Exception:                                  # noqa: BLE001
        train = pd.read_parquet(f)
    return training_domain(train, task)


def _pt(x: float, d: int = 4) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def card_markdown(card: dict) -> str:
    """A ficha técnica em Markdown (para o pacote e para o relatório)."""
    t = card["tarefa"]
    lines = [f"# Ficha técnica: {card['modelo']} ({t})", "",
             f"- **Alvo:** {card['alvo']}",
             f"- **Momento da previsão:** {card['momento_da_previsao']}",
             f"- **Treino:** {card['treino']['n']:,} empréstimos emitidos de "
             f"{card['treino']['de']} a {card['treino']['ate']}".replace(
                 ",", " "),
             f"- **Teste:** {card['teste']['n']:,} empréstimos emitidos de "
             f"{card['teste']['de']} a {card['teste']['ate']}".replace(
                 ",", " "),
             f"- **Hiperparâmetros:** `{json.dumps(card['hiperparametros'])}`",
             "", "## Desempenho no teste (IC 95% por bootstrap)", "",
             "| Métrica | Valor | IC 95% |", "|---|---|---|"]
    ic = card["intervalos_95_bootstrap"]
    for k, v in card["metricas_teste"].items():
        if k in ic and "ic_inf" in ic[k]:
            rng = f"{_pt(ic[k]['ic_inf'])}–{_pt(ic[k]['ic_sup'])}"
        else:
            rng = ""
        lines.append(f"| {k} | {_pt(v)} | {rng} |")
    cv = card.get("validacao_cruzada") or {}
    if cv:
        n = f"{cv['linhas_da_amostra']:,}".replace(",", " ")
        lines += ["", f"- **Validação cruzada temporal** ({cv['metrica']}; "
                  f"folds {cv['folds'].replace(',', ', ')}; amostra de {n} "
                  f"linhas): {_pt(cv['media'])} ± {_pt(cv['desvio_padrao'])}"
                  " (média ± desvio-padrão entre folds)"]
    ref = card.get("metricas_de_referencia") or {}
    if ref:
        lines += [""] + [f"- **{k.replace('_', ' ')}:** {_pt(v)}"
                         for k, v in ref.items()]
    e = card["entradas"]
    lines += ["", "## Entradas", "",
              f"- **Obrigatórias ({len(e['obrigatorias'])}):** "
              + ", ".join(f"`{c}`" for c in e["obrigatorias"]),
              f"- **Opcionais ({len(e['opcionais'])}):** imputadas como no "
              "treino se faltarem.",
              f"- **Proibidas ({len(e['proibidas'])}):** o pedido é recusado "
              "se as trouxer. Entre elas: "
              + ", ".join(f"`{c}`" for c in e["proibidas"][:10]) + ", ...",
              "", "## Pré-processamento gravado", ""]
    for k, v in card["pre_processamento"].items():
        lines.append(f"- **{k.replace('_', ' ')}:** "
                     f"{', '.join(v) if isinstance(v, list) else v}")
    lines += ["", "## Limites", ""] + [f"- {x}" for x in card["limites"]]
    dom = card.get("dominio_de_validade")
    if dom:
        lines += ["", "## Domínio de validade", "",
                  "O modelo só viu pedidos aceites pela LendingClub. Um pedido "
                  "fora destes intervalos (onde estão "
                  f"{_pt(100 * (1 - 2 * dom['quantil']), 1)}% dos empréstimos "
                  "de treino) é pontuado com o aviso `fora_do_dominio`.", "",
                  "| Variável | Mínimo | Máximo |", "|---|---|---|"]
        lines += [f"| {c} | {_fmt(lo)} | {_fmt(hi)} |"
                  for c, (lo, hi) in dom["numericas"].items()]
        lines += [f"- **{c}:** {', '.join(v)}"
                  for c, v in dom["categoricas"].items()]
    lines += ["", "## Versões", "", ", ".join(
        f"{k} {v}" for k, v in card["versoes"].items()),
              "", f"_Gerada em {card['gerado_em']}._", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Retreino (plano de monitorização e dashboard)
# ---------------------------------------------------------------------------

TARGET_COLUMN = {"regressao": "int_rate", "classificacao": "target_class"}


def retrain(task: str, train: pd.DataFrame, model_name: str,
            params: dict) -> LoanScorer:
    """Treina de novo pré-processamento + modelo com hiperparâmetros dados.

    É o procedimento de retreino do plano de monitorização: mesmos passos
    do run_models.py (pipeline aprendido só no treino, float32), sem nova
    pesquisa de hiperparâmetros.
    """
    from .models.registry import models_for
    specs = {s.name: s for s in models_for(TASK_EN[task])}
    if model_name not in specs:
        raise ValueError(f"Modelo desconhecido: {model_name}. "
                         f"Opções: {sorted(specs)}")
    pre = build_preprocessor(task).fit(train)
    X = pre.transform(train).astype(np.float32)
    y = train[TARGET_COLUMN[task]].to_numpy()
    if task == "classificacao":
        y = y.astype(int)
    model = specs[model_name].make(params)
    model.fit(X, y)
    return LoanScorer(task, pre, model, model_name)


def evaluate(scorer: LoanScorer, test: pd.DataFrame) -> Dict[str, float]:
    """Métricas no conjunto dado (mesmas funções da Fase 4)."""
    from .evaluation import task_metrics
    y = test[TARGET_COLUMN[scorer.task]].to_numpy()
    out = scorer.predict(test, strict=False)
    if scorer.task == "regressao":
        return task_metrics("regression", y, out["taxa_prevista"].to_numpy())
    P = out[[f"p_{c}" for c in LABELS]].to_numpy()
    return task_metrics("classification", y.astype(int), P, LABELS)
