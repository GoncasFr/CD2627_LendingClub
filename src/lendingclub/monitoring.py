"""Fase 6: monitorização de um modelo em produção.

Três perguntas, por ordem de rapidez com que se conseguem responder:

1. Os pedidos que chegam são parecidos com os do treino?  (deriva das
   ENTRADAS, PSI por variável; responde-se logo, sem esperar por nada)
2. As previsões mudaram de distribuição?  (deriva das PREVISÕES, PSI)
3. O modelo continua a acertar?  (DESEMPENHO; precisa dos rótulos)
   - regressão: a taxa real conhece-se logo na precificação, por isso o
     viés e o erro medem-se quase em tempo real;
   - classificação: o desfecho demora meses a anos. Compara-se por coorte
     de emissão, com a mesma idade (ex.: maus aos 12 meses).

E duas salvaguardas, acrescentadas depois da 1.ª corrida com os dados reais:

- verificação do monitor dentro do treino (`reliability`): o PSI só conta
  para uma variável que esteja estável nos últimos trimestres do próprio
  treino;
- deriva de preço (`price_drift_indicators`): a taxa de juro é fixada por
  uma grelha (uma taxa por sub-grau) e uma mudança da grelha mede-se em
  p.p. pelo mesmo sub-grau, não com o PSI.

PSI (Population Stability Index)
--------------------------------
PSI = Σ (p_atual − p_ref) · ln(p_atual / p_ref), somado sobre classes de
valores definidas no treino (decis, mais uma classe para o omisso; nas
categóricas, cada categoria). Leitura habitual na banca:
    < 0,10 estável | 0,10–0,25 atenção | > 0,25 alteração significativa.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

PSI_LIMITS = (0.10, 0.25)
STATUS = ("estável", "atenção", "alerta")
EPS = 1e-4


def psi_from_props(ref: np.ndarray, cur: np.ndarray, eps: float = EPS
                   ) -> float:
    """PSI entre duas distribuições já agrupadas (proporções)."""
    ref = np.clip(np.asarray(ref, float), eps, None)
    cur = np.clip(np.asarray(cur, float), eps, None)
    ref, cur = ref / ref.sum(), cur / cur.sum()
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_status(value: float, limits: Sequence[float] = PSI_LIMITS) -> str:
    if not np.isfinite(value):
        return "sem dados"
    return STATUS[int(value >= limits[0]) + int(value >= limits[1])]


@dataclass
class _Binning:
    kind: str                       # "numerica" ou "categorica"
    edges: Optional[np.ndarray] = None
    categories: List[str] = field(default_factory=list)
    ref_props: Optional[np.ndarray] = None


class PSIMonitor:
    """Aprende as classes de valores no treino e mede o PSI de um lote novo.

    Numéricas: decis do treino (os limites repetidos fundem-se) + uma
    classe para o omisso. Categóricas: as categorias com ≥ 0,5% no treino,
    "outras" e omisso. Assim, uma subida dos omissos também conta como
    deriva (é muitas vezes o primeiro sinal de um problema na fonte).
    """

    def __init__(self, bins: int = 10, min_cat_share: float = 0.005):
        self.bins = bins
        self.min_cat_share = min_cat_share
        self.binnings_: Dict[str, _Binning] = {}

    def fit(self, ref: pd.DataFrame, numeric: Iterable[str] = (),
            categorical: Iterable[str] = ()) -> "PSIMonitor":
        for c in numeric:
            x = pd.to_numeric(ref[c], errors="coerce").to_numpy(float)
            q = np.nanquantile(x, np.linspace(0, 1, self.bins + 1)[1:-1]) \
                if np.isfinite(x).any() else np.array([])
            b = _Binning("numerica", edges=np.unique(q))
            b.ref_props = self._props_num(x, b.edges)
            self.binnings_[c] = b
        for c in categorical:
            s = ref[c].astype("object")
            share = s.value_counts(normalize=True)
            cats = sorted(share[share >= self.min_cat_share].index.astype(str))
            b = _Binning("categorica", categories=cats)
            b.ref_props = self._props_cat(s, cats)
            self.binnings_[c] = b
        return self

    @staticmethod
    def _props_num(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
        miss = ~np.isfinite(x)
        idx = np.searchsorted(edges, x[~miss], side="right")
        counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
        counts = np.append(counts, miss.sum())
        return counts / max(len(x), 1)

    @staticmethod
    def _props_cat(s: pd.Series, cats: List[str]) -> np.ndarray:
        miss = s.isna()
        v = s[~miss].astype(str)
        counts = [int((v == c).sum()) for c in cats]
        counts += [int((~v.isin(cats)).sum()), int(miss.sum())]
        return np.asarray(counts, float) / max(len(s), 1)

    def psi(self, cur: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for c, b in self.binnings_.items():
            if c not in cur:
                rows.append({"variavel": c, "psi": np.nan})
                continue
            if b.kind == "numerica":
                x = pd.to_numeric(cur[c], errors="coerce").to_numpy(float)
                props = self._props_num(x, b.edges)
            else:
                props = self._props_cat(cur[c].astype("object"),
                                        b.categories)
            rows.append({"variavel": c,
                         "psi": psi_from_props(b.ref_props, props)})
        t = pd.DataFrame(rows)
        t["estado"] = t["psi"].map(psi_status)
        return t

    def class_table(self, df: pd.DataFrame, var: str,
                    period_col: str = "periodo") -> pd.DataFrame:
        """Proporção de cada classe de valores de uma variável numérica:
        referência e cada período (para explicar um PSI alto)."""
        b = self.binnings_[var]
        e = [f"{v:g}".replace(".", ",") for v in b.edges]
        labels = ([f"< {e[0]}"] + [f"[{a}; {c}[" for a, c in zip(e, e[1:])]
                  + [f"≥ {e[-1]}", "omisso"]) if len(e) else ["todos",
                                                             "omisso"]
        t = pd.DataFrame({"classe": labels, "referencia": b.ref_props})
        for p, g in df.groupby(period_col, sort=True):
            x = pd.to_numeric(g[var], errors="coerce").to_numpy(float)
            t[p] = self._props_num(x, b.edges)
        return t

    def psi_by_period(self, df: pd.DataFrame, period_col: str = "periodo"
                      ) -> pd.DataFrame:
        """PSI de cada variável em cada período (formato longo)."""
        return pd.concat([self.psi(g).assign(**{period_col: p})
                          for p, g in df.groupby(period_col, sort=True)],
                         ignore_index=True)


def reliability(in_sample: pd.DataFrame, limit: float = PSI_LIMITS[1]
                ) -> pd.DataFrame:
    """Verificação do monitor dentro do treino.

    `in_sample` é o PSI de cada variável em períodos do PRÓPRIO treino
    (que já fazem parte da referência). Uma variável que aí já atinge o
    limiar de alerta não pode dar um alerta com significado no teste: o
    PSI dela está a medir outra coisa que não a deriva. Acontece com
    variáveis administradas e discretas, como a taxa de juro, que num
    trimestre só toma os ~35 valores da grelha de preços em vigor (um por
    sub-grau): cada sub-grau cai inteiro de um lado ou do outro de um
    limite dos decis, e o PSI passa a medir onde caem os valores da grelha
    e não quanto os preços mudaram. Essas variáveis continuam a ser
    mostradas, mas deixam de contar para o estado global.
    """
    t = (in_sample.groupby("variavel", sort=False)["psi"].max()
         .rename("psi_max_treino").reset_index())
    t["fiavel"] = ~(t["psi_max_treino"] >= limit)
    return t


# ---------------------------------------------------------------------------
# Deriva de preço: a grelha de taxas por sub-grau mudou?
# ---------------------------------------------------------------------------

def price_reference(df: pd.DataFrame, date_col: str = "issue_d",
                    rate_col: str = "int_rate",
                    group_col: str = "sub_grade") -> pd.Series:
    """Grelha de preços em vigor no fim do treino.

    Mediana da taxa de cada sub-grau no ÚLTIMO mês do treino: é a grelha
    que estava em vigor quando o modelo entrou em produção. A mediana
    escolhe o valor da grelha mesmo que haja alguns empréstimos ainda com a
    grelha anterior.
    """
    month = pd.to_datetime(df[date_col]).dt.to_period("M")
    last = df[month == month.max()]
    return last.groupby(group_col, observed=True)[rate_col].median()


def price_drift_indicators(period: pd.DataFrame, ref: pd.Series,
                           rate_col: str = "int_rate",
                           group_col: str = "sub_grade") -> pd.DataFrame:
    """Diferença entre a taxa cobrada e a da grelha de referência, para o
    MESMO sub-grau (colunas: periodo, sub_grade, int_rate).

    - deriva_preco: média com sinal (positivo = cobra mais pelo mesmo
      risco do que quando o modelo foi treinado);
    - deriva_preco_abs: média do valor absoluto (as subidas num grau e as
      descidas noutro não se anulam); é esta que dá o estado.
    Mede diretamente o que o PSI da taxa de juro não consegue medir.
    """
    rows = []
    for p, g in period.groupby("periodo", sort=True):
        r = g[group_col].astype(str).map(ref.rename(index=str))
        d = (g[rate_col] - r).dropna()
        a = float(d.abs().mean()) if len(d) else np.nan
        rows.append({"periodo": p, "n": len(g),
                     "cobertura": len(d) / max(len(g), 1),
                     "deriva_preco": float(d.mean()) if len(d) else np.nan,
                     "deriva_preco_abs": a,
                     "estado_preco": level(a, LIMITS["preco_abs"])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Regras de monitorização (plano da Fase 6)
# ---------------------------------------------------------------------------

RULES = pd.DataFrame([
    {"o_que": "Qualidade dos dados", "como":
        "% de pedidos recusados pela validação; % de omissos por variável",
     "quando": "diário", "atencao": "omissos > 2× os do treino",
     "acao_se": "variável obrigatória em falta ou > 5× os omissos",
     "resposta": "verificar a fonte (bureau, formulário) antes de usar as "
                 "previsões"},
    {"o_que": "Deriva das entradas", "como": "PSI das 10 variáveis mais "
     "importantes face ao treino; não contam as que já dão PSI ≥ 0,25 "
     "nos últimos 4 trimestres do próprio treino (PSI não fiável)",
     "quando": "mensal",
     "atencao": "PSI ≥ 0,10", "acao_se": "PSI ≥ 0,25",
     "resposta": "perceber a causa (mudança de público, de produto ou de "
                 "política); retreinar se persistir 2 meses"},
    {"o_que": "Deriva de preço", "como": "média de |taxa cobrada − taxa da "
     "grelha de referência do mesmo sub-grau| (grelha do último mês do "
     "treino)", "quando": "mensal (conhece-se na emissão)",
     "atencao": "≥ 0,25 p.p.", "acao_se": "≥ 0,50 p.p.",
     "resposta": "confirmar a mudança de grelha com a área comercial; a "
                 "taxa deixou de significar o mesmo risco: avaliar o "
                 "impacto e retreinar"},
    {"o_que": "Deriva das previsões", "como": "PSI da taxa prevista / do "
     "p_mau face ao treino", "quando": "mensal", "atencao": "PSI ≥ 0,10",
     "acao_se": "PSI ≥ 0,25", "resposta": "rever limiares de decisão; "
                                          "recalibrar"},
    {"o_que": "Regressão: viés", "como": "média de (taxa prevista − real) "
     "dos empréstimos precificados (negativo = subestima)", "quando": "semanal (a taxa real "
     "conhece-se logo)", "atencao": "|viés| ≥ 0,25 p.p.",
     "acao_se": "|viés| ≥ 0,50 p.p.", "resposta": "retreinar com os "
                                                   "últimos 12–24 meses"},
    {"o_que": "Regressão: erro", "como": "RMSE face à linha de base",
     "quando": "mensal", "atencao": "+5%", "acao_se": "+10%",
     "resposta": "retreinar; rever as variáveis com maior PSI"},
    {"o_que": "Classificação: ordenação do risco", "como": "AUC bom vs. mau "
     "por coorte de emissão, com a mesma idade", "quando": "trimestral",
     "atencao": "−0,02 face à linha de base", "acao_se": "−0,05",
     "resposta": "retreinar com coortes recentes já resolvidas"},
    {"o_que": "Classificação: calibração", "como": "rácio taxa de maus "
     "observada / p_mau médio, por coorte com a mesma idade, face à linha "
     "de base", "quando": "trimestral",
     "atencao": "variação do rácio ≥ 20%", "acao_se": "≥ 40%",
     "resposta": "recalibrar (ex.: regressão isotónica nos dados recentes) "
                 "antes de mexer nos limiares"},
    {"o_que": "Equidade", "como": "taxa de falsos alarmes nos bons por "
     "habitação e por região", "quando": "trimestral",
     "atencao": "diferença ≥ 10 p.p.", "acao_se": "diferença ≥ 15 p.p.",
     "resposta": "rever limiares por grupo com a área de risco e o "
                 "jurídico"},
])

# Limiares numéricos das regras acima (usados na demonstração)
LIMITS = {
    "psi": PSI_LIMITS,
    "vies_abs": (0.25, 0.50),
    "rmse_rel": (0.05, 0.10),
    "auc_queda": (0.02, 0.05),
    "calibracao_rel": (0.20, 0.40),
    "preco_abs": (0.25, 0.50),
}


def level(value: float, limits: Sequence[float]) -> str:
    """Estado de um indicador "quanto maior, pior"."""
    if value is None or not np.isfinite(value):
        return "sem dados"
    return STATUS[int(value >= limits[0]) + int(value >= limits[1])]


def regression_indicators(period: pd.DataFrame, base_rmse: float
                          ) -> pd.DataFrame:
    """Viés e erro por período (colunas: periodo, real, previsto).

    Viés = média de (prevista − real), a mesma convenção da Fase 4
    (results.errors_by_group): negativo = o modelo subestima a taxa.
    """
    rows = []
    for p, g in period.groupby("periodo", sort=True):
        err = g["previsto"] - g["real"]
        bias = float(err.mean())
        rmse = float(np.sqrt(np.mean(err ** 2)))
        rows.append({"periodo": p, "n": len(g), "vies": bias,
                     "estado_vies": level(abs(bias), LIMITS["vies_abs"]),
                     "rmse": rmse, "rmse_rel": rmse / base_rmse - 1,
                     "estado_rmse": level(rmse / base_rmse - 1,
                                          LIMITS["rmse_rel"])})
    return pd.DataFrame(rows)


def classification_indicators(period: pd.DataFrame, base_auc: float,
                              base_ratio: float) -> pd.DataFrame:
    """AUC bom vs. mau e calibração por período (colunas: periodo, real,
    p_mau).

    Calibração: rácio taxa de maus observada / p_mau médio, comparado com o
    rácio da linha de base. Mede se a calibração MUDOU, e não se é perfeita:
    com pesos de classe equilibrados, o p_mau em bruto é uma pontuação e não
    uma probabilidade (ver a ficha técnica: recalibrar antes de usar
    limiares absolutos).
    """
    from sklearn.metrics import roc_auc_score
    rows = []
    for p, g in period.groupby("periodo", sort=True):
        bad = (g["real"] > 0).astype(int)
        auc = (roc_auc_score(bad, g["p_mau"]) if bad.nunique() == 2
               else np.nan)
        obs, pred = float(bad.mean()), float(g["p_mau"].mean())
        ratio = obs / pred if pred > 0 else np.nan
        cal = abs(ratio / base_ratio - 1)
        rows.append({"periodo": p, "n": len(g), "auc_mau": auc,
                     "queda_auc": base_auc - auc,
                     "estado_auc": level(base_auc - auc,
                                         LIMITS["auc_queda"]),
                     "taxa_mau_obs": obs, "p_mau_medio": pred,
                     "racio_obs_prev": ratio,
                     "desvio_calibracao": cal,
                     "estado_calibracao": level(cal,
                                                LIMITS["calibracao_rel"])})
    return pd.DataFrame(rows)


def baseline_classification(first: pd.DataFrame) -> Dict[str, float]:
    """Linha de base (AUC e rácio observado/previsto) de um período."""
    from sklearn.metrics import roc_auc_score
    bad = (first["real"] > 0).astype(int)
    return {"auc": float(roc_auc_score(bad, first["p_mau"])),
            "ratio": float(bad.mean() / first["p_mau"].mean())}


def worst(states: Iterable[str]) -> str:
    order = {s: i for i, s in enumerate(STATUS)}
    states = [s for s in states if s in order]
    return max(states, key=order.get) if states else "sem dados"
