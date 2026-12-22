"""Testes de hipóteses com pressupostos, effect size e incerteza.

O enunciado pede: formular H0/H1, justificar o teste e os pressupostos,
interpretar, e reportar effect size e incerteza sem conclusões causais.

Com centenas de milhares de observações quase tudo é "significativo"
(p ~ 0). Por isso, em cada teste, a peça central é o EFFECT SIZE com
intervalo de confiança por bootstrap, não o p-value.

Amostragem: cada teste usa no máximo `sample_size` observações, retiradas
aleatoriamente (semente fixa) e mantendo a proporção entre grupos. Isto
torna o bootstrap viável e é documentado na tabela de resultados.

Testes disponíveis:
    mann_whitney   duas amostras, sem assumir normalidade; effect size =
                   correlação rank-biserial r (de -1 a 1)
    welch_t        duas médias com variâncias diferentes; effect size = d
                   de Cohen
    chi2           independência entre duas variáveis categóricas; effect
                   size = V de Cramér, mais resíduos padronizados
Correção para testes múltiplos: Holm (controla a taxa de erro familiar).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class HypothesisResult:
    code: str
    question: str
    h0: str
    h1: str
    test: str
    justification: str
    data: str
    n: Dict[str, int]
    statistic: float
    p_value: float
    effect_name: str
    effect: float
    ci_low: float
    ci_high: float
    assumptions: Dict[str, str] = field(default_factory=dict)
    extra: Optional[pd.DataFrame] = None
    p_holm: float = np.nan

    def interpretation(self, alpha: float = 0.05) -> str:
        sig = "rejeita-se H0" if self.p_holm < alpha else "não se rejeita H0"
        mag = magnitude(self.effect_name, self.effect)
        return (f"{sig} (p ajustado Holm = {self.p_holm:.2g}); efeito "
                f"{mag}: {self.effect_name} = {self.effect:.3f} "
                f"[IC95% {self.ci_low:.3f}; {self.ci_high:.3f}]. "
                "Associação observacional, não causal.")


def magnitude(name: str, value: float) -> str:
    """Rótulos convencionais (Cohen) para a dimensão do efeito."""
    v = abs(value)
    if name.startswith("d"):
        cuts = (0.2, 0.5, 0.8)
    elif name.startswith("V"):
        cuts = (0.1, 0.3, 0.5)
    else:  # r rank-biserial
        cuts = (0.1, 0.3, 0.5)
    labels = ("desprezável", "pequeno", "médio", "grande")
    return labels[int(np.searchsorted(cuts, v, side="right"))]


class HypothesisTester:
    """Executa os testes e guarda os resultados numa lista."""

    def __init__(self, sample_size: int = 100_000, n_boot: int = 500,
                 random_state: int = 42):
        self.sample_size = sample_size
        self.n_boot = n_boot
        self.rng = np.random.default_rng(random_state)
        self.results: List[HypothesisResult] = []

    # -- utilitários ---------------------------------------------------------
    def _subsample(self, a: np.ndarray, b: np.ndarray):
        """Reduz os dois grupos mantendo a proporção entre eles."""
        total = len(a) + len(b)
        if total <= self.sample_size:
            return a, b
        frac = self.sample_size / total
        na, nb = max(int(len(a) * frac), 2), max(int(len(b) * frac), 2)
        return (self.rng.choice(a, na, replace=False),
                self.rng.choice(b, nb, replace=False))

    @staticmethod
    def _clean(x) -> np.ndarray:
        x = pd.to_numeric(pd.Series(x), errors="coerce").to_numpy("float64")
        return x[~np.isnan(x)]

    def _assumptions(self, a, b) -> Dict[str, str]:
        """Normalidade (D'Agostino-Pearson, em 5 000 obs.) e Levene."""
        k = min(5000, len(a), len(b))
        sa = self.rng.choice(a, k, replace=False)
        sb = self.rng.choice(b, k, replace=False)
        pa = stats.normaltest(sa).pvalue
        pb = stats.normaltest(sb).pvalue
        lev = stats.levene(sa, sb)
        return {
            "normalidade_grupo1_p": f"{pa:.2g}",
            "normalidade_grupo2_p": f"{pb:.2g}",
            "assimetria_grupo1": f"{stats.skew(sa):.2f}",
            "assimetria_grupo2": f"{stats.skew(sb):.2f}",
            "levene_W": f"{lev.statistic:.1f}",
            "levene_p": f"{lev.pvalue:.2g}",
        }

    # -- Mann-Whitney ------------------------------------------------------
    @staticmethod
    def _rank_biserial(a: np.ndarray, b: np.ndarray) -> float:
        """r = 2*U_a/(na*nb) - 1. r > 0: valores de a tendem a ser maiores."""
        ranks = stats.rankdata(np.concatenate([a, b]))
        u_a = ranks[: len(a)].sum() - len(a) * (len(a) + 1) / 2
        return 2 * u_a / (len(a) * len(b)) - 1

    def mann_whitney(self, code, question, h0, h1, a, b, labels,
                     alternative="greater", data="") -> HypothesisResult:
        a, b = self._subsample(self._clean(a), self._clean(b))
        res = stats.mannwhitneyu(a, b, alternative=alternative)
        r = self._rank_biserial(a, b)
        boots = []
        for _ in range(self.n_boot):
            boots.append(self._rank_biserial(
                self.rng.choice(a, len(a)), self.rng.choice(b, len(b))))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out = HypothesisResult(
            code, question, h0, h1, f"Mann-Whitney U ({alternative})",
            "Distribuições não normais e assimétricas: teste de ordens, "
            "sem pressuposto de normalidade.",
            data, {labels[0]: len(a), labels[1]: len(b)},
            float(res.statistic), float(res.pvalue), "r rank-biserial",
            r, lo, hi, self._assumptions(a, b),
            extra=pd.DataFrame({
                "grupo": labels, "mediana": [np.median(a), np.median(b)],
                "media": [a.mean(), b.mean()], "n": [len(a), len(b)]}))
        self.results.append(out)
        return out

    # -- Welch -----------------------------------------------------------------
    @staticmethod
    def _cohen_d(a, b) -> float:
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        return (a.mean() - b.mean()) / pooled

    def welch_t(self, code, question, h0, h1, a, b, labels,
                alternative="greater", data="") -> HypothesisResult:
        a, b = self._subsample(self._clean(a), self._clean(b))
        res = stats.ttest_ind(a, b, equal_var=False, alternative=alternative)
        d = self._cohen_d(a, b)
        boots = [self._cohen_d(self.rng.choice(a, len(a)),
                               self.rng.choice(b, len(b)))
                 for _ in range(self.n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out = HypothesisResult(
            code, question, h0, h1, f"t de Welch ({alternative})",
            "Comparação de médias com variâncias diferentes (Levene). Com "
            "amostras grandes o TLC garante a validade aproximada da média "
            "mesmo sem normalidade.",
            data, {labels[0]: len(a), labels[1]: len(b)},
            float(res.statistic), float(res.pvalue), "d de Cohen", d, lo, hi,
            self._assumptions(a, b),
            extra=pd.DataFrame({
                "grupo": labels, "media": [a.mean(), b.mean()],
                "desvio": [a.std(ddof=1), b.std(ddof=1)],
                "n": [len(a), len(b)]}))
        self.results.append(out)
        return out

    # -- Qui-quadrado ------------------------------------------------------
    @staticmethod
    def _cramers_v(table: np.ndarray) -> float:
        chi2 = stats.chi2_contingency(table, correction=False)[0]
        n = table.sum()
        k = min(table.shape) - 1
        return float(np.sqrt(chi2 / (n * k)))

    def chi2(self, code, question, h0, h1, x: pd.Series, y: pd.Series,
             data="") -> HypothesisResult:
        df = pd.DataFrame({"x": x, "y": y}).dropna()
        if len(df) > self.sample_size:
            df = df.sample(self.sample_size,
                           random_state=int(self.rng.integers(1e9)))
        xc = pd.Categorical(df["x"])
        yc = pd.Categorical(df["y"])
        table = pd.crosstab(xc, yc)
        res = stats.chi2_contingency(table.to_numpy(), correction=False)
        v = self._cramers_v(table.to_numpy())
        nx, ny = len(xc.categories), len(yc.categories)
        codes = xc.codes * ny + yc.codes
        boots = []
        for _ in range(self.n_boot):
            s = self.rng.choice(codes, len(codes))
            t = np.bincount(s, minlength=nx * ny).reshape(nx, ny)
            t = t[t.sum(1) > 0][:, t.sum(0) > 0]
            boots.append(self._cramers_v(t))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        expected = res.expected_freq
        resid = (table.to_numpy() - expected) / np.sqrt(expected)
        min_exp = expected.min()
        out = HypothesisResult(
            code, question, h0, h1, "Qui-quadrado de independência",
            "Duas variáveis categóricas; pressuposto: frequências esperadas "
            ">= 5 em todas as células.",
            data, {"total": int(table.to_numpy().sum())},
            float(res.statistic), float(res.pvalue), "V de Cramér", v, lo, hi,
            {"freq_esperada_minima": f"{min_exp:.1f}",
             "graus_liberdade": str(res.dof)},
            extra=pd.DataFrame(resid, index=table.index,
                               columns=[f"residuo_{c}" for c in table.columns]))
        self.results.append(out)
        return out

    # -- correção e exportação ------------------------------------------
    def apply_holm(self) -> None:
        """Ajusta os p-values de todos os testes pelo método de Holm."""
        p = np.array([r.p_value for r in self.results])
        order = np.argsort(p)
        m = len(p)
        adj = np.empty(m)
        running = 0.0
        for rank, idx in enumerate(order):
            running = max(running, (m - rank) * p[idx])
            adj[idx] = min(running, 1.0)
        for r, a in zip(self.results, adj):
            r.p_holm = float(a)

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for r in self.results:
            rows.append({
                "codigo": r.code, "pergunta": r.question, "H0": r.h0,
                "H1": r.h1, "teste": r.test, "justificacao": r.justification,
                "dados": r.data,
                "n": "; ".join(f"{k}={v:,}" for k, v in r.n.items()),
                "estatistica": r.statistic, "p_valor": r.p_value,
                "p_holm": r.p_holm, "efeito": r.effect_name,
                "valor_efeito": r.effect, "ic95_inf": r.ci_low,
                "ic95_sup": r.ci_high,
                "magnitude": magnitude(r.effect_name, r.effect),
                "pressupostos": "; ".join(f"{k}={v}"
                                          for k, v in r.assumptions.items()),
                "interpretacao": r.interpretation(),
            })
        return pd.DataFrame(rows)
