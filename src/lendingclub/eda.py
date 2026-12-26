"""Análise exploratória (EDA): cada figura responde a UMA pergunta.

Organização (ver decisoes.md, etapa 3):
    A  qualidade dos dados        B  alvos              C  relações com alvos
    D  associações entre colunas  E  tempo e composição F  rejeitados/estados

Regras seguidas em todas as figuras:
  - usam APENAS o treino da tarefa a que servem (nunca o teste final);
    o rodapé de cada figura indica a partição e o n;
  - gráficos de agregados usam o treino completo; gráficos de pontos usam
    uma amostra aleatória reprodutível (semente fixa);
  - cada método devolve (figura, tabela). A tabela é a evidência numérica
    que sustenta a leitura da figura e é gravada em outputs/tables/.

Cores (paleta de referência validada para daltonismo):
  classes -> 3 primeiros tons categóricos (azul, laranja, verde-água);
  categorias ordinais (graus A-G) -> escala viridis;
  magnitude -> escala de um tom (azul); correlação -> azul-cinza-vermelho.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.cluster import hierarchy  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from .config import CLASS_NAMES  # noqa: E402
from .features import CATALOG, FeatureEngineer, feature_names  # noqa: E402
from .preprocessing import QuantileClipper  # noqa: E402

# ---------------------------------------------------------------------------
# Estilo e cores
# ---------------------------------------------------------------------------

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
          "#6a4ce2", "#ec4647"]
CLASS_COLORS = {0: SERIES[0], 1: SERIES[1], 2: SERIES[2]}
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd",
             "#1757ac", "#0e3d7e"]
# Categorias ORDINAIS de 7 níveis (graus A..G, contagens 0..6): escala viridis.
# Tons distintos (roxo -> azul -> verde -> amarelo) com luminosidade crescente,
# por isso distinguem-se E preservam a ordem; segura para daltonismo e para
# impressão a preto e branco. Substitui 7 tons de azul (difíceis de separar).
ORDINAL_7 = ['#440154', '#453581', '#34618d', '#24868e', '#25ac82', '#67cc5c', '#cae11f']
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", ["#f7fbff"] + BLUE_RAMP)
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8f1d1d"])

TRAIN_REG = "treino da regressão (2013–2017)"
TRAIN_CLF = "treino da classificação (2013–2016)"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9,
        "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False,
        "lines.linewidth": 2,
    })


def wilson_ci(k: np.ndarray, n: np.ndarray, z: float = 1.96):
    """Intervalo de Wilson para proporções (robusto com n pequeno)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.where(n > 0, k / n, np.nan)
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return centre - half, centre + half


# Colunas de origem de cada feature nova (para medir redundância)
FEATURE_SOURCES: Dict[str, List[str]] = {
    "loan_to_income": ["loan_amnt", "annual_inc"],
    "revol_limit_to_income": ["total_rev_hi_lim", "annual_inc"],
    "loan_to_revol_limit": ["loan_amnt", "total_rev_hi_lim"],
    "nonmortgage_debt_to_income": ["total_bal_ex_mort", "annual_inc"],
    "revol_bal_to_income": ["revol_bal", "annual_inc"],
    "mortgage_debt_share": ["tot_cur_bal", "total_bal_ex_mort"],
    "avg_revolving_balance": ["revol_bal", "num_op_rev_tl"],
    "avg_card_limit": ["total_bc_limit", "num_bc_tl"],
    "open_to_total_acc_ratio": ["open_acc", "total_acc"],
    "recent_accounts_share": ["acc_open_past_24mths", "total_acc"],
    "adverse_records_total": ["pub_rec", "collections_12_mths_ex_med",
                              "chargeoff_within_12_mths", "tax_liens"],
    "credit_history_years": ["mo_sin_old_rev_tl_op"],
    "dti_post_loan": ["dti", "installment", "annual_inc"],
    "installment_to_disposable": ["installment", "annual_inc", "dti"],
}


class FigureSaver:
    """Grava cada figura em PNG (notebook) e PDF (LaTeX)."""

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def save(self, fig, name: str) -> Path:
        png = self.out_dir / f"{name}.png"
        fig.savefig(png, bbox_inches="tight", facecolor="white")
        # sem data de criação no PDF: a mesma figura dá sempre o mesmo
        # ficheiro (o git só mostra alterações quando o conteúdo muda)
        fig.savefig(self.out_dir / f"{name}.pdf", bbox_inches="tight",
                    facecolor="white", metadata={"CreationDate": None})
        plt.close(fig)
        return png


class EDAPlotter:
    """Gera as figuras da EDA. Cada método fig_* devolve (fig, tabela)."""

    def __init__(self, sample_size: int = 100_000, random_state: int = 42):
        apply_style()
        self.sample_size = sample_size
        self.random_state = random_state

    # -- utilitários ---------------------------------------------------------
    def sample(self, df: pd.DataFrame, n: Optional[int] = None,
               stratify: Optional[str] = None) -> pd.DataFrame:
        """Amostra aleatória reprodutível (estratificada se pedido)."""
        n = n or self.sample_size
        if len(df) <= n:
            return df
        if stratify:
            frac = n / len(df)
            return (df.groupby(stratify, group_keys=False)
                    .sample(frac=frac, random_state=self.random_state))
        return df.sample(n, random_state=self.random_state)

    @staticmethod
    def footer(fig, text: str) -> None:
        """Rodapé com a partição usada, sempre por baixo de tudo o resto."""
        fig.canvas.draw()
        bbox = fig.get_tightbbox(fig.canvas.get_renderer())
        y = bbox.y0 / fig.get_figheight() - 0.01
        fig.text(0.01, y, f"Dados: {text}", ha="left", va="top",
                 fontsize=7.5, color=TEXT_2)

    # =======================================================================
    # A. Qualidade dos dados
    # =======================================================================
    def fig_a1_missing_by_year(self, missing_by_year: pd.DataFrame,
                               candidate_cols: List[str]):
        """Em que anos cada bloco de colunas passou a existir?"""
        m = missing_by_year.set_index("coluna")
        m = m.loc[[c for c in candidate_cols if c in m.index]]
        m = m[(m.max(axis=1) - m.min(axis=1)) >= 5]     # só as que variam
        first_ok = (m <= 5).idxmax(axis=1).astype(int)
        m = m.loc[first_ok.sort_values().index]
        fig, ax = plt.subplots(figsize=(7.5, max(4, 0.16 * len(m))))
        im = ax.imshow(m.to_numpy(), aspect="auto", cmap=SEQ_CMAP,
                       vmin=0, vmax=100)
        ax.set_xticks(range(m.shape[1]), m.columns)
        ax.set_yticks(range(len(m)), m.index, fontsize=6)
        ax.grid(False)
        col_2013 = list(m.columns).index("2013")
        ax.axvline(col_2013 - 0.5, color=SERIES[7], lw=1.5)
        ax.set_xlabel("ano de emissão")
        ax.set_ylabel("coluna")
        cb = fig.colorbar(im, ax=ax, fraction=0.03)
        cb.set_label("% de omissos")
        ax.set_title("A1. Percentagem de omissos por ano de emissão\n"
                     "(linha vermelha = início da coorte em 2013, decisão D1)")
        fig.tight_layout()
        self.footer(fig, "ficheiro accepted completo (profiling), colunas "
                         "elegíveis cuja taxa de omissos varia ≥ 5 p.p.")
        return fig, m

    def fig_a2_clipping(self, train_reg: pd.DataFrame):
        """Que efeito têm o log e o clipping nas variáveis mais extremas?"""
        d = FeatureEngineer("regressao").fit_transform(self.sample(train_reg))
        cols = [("annual_inc", True), ("revol_bal", True), ("dti", False),
                ("tot_cur_bal", True)]
        units = {"annual_inc": "US$ por ano", "revol_bal": "US$",
                 "dti": "%", "tot_cur_bal": "US$"}
        fig, axes = plt.subplots(2, 4, figsize=(11, 4.6))
        rows = []
        for j, (c, use_log) in enumerate(cols):
            x = d[c].dropna().to_numpy()
            xt = np.log1p(np.clip(x, 0, None)) if use_log else x
            clip = QuantileClipper().fit(xt.reshape(-1, 1))
            xc = clip.transform(xt.reshape(-1, 1)).ravel()
            axes[0, j].hist(x, bins=80, color=SERIES[0])
            axes[0, j].set_title(c, fontsize=8.5)
            axes[0, j].set_xlabel(f"valor original ({units[c]})",
                                  fontsize=7.5)
            axes[1, j].hist(xc, bins=80, color=SERIES[0])
            axes[1, j].set_xlabel(("log(1+x)" if use_log else "x")
                                  + " + clipping p0,5/p99,5", fontsize=7.5)
            rows.append({"coluna": c, "log": use_log,
                         "assimetria_antes": stats.skew(x),
                         "assimetria_depois": stats.skew(xc),
                         "max_antes": x.max(), "limite_sup": clip.high_[0]})
        axes[0, 0].set_ylabel("empréstimos (antes)")
        axes[1, 0].set_ylabel("empréstimos (depois)")
        fig.suptitle("A2. Variáveis extremas antes e depois do log e do "
                     "clipping aprendido", fontweight="bold")
        fig.tight_layout()
        self.footer(fig, f"{TRAIN_REG}, amostra n = {len(d):,}")
        return fig, pd.DataFrame(rows)

    # Variáveis do perfil do mutuário (A3): coluna -> (rótulo, unidade)
    PROFILE_NUMERIC = {
        "loan_amnt": ("Montante pedido", "US$"),
        "annual_inc": ("Rendimento anual", "US$"),
        "dti": ("DTI", "%"),
        "fico_range_low": ("FICO (limite inferior)", "pontos"),
        "emp_length_years": ("Anos no emprego", "anos"),
        "revol_util": ("Utilização do crédito rotativo", "%"),
        "revol_bal": ("Saldo rotativo", "US$"),
        "open_acc": ("Contas abertas", "n.º"),
        "total_acc": ("Contas no historial", "n.º"),
        "mort_acc": ("Hipotecas no historial", "n.º"),
        "inq_last_6mths": ("Consultas nos últimos 6 meses", "n.º"),
        "delinq_2yrs": ("Atrasos nos últimos 2 anos", "n.º"),
        "int_rate": ("Taxa de juro (alvo)", "%"),
    }

    @staticmethod
    def _with_emp_years(df: pd.DataFrame) -> pd.DataFrame:
        from .parsing import parse_emp_length
        if "emp_length_years" in df or "emp_length" not in df:
            return df
        out = df.copy()
        out["emp_length_years"] = parse_emp_length(out["emp_length"])
        return out

    def profile_table(self, train_reg: pd.DataFrame) -> pd.DataFrame:
        """Estatísticas descritivas do perfil do mutuário (treino completo).

        Variáveis numéricas: n, % de omissos, média, desvio-padrão e
        percentis. Variáveis categóricas: % de cada nível (linhas
        "categoria = nível", com a percentagem na coluna "media").
        """
        d = self._with_emp_years(train_reg)
        rows = []
        for col, (label, unit) in self.PROFILE_NUMERIC.items():
            if col not in d:
                continue
            x = pd.to_numeric(d[col], errors="coerce")
            q = x.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
            rows.append({"variavel": col, "descricao": label, "unidade": unit,
                         "n": int(x.notna().sum()),
                         "pct_omissos": 100 * x.isna().mean(),
                         "media": x.mean(), "dp": x.std(),
                         "p01": q[0.01], "p25": q[0.25], "mediana": q[0.5],
                         "p75": q[0.75], "p99": q[0.99]})
        shares = {
            "term": d["term"].map(lambda t: f"{int(t)} meses"
                                  if pd.notna(t) else "omisso"),
            "application_type": d["application_type"].astype("string"),
            "home_ownership": d["home_ownership"].astype("string"),
            "purpose": d["purpose"].astype("string"),
        }
        for col, s in shares.items():
            pct = s.fillna("omisso").value_counts(normalize=True) * 100
            for level, v in pct.items():
                rows.append({"variavel": f"{col} = {level}",
                             "descricao": "% dos empréstimos", "unidade": "%",
                             "n": int(len(s)), "pct_omissos": np.nan,
                             "media": v})
        return pd.DataFrame(rows)

    def fig_a3_borrower_profile(self, train_reg: pd.DataFrame):
        """Quem são os mutuários? Distribuições das variáveis principais."""
        d = self._with_emp_years(train_reg)
        table = self.profile_table(train_reg)
        panels = [("loan_amnt", "US$", 1.0), ("annual_inc", "US$", 0.99),
                  ("dti", "%", 0.995), ("fico_range_low", "pontos", 1.0),
                  ("emp_length_years", "anos", 1.0),
                  ("revol_util", "%", 0.995)]
        fig, axes = plt.subplots(2, 4, figsize=(12, 5.4))
        axes = axes.ravel()
        for ax, (col, unit, upper) in zip(axes[:6], panels):
            x = pd.to_numeric(d[col], errors="coerce").dropna()
            label = self.PROFILE_NUMERIC[col][0]
            if col in ("fico_range_low", "emp_length_years"):
                counts = x.value_counts(normalize=True).sort_index() * 100
                width = 3.5 if col == "fico_range_low" else 0.75
                ax.bar(counts.index, counts.to_numpy(), width=width,
                       color=SERIES[0])
                ax.set_ylabel("% dos empréstimos")
            else:
                hi = x.quantile(upper)
                ax.hist(x[x <= hi], bins=60, color=SERIES[0])
                ax.set_ylabel("empréstimos")
            med = x.median()
            ax.axvline(med, color=TEXT, lw=1, ls="--")
            ax.text(0.98, 0.95, f"mediana {med:,.0f}".replace(",", " "),
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=7.5, color=TEXT,
                    bbox=dict(facecolor="white", edgecolor="none",
                              alpha=0.85, pad=1.5))
            cut = ("" if upper >= 1 else
                   f" (até p{upper * 100:g})".replace(".", ","))
            ax.set_title(f"{label}{cut}", fontsize=9)
            ax.set_xlabel(unit, fontsize=8)
        # categorias: habitação e finalidade (as 7 mais comuns + restantes)
        for ax, col, top_n in ((axes[6], "home_ownership", 3),
                               (axes[7], "purpose", 7)):
            s = d[col].astype("string").fillna("omisso")
            top = s.value_counts().index[:top_n]
            s = s.where(s.isin(top), "restantes")
            pct = s.value_counts(normalize=True) * 100
            pct = pct.sort_values()
            ax.barh(range(len(pct)), pct.to_numpy(), color=SERIES[0])
            ax.set_yticks(range(len(pct)), pct.index, fontsize=7)
            for k, v in enumerate(pct.to_numpy()):
                ax.text(v + 0.5, k, f"{v:.0f}%", va="center", fontsize=7,
                        color=TEXT)
            ax.set_xlim(0, pct.max() * 1.25)
            ax.set_xlabel("% dos empréstimos", fontsize=8)
            ax.set_title("Habitação" if col == "home_ownership"
                         else "Finalidade", fontsize=9)
            ax.grid(axis="y", visible=False)
        fig.suptitle("A3. Perfil do mutuário", fontweight="bold")
        fig.tight_layout()
        self.footer(fig, f"{TRAIN_REG}, n = {len(d):,}; linha tracejada = "
                         "mediana")
        return fig, table

    # =======================================================================
    # B. Alvos
    # =======================================================================
    def fig_b1_int_rate(self, train_reg: pd.DataFrame):
        """Como se distribui a taxa de juro, no total e por prazo?"""
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=False)
        bins = np.arange(5, 31.5, 0.5)
        axes[0].hist(train_reg["int_rate"], bins=bins, color=SERIES[0])
        axes[0].set_title("Distribuição global")
        axes[0].set_ylabel("empréstimos")
        for k, (t, g) in enumerate(train_reg.groupby("term")):
            axes[1].hist(g["int_rate"], bins=bins, histtype="step", lw=2,
                         color=SERIES[k], label=f"{int(t)} meses",
                         density=True)
        axes[1].set_title("Por prazo (densidade)")
        axes[1].set_ylabel("densidade")
        axes[1].legend()
        for ax in axes:
            ax.set_xlabel("int_rate (%)")
        fig.suptitle("B1. Taxa de juro (alvo da regressão)", fontweight="bold")
        fig.tight_layout()
        self.footer(fig, f"{TRAIN_REG}, n = {len(train_reg):,}")
        table = train_reg.groupby("term")["int_rate"].describe()
        return fig, table

    def fig_b2_rate_by_subgrade(self, train_reg: pd.DataFrame):
        """A taxa é quase determinada pelo sub_grade? (porque é proibido)"""
        g = train_reg.groupby("sub_grade")["int_rate"]
        q = g.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack()
        q = q.loc[sorted(q.index)]
        y = train_reg["int_rate"]
        means = g.transform("mean")
        eta2 = 1 - ((y - means) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        fig, ax = plt.subplots(figsize=(10, 3.6))
        x = np.arange(len(q))
        ax.vlines(x, q[0.05], q[0.95], color=SERIES[0], lw=1)
        ax.bar(x, q[0.75] - q[0.25], bottom=q[0.25], color=SERIES[0],
               width=0.6, alpha=0.6)
        ax.scatter(x, q[0.5], color=TEXT, s=10, zorder=3)
        ax.set_xticks(x, q.index, fontsize=7, rotation=90)
        ax.set_xlabel("sub-grau atribuído pela LendingClub")
        ax.set_ylim(bottom=min(q[0.05].min(), q[0.5].min()) - 1)
        ax.set_ylabel("int_rate (%)")
        ax.set_title(f"B2. Taxa de juro por sub_grade: o sub_grade explica "
                     f"{eta2:.1%} da variância (η²)")
        self.footer(fig, f"{TRAIN_REG}; barra = IQR, linha = p5–p95, "
                         "ponto = mediana")
        q["eta2_global"] = eta2
        return fig, q

    def fig_b3_class_balance(self, train_clf: pd.DataFrame):
        """Como evolui o equilíbrio das 3 classes ao longo do tempo?"""
        sem = (train_clf["issue_d"].dt.year.astype(str) + "S"
               + ((train_clf["issue_d"].dt.month > 6) + 1).astype(str))
        share = pd.crosstab(sem, train_clf["target_class"], normalize="index")
        counts = pd.crosstab(sem, train_clf["target_class"])
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
        for k, ax in enumerate(axes):
            ax.plot(share.index, share[k] * 100, marker="o",
                    color=CLASS_COLORS[k], markersize=4)
            ax.set_title(CLASS_NAMES[k])
            ax.set_ylabel("% dos empréstimos do semestre")
            ax.set_xlabel("semestre de emissão")
            ax.tick_params(axis="x", rotation=60, labelsize=7)
        fig.suptitle("B3. Proporção de cada classe por semestre de emissão",
                     fontweight="bold")
        fig.tight_layout()
        self.footer(fig, f"{TRAIN_CLF}, n = {len(train_clf):,}")
        return fig, counts.join(share.add_prefix("pct_") * 100)

    # =======================================================================
    # C. Relações com os alvos
    # =======================================================================
    def fig_c1_rate_relations(self, train_reg: pd.DataFrame):
        """Como se relaciona a taxa com FICO, DTI e peso do empréstimo?"""
        d = FeatureEngineer("regressao").fit_transform(self.sample(train_reg))
        cols = [("fico_range_low", "FICO (limite inferior)"),
                ("dti", "DTI (%)"), ("loan_to_income", "loan_to_income")]
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
        rows = []
        for ax, (c, label) in zip(axes, cols):
            s = d[[c, "int_rate"]].dropna()
            s = s[s[c] <= s[c].quantile(0.995)]
            hb = ax.hexbin(s[c], s["int_rate"], gridsize=45, cmap=SEQ_CMAP,
                           mincnt=1, bins="log")
            ax.set_xlabel(label)
            ax.set_ylabel("int_rate (%)")
            ax.grid(False)
            rho = stats.spearmanr(s[c], s["int_rate"]).statistic
            ax.set_title(f"Spearman ρ = {rho:.2f}", fontsize=9)
            rows.append({"variavel": c, "spearman": rho})
        fig.colorbar(hb, ax=axes, fraction=0.02, label="nº empréstimos (log)")
        fig.suptitle("C1. Taxa de juro vs. perfil de crédito",
                     fontweight="bold", y=1.02)
        self.footer(fig, f"{TRAIN_REG}, amostra n = {len(d):,}")
        return fig, pd.DataFrame(rows)

    def fig_c2_default_by_decile(self, train_clf: pd.DataFrame):
        """O risco de default sobe de forma monótona com as variáveis?"""
        d = FeatureEngineer("classificacao").fit_transform(train_clf)
        is_def = (d["target_class"] == 2).astype(int)
        cols = ["dti", "fico_range_low", "loan_to_income", "dti_post_loan"]
        fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
        tables = []
        for ax, c in zip(axes, cols):
            dec = pd.qcut(d[c], 10, duplicates="drop")
            g = pd.DataFrame({"x": d[c], "y": is_def, "dec": dec}).groupby(
                "dec", observed=True).agg(x=("x", "median"), k=("y", "sum"),
                                          n=("y", "size"))
            lo, hi = wilson_ci(g["k"], g["n"])
            p = g["k"] / g["n"]
            ax.errorbar(g["x"], p * 100, yerr=[(p - lo) * 100, (hi - p) * 100],
                        color=SERIES[2], marker="o", markersize=5, capsize=2)
            ax.set_xlabel(f"{c} (mediana do decil)")
            g["taxa_default_pct"] = p * 100
            g["variavel"] = c
            tables.append(g.reset_index(drop=True))
        axes[0].set_ylabel("% Default")
        fig.suptitle("C2. Taxa de default por decil (IC 95% de Wilson)",
                     fontweight="bold")
        fig.tight_layout()
        self.footer(fig, f"{TRAIN_CLF}, n = {len(d):,}")
        return fig, pd.concat(tables)

    def fig_c3_default_by_category(self, train_clf: pd.DataFrame):
        """Que categorias têm mais default?"""
        is_def = (train_clf["target_class"] == 2).astype(int)
        overall = is_def.mean() * 100
        cats = ["purpose", "grade", "term", "home_ownership"]
        cat_title = {"purpose": "finalidade (purpose)", "grade": "grau (grade)",
                     "term": "prazo em meses (term)",
                     "home_ownership": "habitação (home_ownership)"}
        fig, axes = plt.subplots(1, 4, figsize=(13, 4.2),
                                 gridspec_kw={"width_ratios": [2, 1.2, 0.8, 1]})
        tables = []
        for ax, c in zip(axes, cats):
            g = pd.DataFrame({"c": train_clf[c].astype(str), "y": is_def}
                             ).groupby("c").agg(k=("y", "sum"), n=("y", "size"))
            g = g[g["n"] >= 100]
            g["p"] = g["k"] / g["n"] * 100
            g = g.sort_values("p") if c == "purpose" else g.sort_index()
            lo, hi = wilson_ci(g["k"], g["n"])
            y = np.arange(len(g))
            ax.barh(y, g["p"], color=SERIES[2], height=0.6)
            ax.errorbar(g["p"], y, xerr=[g["p"] - lo * 100, hi * 100 - g["p"]],
                        fmt="none", ecolor=TEXT, capsize=2, lw=1)
            ax.set_yticks(y, g.index, fontsize=7.5)
            ax.axvline(overall, color=TEXT_2, ls="--", lw=1)
            ax.set_title(cat_title[c])
            ax.set_xlabel("% Default")
            g["variavel"] = c
            tables.append(g)
        fig.suptitle(f"C3. Taxa de default por categoria (tracejado = média "
                     f"global {overall:.1f}%; categorias com n ≥ 100)",
                     fontweight="bold")
        fig.tight_layout()
        self.footer(fig, f"{TRAIN_CLF}, n = {len(train_clf):,}")
        return fig, pd.concat(tables)

    def fig_c4_class_conditional(self, train_clf: pd.DataFrame):
        """As distribuições diferem entre classes?"""
        d = FeatureEngineer("classificacao").fit_transform(
            self.sample(train_clf, stratify="target_class"))
        cols = ["fico_range_low", "int_rate", "dti", "revol_util",
                "loan_to_income", "credit_history_years"]
        units = {"fico_range_low": "pontos", "int_rate": "%", "dti": "%",
                 "revol_util": "%", "loan_to_income": "rácio",
                 "credit_history_years": "anos"}
        fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
        rows = []
        for ax, c in zip(axes.ravel(), cols):
            data = [d.loc[d["target_class"] == k, c].dropna() for k in (0, 1, 2)]
            bp = ax.boxplot(data, showfliers=False, patch_artist=True,
                            widths=0.55, medianprops={"color": TEXT})
            for patch, k in zip(bp["boxes"], (0, 1, 2)):
                patch.set_facecolor(CLASS_COLORS[k])
                patch.set_alpha(0.75)
            ax.set_xticks([1, 2, 3], [CLASS_NAMES[k] for k in (0, 1, 2)],
                          fontsize=7.5)
            ax.set_title(c, fontsize=9)
            ax.set_ylabel(units[c], fontsize=8)
            rows.append({"variavel": c, **{f"mediana_{CLASS_NAMES[k]}":
                                           np.median(x) for k, x in
                                           zip((0, 1, 2), data)}})
        fig.suptitle("C4. Distribuições por classe (sem outliers no desenho)",
                     fontweight="bold")
        fig.tight_layout()
        self.footer(fig, f"{TRAIN_CLF}, amostra estratificada n = {len(d):,}")
        return fig, pd.DataFrame(rows)

    # =======================================================================
    # D. Associações
    # =======================================================================
    def fig_d1_correlation(self, train_clf: pd.DataFrame,
                           numeric_cols: List[str], threshold: float = 0.9):
        """Que famílias de colunas são redundantes entre si?"""
        d = FeatureEngineer("classificacao").fit_transform(
            self.sample(train_clf, n=50_000))
        cols = [c for c in numeric_cols if c in d.columns
                and d[c].nunique() > 1]
        rho = d[cols].astype("float64").rank().corr()
        dist = 1 - rho.abs().fillna(0).to_numpy()
        np.fill_diagonal(dist, 0)
        link = hierarchy.linkage(dist[np.triu_indices(len(cols), 1)],
                                 method="average")
        order = hierarchy.leaves_list(link)
        r = rho.iloc[order, order]
        fig, ax = plt.subplots(figsize=(11, 10))
        im = ax.imshow(r.to_numpy(), cmap=DIV_CMAP, vmin=-1, vmax=1)
        ax.set_xticks(range(len(r)), r.columns, rotation=90, fontsize=5)
        ax.set_yticks(range(len(r)), r.index, fontsize=5)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.03, label="Spearman ρ")
        ax.set_title("D1. Correlação de Spearman (ordenada por agrupamento "
                     "hierárquico)")
        self.footer(fig, f"{TRAIN_CLF}, amostra n = {len(d):,}")
        pairs = (rho.where(np.triu(np.ones(rho.shape, bool), 1)).stack()
                 .rename("spearman").reset_index())
        pairs.columns = ["coluna_1", "coluna_2", "spearman"]
        pairs = pairs[pairs["spearman"].abs() >= threshold].sort_values(
            "spearman", key=np.abs, ascending=False)
        return fig, pairs

    def feature_diagnostics(self, train_reg: pd.DataFrame,
                            train_clf: pd.DataFrame, raw_reg: List[str],
                            raw_clf: List[str]) -> pd.DataFrame:
        """Utilidade e redundância de cada feature (nova e original)."""
        reg = FeatureEngineer("regressao").fit_transform(self.sample(train_reg))
        clf = FeatureEngineer("classificacao").fit_transform(
            self.sample(train_clf, stratify="target_class"))
        clf = clf[clf["target_class"] != 1]           # Default vs Good
        y = (clf["target_class"] == 2).astype(int)
        rows = []
        new = set(feature_names("classificacao"))
        reg_allowed = set(feature_names("regressao")) | set(raw_reg)
        for c in list(dict.fromkeys(feature_names("classificacao") + raw_clf)):
            row = {"feature": c, "tipo": "nova" if c in new else "original"}
            if c in reg_allowed and c in reg.columns:
                s = reg[[c, "int_rate"]].dropna()
                if s[c].nunique() > 1:
                    row["spearman_int_rate"] = stats.spearmanr(
                        s[c], s["int_rate"]).statistic
            if c in clf.columns:
                x = clf[c].astype("float64")
                ok = x.notna()
                if x[ok].nunique() > 1:
                    auc = roc_auc_score(y[ok], x[ok])
                    row["auc_default"] = max(auc, 1 - auc)
                    row["sentido"] = "+" if auc >= 0.5 else "−"
            if c in FEATURE_SOURCES:
                src = [s for s in FEATURE_SOURCES[c] if s in clf.columns]
                row["max_corr_origem"] = max(
                    abs(stats.spearmanr(clf[c], clf[s],
                                        nan_policy="omit").statistic)
                    for s in src)
            rows.append(row)
        t = pd.DataFrame(rows)
        t["redundante"] = t["max_corr_origem"].abs() > 0.95
        return t

    def fig_d2_feature_diagnostics(self, diag: pd.DataFrame):
        """As features novas acrescentam informação?"""
        new = diag[diag["tipo"] == "nova"].copy()
        orig = diag[diag["tipo"] == "original"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
        a = new.dropna(subset=["spearman_int_rate"]).assign(
            v=lambda t: t["spearman_int_rate"].abs()).sort_values("v")
        axes[0].barh(a["feature"], a["v"], color=SERIES[0], height=0.6)
        axes[0].axvline(orig["spearman_int_rate"].abs().median(),
                        color=TEXT_2, ls="--", lw=1)
        axes[0].set_xlabel("|Spearman ρ| com int_rate")
        axes[0].set_title("Regressão")
        b = new.dropna(subset=["auc_default"]).sort_values("auc_default")
        axes[1].barh(b["feature"], b["auc_default"], color=SERIES[2],
                     height=0.6)
        axes[1].axvline(orig["auc_default"].median(), color=TEXT_2, ls="--",
                        lw=1)
        axes[1].set_xlim(0.5, max(0.7, b["auc_default"].max() + 0.02))
        axes[1].set_xlabel("AUC univariada (Default vs Good)")
        axes[1].set_title("Classificação")
        for ax in axes:
            ax.tick_params(axis="y", labelsize=7.5)
        fig.suptitle("D2. Poder preditivo isolado das features novas "
                     "(tracejado = mediana das colunas originais)",
                     fontweight="bold")
        fig.tight_layout()
        self.footer(fig, f"{TRAIN_REG} e {TRAIN_CLF}, amostras n = "
                         f"{self.sample_size:,}")
        return fig, diag

    # =======================================================================
    # E. Tempo e composição
    # =======================================================================
    def fig_e1_rate_by_grade_time(self, train_reg: pd.DataFrame):
        """A política de preços por grau mudou ao longo do tempo?"""
        q = train_reg["issue_d"].dt.to_period("Q").dt.to_timestamp()
        t = train_reg.groupby([q, "grade"])["int_rate"].mean().unstack()
        fig, ax = plt.subplots(figsize=(9, 3.8))
        for k, gname in enumerate(sorted(t.columns)):
            ax.plot(t.index, t[gname], color=ORDINAL_7[k], label=gname)
            ax.text(t.index[-1], t[gname].iloc[-1], f" {gname}", fontsize=8,
                    va="center", color=TEXT)
        ax.set_ylabel("int_rate médio (%)")
        ax.set_xlabel("trimestre de emissão")
        ax.set_title("E1. Taxa de juro média por grau e trimestre "
                     "(grau indicado no fim de cada linha)")
        self.footer(fig, f"{TRAIN_REG}, n = {len(train_reg):,}")
        return fig, t

    def fig_e2_composition(self, train_reg: pd.DataFrame):
        """A mistura de empréstimos mudou ao longo dos anos?"""
        year = train_reg["issue_d"].dt.year
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
        term60 = (train_reg["term"] == 60).groupby(year).mean() * 100
        axes[0].plot(term60.index, term60, marker="o", color=SERIES[0])
        axes[0].set_title("% a 60 meses")
        top = train_reg["purpose"].value_counts().index[:3]
        purp = train_reg["purpose"].where(train_reg["purpose"].isin(top),
                                          "other (restantes)")
        ps = pd.crosstab(year, purp, normalize="index") * 100
        for k, c in enumerate(ps.columns):
            axes[1].plot(ps.index, ps[c], marker="o", color=SERIES[k],
                         label=c, markersize=4)
        axes[1].legend(fontsize=7)
        axes[1].set_title("Finalidade (% do ano)")
        gs = pd.crosstab(year, train_reg["grade"], normalize="index") * 100
        bottom = np.zeros(len(gs))
        for k, c in enumerate(sorted(gs.columns)):
            axes[2].bar(gs.index, gs[c], bottom=bottom, color=ORDINAL_7[k],
                        label=c, edgecolor="white", linewidth=1)
            bottom += gs[c].to_numpy()
        axes[2].legend(ncol=7, fontsize=6.5, loc="upper center",
                       bbox_to_anchor=(0.5, -0.2))
        axes[2].set_xlabel("ano de emissão")
        axes[2].set_title("Grau (% do ano)")
        for ax in axes:
            ax.set_xticks(sorted(year.unique()))
            ax.set_ylabel("% dos empréstimos do ano")
        axes[0].set_xlabel("ano de emissão")
        axes[1].set_xlabel("ano de emissão")
        fig.suptitle("E2. Composição da carteira por ano de emissão",
                     fontweight="bold")
        fig.tight_layout()
        self.footer(fig, f"{TRAIN_REG}, n = {len(train_reg):,}")
        return fig, pd.concat({"pct_60m": term60}, axis=1).join(ps).join(gs)

    def fig_e3_policy_limits(self, train_reg: pd.DataFrame,
                             train_clf: pd.DataFrame):
        """Há limites de política visíveis (teto de empréstimo, historial)?"""
        reg = FeatureEngineer("regressao").fit_transform(train_reg)
        m = reg["issue_d"].dt.to_period("M").dt.to_timestamp()
        lti = reg.groupby(m)["loan_to_income"].agg(
            p99=lambda s: s.quantile(0.99), maximo="max")
        clf = FeatureEngineer("classificacao").fit_transform(train_clf)
        hist_years = clf["credit_history_years"].dropna()
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
        axes[0].plot(lti.index, lti["maximo"], color=SERIES[0], label="máximo")
        axes[0].plot(lti.index, lti["p99"], color=SERIES[1], label="percentil 99")
        axes[0].set_ylabel("loan_to_income (montante / rendimento)")
        axes[0].set_xlabel("mês de emissão")
        axes[0].legend()
        axes[0].set_title("Peso do empréstimo no rendimento, por mês")
        axes[1].hist(hist_years[hist_years < 10], bins=np.arange(0, 10.25, 0.25),
                     color=SERIES[0])
        axes[1].axvline(3, color=SERIES[7], lw=1.5)
        axes[1].set_xlabel("credit_history_years (anos, na originação)")
        axes[1].set_ylabel("mutuários")
        axes[1].set_title(f"Historial < 10 anos (mínimo = "
                          f"{hist_years.min():.2f} anos)")
        fig.suptitle("E3. Limites de política visíveis nos dados",
                     fontweight="bold")
        fig.tight_layout()
        self.footer(fig, f"esquerda: {TRAIN_REG}; direita: {TRAIN_CLF}")
        table = lti.copy()
        table["min_historial_anos_clf"] = hist_years.min()
        return fig, table

    # =======================================================================
    # F. Rejeitados e estados
    # =======================================================================
    def fig_f1_volumes(self, accepted_by_year: pd.Series,
                       rejected_by_year: pd.Series):
        """Quantos pedidos foram aceites e rejeitados por ano?"""
        t = pd.DataFrame({"aceites": accepted_by_year,
                          "rejeitados": rejected_by_year}).dropna()
        t["taxa_aprovacao_pct"] = 100 * t["aceites"] / (t["aceites"]
                                                        + t["rejeitados"])
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
        x = np.arange(len(t))
        axes[0].bar(x - 0.2, t["aceites"] / 1e6, width=0.38, color=SERIES[0],
                    label="aceites")
        axes[0].bar(x + 0.2, t["rejeitados"] / 1e6, width=0.38,
                    color=SERIES[1], label="rejeitados")
        axes[0].set_xticks(x, t.index.astype(int))
        axes[0].set_ylabel("milhões de pedidos")
        axes[0].set_xlabel("ano")
        axes[0].legend()
        axes[0].set_title("Volume")
        axes[1].plot(t.index.astype(int), t["taxa_aprovacao_pct"], marker="o",
                     color=SERIES[0])
        axes[1].set_xticks(t.index.astype(int))
        axes[1].set_ylabel("% aprovados")
        axes[1].set_xlabel("ano")
        axes[1].set_title("Taxa de aprovação")
        fig.suptitle("F1. Pedidos aceites e rejeitados por ano",
                     fontweight="bold")
        fig.tight_layout()
        self.footer(fig, "aceites: coorte de regressão 2013–2016; rejeitados: "
                         "contagens completas do profiling")
        return fig, t

    def fig_f2_risk_score(self, rejected: pd.DataFrame,
                          accepted: pd.DataFrame, change_date: pd.Timestamp):
        """O Risk_Score muda de escala em novembro de 2013?"""
        r = rejected.dropna(subset=["risk_score"])
        m = r["application_date"].dt.to_period("M").dt.to_timestamp()
        q = r.groupby(m)["risk_score"].quantile([0.25, 0.5, 0.75]).unstack()
        fico_mid = (accepted["fico_range_low"] + accepted["fico_range_high"]) / 2
        a = fico_mid.groupby(accepted["issue_d"]).median()
        fig, ax = plt.subplots(figsize=(9.5, 3.6))
        ax.fill_between(q.index, q[0.25], q[0.75], color=SERIES[1], alpha=0.25,
                        linewidth=0)
        ax.plot(q.index, q[0.5], color=SERIES[1],
                label="rejeitados: Risk_Score (mediana e IQR)")
        ax.plot(a.index, a, color=SERIES[0],
                label="aceites: FICO médio do intervalo (mediana)")
        ax.axvline(change_date, color=TEXT, ls="--", lw=1)
        ax.text(change_date, ax.get_ylim()[0], " mudança de pontuação\n "
                f"({change_date:%d/%m/%Y})", va="bottom", fontsize=7.5)
        ax.set_ylabel("pontuação")
        ax.set_xlabel("mês do pedido (recusados) ou da emissão (aceites)")
        ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.2),
                  ncol=2)
        ax.set_title("F2. Pontuação de risco dos rejeitados vs. FICO dos aceites")
        self.footer(fig, "rejeitados: amostra 1% 2013–2016; aceites: coorte "
                         "de regressão 2013–2016")
        return fig, q.join(a.rename("fico_aceites_mediana"), how="outer")

    def fig_f3_states(self, states: pd.DataFrame):
        """Os estados diferem em aprovação e risco?"""
        s = states.dropna(subset=["taxa_aprovacao_pct", "taxa_default_pct"])
        s = s[s["n_aceites"] >= 1000]
        fig, ax = plt.subplots(figsize=(8, 5))
        size = 15 + 250 * s["n_aceites"] / s["n_aceites"].max()
        ax.scatter(s["taxa_aprovacao_pct"], s["taxa_default_pct"], s=size,
                   color=SERIES[0], alpha=0.7, edgecolor="white", linewidth=1)
        ext = pd.concat([s.nlargest(4, "taxa_default_pct"),
                         s.nsmallest(4, "taxa_default_pct"),
                         s.nlargest(3, "taxa_aprovacao_pct"),
                         s.nsmallest(3, "taxa_aprovacao_pct"),
                         s.nlargest(3, "n_aceites")])
        for st, row in ext[~ext.index.duplicated()].iterrows():
            ax.annotate(st, (row["taxa_aprovacao_pct"],
                             row["taxa_default_pct"]),
                        fontsize=7.5, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("taxa de aprovação (%)")
        ax.set_ylabel("taxa de default (%)")
        ax.set_title("F3. Estados: aprovação vs. default (área = nº de aceites)")
        self.footer(fig, "2013–2016; aceites e default do treino; rejeitados "
                         "estimados da amostra de 1%; estados com ≥ 1 000 "
                         "aceites")
        return fig, s
