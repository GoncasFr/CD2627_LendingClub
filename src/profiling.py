"""Profiling (auditoria inicial) dos ficheiros brutos da LendingClub.

Objetivo
--------
Antes de decidir coortes, partições temporais ou elegibilidade de colunas,
precisamos de FACTOS sobre os dados brutos. Este módulo lê os dois ficheiros
originais (accepted e rejected) e produz tabelas de auditoria em
``outputs/profiling/``. Nenhuma transformação aprendida é aplicada aqui:
apenas contagens e estatísticas descritivas sobre os ficheiros completos.

Como correr (a partir da raiz do projeto):
    python src/profiling.py
    python src/profiling.py --skip-rejected          # só o ficheiro accepted
    python src/profiling.py --data-dir outra/pasta   # dados noutra pasta

Ficheiros gerados (outputs/profiling/):
    accepted_column_profile.csv     perfil das 151 colunas + grupo do enunciado
    accepted_missing_by_year.csv    % de omissos por coluna e ano de emissão
    accepted_status_by_year_term.csv  contagem de loan_status por ano e prazo
    accepted_maturity_by_vintage.csv  maturação contratual vs. data do snapshot
    accepted_joint_applicability.csv  omissos dos campos joint por tipo de pedido
    rejected_profile.csv            perfil das 9 colunas do ficheiro rejected
    rejected_by_year.csv            pedidos rejeitados por ano
    rejected_by_state.csv           pedidos rejeitados por estado
    profiling_report.txt            resumo legível de todos os resultados
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Utilitários de parsing determinístico
# ---------------------------------------------------------------------------

# Mapeamento fixo de meses em inglês. Evita depender da "locale" do sistema
# operativo (num Linux em português, "%b" poderia esperar "dez" em vez de "Dec").
_MONTHS = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}


def dates_from_year_month(year: pd.Series, month: pd.Series) -> pd.Series:
    """Constrói datas (dia 1) a partir de séries de ano e mês.

    Aceita valores omissos (NaN / pd.NA): essas linhas ficam como NaT.
    Construímos o texto 'AAAA-MM-01' e convertemos com formato fixo, o que
    evita o erro 'cannot convert NA to integer' do pandas 3 quando se passa
    um dicionário com inteiros omissos a pd.to_datetime.
    """
    y = pd.to_numeric(year, errors="coerce").astype("Float64")
    m = pd.to_numeric(month, errors="coerce").astype("Float64")
    valid = y.notna() & m.notna()
    text = pd.Series(pd.NA, index=year.index, dtype="string")
    text[valid] = (
        y[valid].astype("int64").astype("string").str.zfill(4) + "-"
        + m[valid].astype("int64").astype("string").str.zfill(2) + "-01"
    )
    return pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")


def parse_month_year(series: pd.Series) -> pd.Series:
    """Converte texto no formato 'Dec-2015' para datetime (dia 1 do mês).

    Valores omissos ou fora do formato esperado ficam como NaT.
    """
    s = series.astype("string").str.strip()
    parts = s.str.extract(r"^([A-Za-z]{3})-(\d{4})$")
    month = parts[0].str.title().map(_MONTHS)
    return dates_from_year_month(parts[1], month)


def parse_term_months(series: pd.Series) -> pd.Series:
    """Converte ' 36 months' -> 36 (inteiro com suporte a omissos)."""
    return pd.to_numeric(
        series.astype("string").str.extract(r"(\d+)")[0], errors="coerce"
    ).astype("Int64")


def parse_percent(series: pd.Series) -> pd.Series:
    """Converte '10%' ou '493.6%' -> 10.0 / 493.6 (float)."""
    return pd.to_numeric(
        series.astype("string").str.strip().str.rstrip("%"), errors="coerce"
    )


# ---------------------------------------------------------------------------
# Classificação das colunas segundo o enunciado (secção "Note on data leakage")
# ---------------------------------------------------------------------------

class SpecColumnGroups:
    """Agrupa as colunas do ficheiro accepted conforme as regras do enunciado.

    Isto NÃO é a decisão final de elegibilidade: é o ponto de partida que nos
    diz que colunas o enunciado já classificou e quais ficam por decidir.
    """

    TARGET = {"loan_status"}

    LEAKAGE_EXPLICIT = {
        "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv",
        "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
        "recoveries", "collection_recovery_fee", "last_pymnt_d",
        "last_pymnt_amnt", "next_pymnt_d", "last_credit_pull_d",
        "last_fico_range_high", "last_fico_range_low",
        "debt_settlement_flag", "debt_settlement_flag_date",
    }
    LEAKAGE_PREFIXES = ("hardship_", "settlement_", "orig_projected_additional_accrued_interest",
                        "payment_plan_start_date", "deferral_term")

    BASELINE = {
        "emp_title", "emp_length", "home_ownership", "annual_inc",
        "addr_state", "zip_code", "dti", "fico_range_low", "fico_range_high",
        "earliest_cr_line", "delinq_2yrs", "inq_last_6mths", "open_acc",
        "total_acc", "pub_rec", "pub_rec_bankruptcies", "mort_acc",
        "revol_bal", "revol_util", "tot_cur_bal", "tot_hi_cred_lim",
        "bc_util", "bc_open_to_buy", "mo_sin_old_rev_tl_op",
        "num_actv_rev_tl", "pct_tl_nvr_dlq", "tax_liens",
    }

    PRIOR_CREDIT = {
        "collections_12_mths_ex_med", "chargeoff_within_12_mths",
        "acc_now_delinq", "tot_coll_amt",
    }

    TASK_DEPENDENT = {
        "loan_amnt", "term", "purpose", "title", "int_rate", "grade",
        "sub_grade", "installment", "verification_status",
        "verification_status_joint", "funded_amnt", "funded_amnt_inv",
        "initial_list_status", "disbursement_method", "issue_d",
    }

    ADMIN = {"id", "member_id", "url", "desc", "policy_code", "pymnt_plan"}

    @classmethod
    def group_of(cls, col: str) -> str:
        """Devolve o grupo do enunciado a que a coluna pertence."""
        if col in cls.TARGET:
            return "alvo"
        if col in cls.LEAKAGE_EXPLICIT or col.startswith(cls.LEAKAGE_PREFIXES):
            return "leakage_proibida"
        if col in cls.ADMIN:
            return "administrativa"
        if col in cls.TASK_DEPENDENT:
            return "depende_da_tarefa"
        if col in cls.BASELINE:
            return "baseline_candidata"
        if col in cls.PRIOR_CREDIT:
            return "historial_bureau_previo"
        if (
            col == "application_type"
            or col.endswith("_joint")
            or col.startswith("sec_app_")
        ):
            return "joint_secundario"
        return "por_decidir"


# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------

@dataclass
class ProfilingConfig:
    """Caminhos e parâmetros do profiling."""

    data_dir: Path
    out_dir: Path
    accepted_file: str = "accepted_2007_to_2018Q4.csv"
    rejected_file: str = "rejected_2007_to_2018Q4.csv"
    rejected_chunksize: int = 1_000_000
    rejected_sample_frac: float = 0.01  # amostra para quantis aproximados
    random_state: int = 42

    @property
    def accepted_path(self) -> Path:
        return self.data_dir / self.accepted_file

    @property
    def rejected_path(self) -> Path:
        return self.data_dir / self.rejected_file


# ---------------------------------------------------------------------------
# Profiling do ficheiro ACCEPTED
# ---------------------------------------------------------------------------

class AcceptedProfiler:
    """Auditoria do ficheiro de empréstimos concedidos (151 colunas)."""

    def __init__(self, config: ProfilingConfig):
        self.config = config
        self.df: Optional[pd.DataFrame] = None
        self.junk_rows: int = 0
        self.report: List[str] = []

    # -- carregamento ------------------------------------------------------
    def load(self) -> pd.DataFrame:
        path = self.config.accepted_path
        if not path.exists():
            raise FileNotFoundError(f"Não encontrei o ficheiro: {path}")
        print(f"-> A ler {path.name} (pode demorar 1-3 minutos)...")
        t0 = time.perf_counter()
        df = pd.read_csv(path, low_memory=False)
        print(f"   {len(df):,} linhas x {df.shape[1]} colunas "
              f"em {time.perf_counter() - t0:.1f}s")

        # O ficheiro do Kaggle tem linhas de "rodapé" (ex.: 'Total amount
        # funded in policy code 1: ...') sem montante nem data. São lixo
        # estrutural, não empréstimos: contamo-las e removemo-las.
        junk_mask = df["loan_amnt"].isna() & df["issue_d"].isna()
        self.junk_rows = int(junk_mask.sum())
        df = df.loc[~junk_mask].copy()

        # Parsing determinístico (não aprende nada com os dados)
        df["_issue_date"] = parse_month_year(df["issue_d"])
        df["_issue_year"] = df["_issue_date"].dt.year.astype("Int64")
        df["_term_months"] = parse_term_months(df["term"])
        self.df = df
        return df

    # -- 1. perfil por coluna ------------------------------------------------
    def column_profile(self) -> pd.DataFrame:
        df = self.df
        cols = [c for c in df.columns if not c.startswith("_")]
        rows = []
        for col in cols:
            s = df[col]
            n_missing = int(s.isna().sum())
            row: Dict[str, object] = {
                "coluna": col,
                "grupo_enunciado": SpecColumnGroups.group_of(col),
                "dtype": str(s.dtype),
                "n_omissos": n_missing,
                "pct_omissos": round(100 * n_missing / len(df), 3),
                "n_unicos": int(s.nunique(dropna=True)),
            }
            if pd.api.types.is_numeric_dtype(s):
                v = s.dropna()
                if len(v):
                    q = v.quantile([0.01, 0.5, 0.99])
                    row.update({
                        "min": v.min(), "p01": q.loc[0.01],
                        "mediana": q.loc[0.5], "p99": q.loc[0.99],
                        "max": v.max(),
                        "n_zeros": int((v == 0).sum()),
                        "n_negativos": int((v < 0).sum()),
                    })
            else:
                top = s.value_counts(dropna=True).head(3)
                row["top3_valores"] = " | ".join(
                    f"{str(k)[:40]} ({v:,})" for k, v in top.items()
                )
            rows.append(row)
        return pd.DataFrame(rows)

    # -- 2. omissos por ano (evidência de "schema drift") --------------------
    def missing_by_year(self) -> pd.DataFrame:
        df = self.df
        cols = [c for c in df.columns if not c.startswith("_")]
        table = (
            df[cols].isna().groupby(df["_issue_year"]).mean().T * 100
        ).round(1)
        table.index.name = "coluna"
        return table

    # -- 3. loan_status por ano e prazo --------------------------------------
    def status_by_year_term(self) -> pd.DataFrame:
        df = self.df
        return (
            df.groupby(["_issue_year", "_term_months", "loan_status"])
            .size()
            .unstack("loan_status", fill_value=0)
            .rename_axis(index=["ano_emissao", "prazo_meses"])
        )

    # -- 4. data do snapshot (observation cutoff) -----------------------------
    def snapshot_dates(self) -> Dict[str, object]:
        """Estima a data de extração dos dados a partir de várias colunas.

        O enunciado pede que o corte de observação seja JUSTIFICADO e não
        inferido apenas da data mais recente de pagamento agendado. Por isso
        comparamos várias fontes de data independentes.
        """
        df = self.df
        out: Dict[str, object] = {}
        for col in ["issue_d", "last_pymnt_d", "next_pymnt_d",
                    "last_credit_pull_d"]:
            if col in df.columns:
                d = parse_month_year(df[col])
                out[f"{col}_max"] = d.max()
                # mês mais frequente entre os 'Current' (onde existe)
                cur = d[df["loan_status"] == "Current"].dropna()
                if len(cur):
                    out[f"{col}_moda_em_Current"] = cur.mode().iloc[0]
        return out

    # -- 5. maturação contratual por vintage ---------------------------------
    def maturity_by_vintage(self, snapshot: pd.Timestamp) -> pd.DataFrame:
        """Para cada ano de emissão e prazo: quantos empréstimos já atingiram
        a maturidade contratual (issue_d + prazo) à data do snapshot, e qual a
        composição de estados. É a base para escolher a janela de maturação.
        """
        df = self.df
        # Maturidade = issue_date + prazo em meses (cálculo vetorizado)
        months_total = (
            df["_issue_date"].dt.year * 12 + df["_issue_date"].dt.month - 1
            + df["_term_months"].astype("float")
        )
        maturity = dates_from_year_month(
            months_total // 12, (months_total % 12) + 1
        )
        tmp = pd.DataFrame({
            "ano_emissao": df["_issue_year"],
            "prazo_meses": df["_term_months"],
            "maturo_no_snapshot": maturity <= snapshot,
            "current": df["loan_status"].eq("Current"),
            "fully_paid": df["loan_status"].str.endswith(
                "Fully Paid", na=False),
            "charged_off_default": df["loan_status"].str.contains(
                "Charged Off|^Default$", regex=True, na=False
            ),
            "late_grace": df["loan_status"].str.contains(
                "Late|Grace", regex=True, na=False
            ),
        })
        agg = tmp.groupby(["ano_emissao", "prazo_meses"]).agg(
            n=("current", "size"),
            pct_maturo=("maturo_no_snapshot", "mean"),
            pct_current=("current", "mean"),
            pct_fully_paid=("fully_paid", "mean"),
            pct_charged_off_default=("charged_off_default", "mean"),
            pct_late_grace=("late_grace", "mean"),
        )
        pct_cols = [c for c in agg.columns if c.startswith("pct_")]
        agg[pct_cols] = (agg[pct_cols] * 100).round(2)
        return agg

    # -- 6. duplicados e mutuários repetidos ---------------------------------
    def duplicates(self) -> Dict[str, object]:
        df = self.df
        cols = [c for c in df.columns if not c.startswith("_")]
        return {
            "linhas_lixo_removidas": self.junk_rows,
            "ids_duplicados": int(df["id"].duplicated().sum()),
            "linhas_totalmente_duplicadas": int(df[cols].duplicated().sum()),
            "pct_member_id_omisso": round(
                100 * df["member_id"].isna().mean(), 2
            ) if "member_id" in df.columns else "coluna ausente",
        }

    # -- 7. campos joint: não-aplicável vs. omisso ---------------------------
    def joint_applicability(self) -> pd.DataFrame:
        df = self.df
        joint_cols = [
            c for c in df.columns
            if c.endswith("_joint") or c.startswith("sec_app_")
        ]
        if not joint_cols or "application_type" not in df.columns:
            return pd.DataFrame()
        table = (
            df[joint_cols].isna().groupby(df["application_type"]).mean().T
            * 100
        ).round(2)
        table.index.name = "coluna (% omissos por tipo de pedido)"
        return table

    # -- execução completa ---------------------------------------------------
    def run(self) -> None:
        out = self.config.out_dir
        self.load()
        df = self.df
        r = self.report
        r.append("=" * 78)
        r.append("FICHEIRO ACCEPTED")
        r.append("=" * 78)
        r.append(f"Linhas válidas: {len(df):,} | Colunas originais: "
                 f"{len([c for c in df.columns if not c.startswith('_')])}")
        r.append(f"Período de emissão: {df['_issue_date'].min():%Y-%m} a "
                 f"{df['_issue_date'].max():%Y-%m}")

        print("-> Perfil por coluna...")
        prof = self.column_profile()
        prof.to_csv(out / "accepted_column_profile.csv", index=False)
        r.append("\nColunas por grupo do enunciado:")
        for g, n in prof["grupo_enunciado"].value_counts().items():
            r.append(f"  - {g}: {n}")
        r.append("\nColunas 'por_decidir' (precisam de decisão nossa):")
        r.append("  " + ", ".join(
            prof.loc[prof["grupo_enunciado"] == "por_decidir", "coluna"]
        ))

        print("-> Omissos por ano...")
        self.missing_by_year().to_csv(out / "accepted_missing_by_year.csv")

        print("-> Estados por ano e prazo...")
        sbt = self.status_by_year_term()
        sbt.to_csv(out / "accepted_status_by_year_term.csv")
        r.append("\nValores de loan_status (todos):")
        for k, v in df["loan_status"].value_counts(dropna=False).items():
            r.append(f"  - {k}: {v:,}")

        print("-> Datas de snapshot...")
        snap = self.snapshot_dates()
        r.append("\nIndicadores da data de extração (snapshot):")
        for k, v in snap.items():
            r.append(f"  - {k}: {v:%Y-%m}" if pd.notna(v) else f"  - {k}: NaT")
        snapshot = snap.get("issue_d_max")
        if pd.notna(snapshot):
            print("-> Maturação por vintage...")
            mat = self.maturity_by_vintage(snapshot)
            mat.to_csv(out / "accepted_maturity_by_vintage.csv")
            r.append(f"\nMaturação calculada face a {snapshot:%Y-%m} "
                     "(ver accepted_maturity_by_vintage.csv)")

        print("-> Duplicados...")
        r.append("\nDuplicados e identificadores:")
        for k, v in self.duplicates().items():
            r.append(f"  - {k}: {v}")

        print("-> Campos joint...")
        joint = self.joint_applicability()
        if not joint.empty:
            joint.to_csv(out / "accepted_joint_applicability.csv")
            r.append("\nTipos de pedido (application_type):")
            for k, v in df["application_type"].value_counts().items():
                r.append(f"  - {k}: {v:,}")


# ---------------------------------------------------------------------------
# Profiling do ficheiro REJECTED (leitura por blocos)
# ---------------------------------------------------------------------------

class RejectedProfiler:
    """Auditoria do ficheiro de pedidos rejeitados (9 colunas, ~27 M linhas).

    O ficheiro é lido por blocos (chunks) para não carregar tudo em memória.
    Em cada bloco acumulamos contagens; no fim juntamos tudo.
    """

    def __init__(self, config: ProfilingConfig):
        self.config = config
        self.report: List[str] = []

    def run(self) -> None:
        cfg = self.config
        path = cfg.rejected_path
        if not path.exists():
            raise FileNotFoundError(f"Não encontrei o ficheiro: {path}")
        print(f"-> A ler {path.name} por blocos de "
              f"{cfg.rejected_chunksize:,} linhas...")

        n_rows = 0
        missing: Optional[pd.Series] = None
        n_unique_states: set = set()
        risk_zero = risk_pos = 0
        dti_unparsable = dti_over_100 = dti_over_1000 = dti_negative = 0
        amount_zero = 0
        date_min = date_max = None
        by_year: Dict[int, int] = {}
        by_state: Dict[str, int] = {}
        emp_counts: Dict[str, int] = {}
        policy_counts: Dict[str, int] = {}
        samples = []
        rng = np.random.RandomState(cfg.random_state)

        t0 = time.perf_counter()
        reader = pd.read_csv(path, chunksize=cfg.rejected_chunksize,
                             low_memory=False)
        for i, chunk in enumerate(reader, 1):
            n_rows += len(chunk)
            m = chunk.isna().sum()
            missing = m if missing is None else missing.add(m, fill_value=0)

            risk = pd.to_numeric(chunk["Risk_Score"], errors="coerce")
            risk_zero += int((risk == 0).sum())
            risk_pos += int((risk > 0).sum())

            dti_raw = chunk["Debt-To-Income Ratio"]
            dti = parse_percent(dti_raw)
            dti_unparsable += int((dti.isna() & dti_raw.notna()).sum())
            dti_over_100 += int((dti > 100).sum())
            dti_over_1000 += int((dti > 1000).sum())
            dti_negative += int((dti < 0).sum())

            amount = pd.to_numeric(chunk["Amount Requested"], errors="coerce")
            amount_zero += int((amount == 0).sum())

            dates = pd.to_datetime(chunk["Application Date"],
                                   format="%Y-%m-%d", errors="coerce")
            dmin, dmax = dates.min(), dates.max()
            date_min = dmin if date_min is None else min(date_min, dmin)
            date_max = dmax if date_max is None else max(date_max, dmax)

            for k, v in dates.dt.year.value_counts().items():
                by_year[int(k)] = by_year.get(int(k), 0) + int(v)
            for k, v in chunk["State"].value_counts().items():
                by_state[k] = by_state.get(k, 0) + int(v)
            for k, v in chunk["Employment Length"].value_counts(
                    dropna=False).items():
                emp_counts[str(k)] = emp_counts.get(str(k), 0) + int(v)
            for k, v in chunk["Policy Code"].value_counts(
                    dropna=False).items():
                policy_counts[str(k)] = policy_counts.get(str(k), 0) + int(v)

            # amostra aleatória reprodutível para quantis aproximados
            samp = pd.DataFrame({
                "amount": amount, "risk": risk.where(risk > 0), "dti": dti,
            }).sample(frac=cfg.rejected_sample_frac, random_state=rng)
            samples.append(samp)
            print(f"   bloco {i}: {n_rows:,} linhas lidas "
                  f"({time.perf_counter() - t0:.0f}s)")

        sample = pd.concat(samples)
        out = cfg.out_dir

        prof = pd.DataFrame({
            "coluna": missing.index,
            "n_omissos": missing.values.astype(int),
            "pct_omissos": (100 * missing.values / n_rows).round(3),
        })
        prof.to_csv(out / "rejected_profile.csv", index=False)
        pd.Series(by_year, name="n_rejeitados").sort_index().rename_axis(
            "ano").to_csv(out / "rejected_by_year.csv")
        pd.Series(by_state, name="n_rejeitados").sort_values(
            ascending=False).rename_axis("estado").to_csv(
            out / "rejected_by_state.csv")

        q = sample.quantile([0.01, 0.25, 0.5, 0.75, 0.99]).round(2)

        r = self.report
        r.append("\n" + "=" * 78)
        r.append("FICHEIRO REJECTED")
        r.append("=" * 78)
        r.append(f"Linhas: {n_rows:,}")
        r.append(f"Período: {date_min:%Y-%m-%d} a {date_max:%Y-%m-%d}")
        r.append("\nOmissos por coluna:")
        for _, row in prof.iterrows():
            r.append(f"  - {row['coluna']}: {row['n_omissos']:,} "
                     f"({row['pct_omissos']}%)")
        r.append(f"\nRisk_Score = 0 (tratar como omisso): {risk_zero:,}")
        r.append(f"Risk_Score > 0: {risk_pos:,}")
        r.append(f"DTI não convertível: {dti_unparsable:,}")
        r.append(f"DTI > 100%: {dti_over_100:,} | > 1000%: {dti_over_1000:,}"
                 f" | negativo: {dti_negative:,}")
        r.append(f"Amount Requested = 0: {amount_zero:,}")
        r.append("\nQuantis aproximados (amostra de "
                 f"{len(sample):,} linhas, {cfg.rejected_sample_frac:.0%}):")
        r.append(q.to_string())
        r.append("\nPolicy Code:")
        for k, v in policy_counts.items():
            r.append(f"  - {k}: {v:,}")
        r.append("\nEmployment Length:")
        for k, v in sorted(emp_counts.items(), key=lambda x: -x[1]):
            r.append(f"  - {k}: {v:,}")


# ---------------------------------------------------------------------------
# Ponto de entrada
# ---------------------------------------------------------------------------

def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Profiling dos dados brutos")
    parser.add_argument("--data-dir", type=Path,
                        default=project_root / "datasets")
    parser.add_argument("--out-dir", type=Path,
                        default=project_root / "outputs" / "profiling")
    parser.add_argument("--skip-rejected", action="store_true")
    parser.add_argument("--skip-accepted", action="store_true")
    args = parser.parse_args()

    cfg = ProfilingConfig(data_dir=args.data_dir, out_dir=args.out_dir)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    report: List[str] = []
    if not args.skip_accepted:
        acc = AcceptedProfiler(cfg)
        acc.run()
        report += acc.report
        del acc  # liberta memória antes do ficheiro rejected
    if not args.skip_rejected:
        rej = RejectedProfiler(cfg)
        rej.run()
        report += rej.report

    report.append(f"\nTempo total: {time.perf_counter() - t0:.0f}s")
    text = "\n".join(report)
    (cfg.out_dir / "profiling_report.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\nResultados guardados em: {cfg.out_dir}")


if __name__ == "__main__":
    main()