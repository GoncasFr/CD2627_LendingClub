"""Conversões determinísticas: texto -> datas e números.

"Determinístico" significa que o resultado depende apenas do próprio valor
(ex.: tirar o '%' de '10%'), nunca de estatísticas aprendidas com os dados.
Por isso estas funções podem ser aplicadas antes da partição treino/teste
sem risco de leakage (o enunciado distingue explicitamente os dois casos).
"""

from __future__ import annotations

import pandas as pd

# Meses em inglês fixos: não depende da "locale" do sistema operativo.
_MONTHS = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}

_EMP_LENGTH_YEARS = {
    "< 1 year": 0, "1 year": 1, "2 years": 2, "3 years": 3, "4 years": 4,
    "5 years": 5, "6 years": 6, "7 years": 7, "8 years": 8, "9 years": 9,
    "10+ years": 10,
}


def dates_from_year_month(year: pd.Series, month: pd.Series) -> pd.Series:
    """Constrói datas (dia 1) a partir de ano e mês; omissos -> NaT."""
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
    """'Dec-2015' -> Timestamp(2015-12-01). Valores inválidos -> NaT."""
    s = series.astype("string").str.strip()
    parts = s.str.extract(r"^([A-Za-z]{3})-(\d{4})$")
    month = parts[0].str.title().map(_MONTHS)
    return dates_from_year_month(parts[1], month)


def parse_term_months(series: pd.Series) -> pd.Series:
    """' 36 months' -> 36 (Int64, aceita omissos)."""
    return pd.to_numeric(
        series.astype("string").str.extract(r"(\d+)")[0], errors="coerce"
    ).astype("Int64")


def parse_percent(series: pd.Series) -> pd.Series:
    """'10%' -> 10.0; já numérico fica igual. Inválidos -> NaN."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype("float64")
    return pd.to_numeric(
        series.astype("string").str.strip().str.rstrip("%"), errors="coerce"
    ).astype("float64")


def parse_emp_length(series: pd.Series) -> pd.Series:
    """'10+ years' -> 10.0, '< 1 year' -> 0.0; omisso continua omisso.

    O omisso NÃO é imputado aqui: a sua taxa cresce ao longo dos anos
    (0% em 2007 -> 8,5% em 2018), o que sugere "sem emprego declarado".
    O pipeline imputa a mediana do treino e acrescenta uma indicação de
    omisso, para o modelo poder usar o facto de o valor faltar.
    """
    return series.astype("string").str.strip().map(_EMP_LENGTH_YEARS).astype(
        "float64"
    )


def add_months(dates: pd.Series, months: pd.Series) -> pd.Series:
    """Soma um número inteiro de meses a datas (dia 1). Omissos -> NaT."""
    total = (
        dates.dt.year * 12 + dates.dt.month - 1
        + pd.to_numeric(months, errors="coerce").astype("float64")
    )
    return dates_from_year_month(total // 12, total % 12 + 1)
