"""Fase 6: fichas técnicas, pacotes dos modelos e demonstração da monitorização.

Não treina nada: usa os modelos que o run_models.py gravou em
outputs/models/<tarefa>/. Demora poucos minutos (o mais lento é escrever os
pacotes e pontuar uma amostra do treino para a monitorização).

Como correr (raiz do projeto, .venv ativo):
    python scripts/run_deployment.py
    python scripts/run_deployment.py --sem-pacotes   # só fichas e monitorização

Passos
------
1. Ficha técnica de cada modelo de produção (D16): HGB na regressão e
   regressão logística na classificação.
2. Pacote de produção (zip): os 2 modelos, o pré-processamento gravado, as
   fichas, exemplos de pedidos, o código do pacote lendingclub e um README.
   Pacote à parte com TODOS os modelos finais (para análise).
3. Teste de carregamento: abre o zip numa pasta temporária, carrega os
   modelos e confirma que reproduz as previsões gravadas no teste.
4. Demonstração da monitorização: o que o plano teria assinalado em cada
   trimestre do teste (deriva das entradas e das previsões, deriva de
   preço, desempenho), e a evolução da política de preços (taxa média por
   grau e sub-grau). Antes, verifica o próprio monitor nos últimos 4
   trimestres do treino: uma variável cujo PSI já dá alerta dentro do
   treino é marcada como "não fiável" e não conta para o estado global.

Saídas
------
outputs/deployment/                 pacotes .zip (NÃO versionados: grandes)
outputs/models/<tarefa>/ficha_<modelo>.json|.md
outputs/tables/operacionalizacao/   fichas, entradas, PSI (teste e treino),
                                    fiabilidade do PSI, deriva de preço,
                                    indicadores, alertas, regras
outputs/figures/operacionalizacao/  O1_deriva, O2_desempenho, O3_precos
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # gera ficheiros sem abrir janelas

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

import lendingclub  # noqa: E402
from lendingclub import monitoring as M  # noqa: E402
from lendingclub.config import RANDOM_STATE, Paths  # noqa: E402
from lendingclub.deployment import (PRODUCTION, InputSchema,  # noqa: E402
                                    LoanScorer, build_model_card,
                                    card_markdown)
from lendingclub.eda import TEXT_2, FigureSaver, apply_style  # noqa: E402
from lendingclub.results import TASK_TITLE  # noqa: E402

SCORE = {"regressao": "taxa_prevista", "classificacao": "p_mau"}
PRICE_GROUP = ["int_rate", "grade_num", "sub_grade_num"]
STATUS_COLORS = ["#d9ead3", "#f6c26b", "#e06666"]   # estável/atenção/alerta
GREY = "#e3e3e3"                                     # PSI não fiável


def model_dir(paths: Paths, tarefa: str) -> Path:
    return paths.root / "outputs" / "models" / tarefa


# ---------------------------------------------------------------------------
# 1. Fichas técnicas
# ---------------------------------------------------------------------------

def write_cards(paths: Paths, out_tab: Path) -> dict:
    cards = {}
    for tarefa, nome in PRODUCTION.items():
        card = build_model_card(paths, tarefa, nome)
        md = card_markdown(card)
        d = model_dir(paths, tarefa)
        (d / f"ficha_{nome}.json").write_text(
            json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
        (d / f"ficha_{nome}.md").write_text(md, encoding="utf-8")
        (out_tab / f"ficha_{tarefa}.md").write_text(md, encoding="utf-8")
        InputSchema(tarefa).to_frame().to_csv(
            out_tab / f"entradas_{tarefa}.csv", index=False)
        cards[tarefa] = card
        print(f"  ficha: {tarefa} ({nome})")
    return cards


# ---------------------------------------------------------------------------
# 2. Pacotes
# ---------------------------------------------------------------------------

def raw_example(row: pd.Series, schema: InputSchema) -> dict:
    """Um pedido no formato do ficheiro da LendingClub (texto)."""
    ex = {}
    for c in schema.allowed:
        if c not in row or pd.isna(row[c]):
            continue
        v = row[c]
        if c == "term":
            v = f" {int(v)} months"
        elif c in ("int_rate", "revol_util"):
            v = f"{float(v):.2f}%"
        elif c in ("earliest_cr_line", "issue_d"):
            v = pd.Timestamp(v).strftime("%b-%Y")
        elif isinstance(v, (np.integer,)):
            v = int(v)
        elif isinstance(v, (np.floating, float)):
            v = float(v)
        else:
            v = str(v)
        ex[c] = v
    return ex


PACKAGE_README = """# Pacote de produção: LendingClub (UMa, Ciência de Dados 2026/27)

Modelos escolhidos para produção (decisão D16 do projeto):

| Pasta | Modelo | Momento da previsão | Saída |
|---|---|---|---|
| `regressao/` | {reg} | {reg_point} | `taxa_prevista` (p.p.) |
| `classificacao/` | {clf} | {clf_point} | `p_0`, `p_1`, `p_2`, `p_mau`, `classe_prevista` |

Cada pasta tem `preprocessador.joblib` (features + transformações aprendidas
no treino), `modelo.joblib`, a ficha técnica (`ficha.md` / `ficha.json`) e
exemplos de pedidos (`exemplo_pedidos.csv`, formato processado, e
`exemplo_pedido_bruto.json`, formato do ficheiro da LendingClub).

## Como usar

```bash
pip install -e codigo/          # instala o pacote lendingclub (classes do pipeline)
```

```python
import json
from lendingclub.deployment import LoanScorer

taxa = LoanScorer.from_package(".", "regressao")
risco = LoanScorer.from_package(".", "classificacao")

pedido = json.load(open("classificacao/exemplo_pedido_bruto.json"))
print(risco.check(pedido).summary())     # validação das entradas
print(risco.predict(pedido))             # probabilidades de cada desfecho
```

Os pedidos com colunas proibidas no momento da previsão (por exemplo, a taxa
ou o grau no modelo de regressão, ou qualquer informação de pagamentos) são
recusados. Ver as fichas técnicas para as entradas, o desempenho e os limites.

## Versões usadas no treino

{versions}

Usar as mesmas versões (sobretudo do scikit-learn) ao carregar os modelos.
"""


def build_packages(paths: Paths, cards: dict, dep: Path) -> Path:
    pkg = dep / "pacote_producao"
    if pkg.exists():
        shutil.rmtree(pkg)
    for tarefa, nome in PRODUCTION.items():
        d, src = pkg / tarefa, model_dir(paths, tarefa)
        d.mkdir(parents=True)
        shutil.copy2(src / "preprocessador.joblib", d)
        shutil.copy2(src / f"modelo_{nome}.joblib", d / "modelo.joblib")
        (d / "ficha.json").write_text(json.dumps(cards[tarefa], indent=2,
                                                 ensure_ascii=False),
                                      encoding="utf-8")
        (d / "ficha.md").write_text(card_markdown(cards[tarefa]),
                                    encoding="utf-8")
        schema = InputSchema(tarefa)
        test = pd.read_parquet(paths.processed_dir / f"{tarefa}_teste.parquet")
        ex = test.sample(5, random_state=RANDOM_STATE)
        keep = ["id"] + [c for c in schema.allowed + ["emp_length_years"]
                         if c in ex]
        ex[keep].to_csv(d / "exemplo_pedidos.csv", index=False)
        full = test.dropna(subset=schema.required)
        (d / "exemplo_pedido_bruto.json").write_text(json.dumps(
            raw_example(full.iloc[0], schema), indent=2, ensure_ascii=False),
            encoding="utf-8")
    code = pkg / "codigo"
    pkg_src = Path(lendingclub.__file__).resolve().parent
    shutil.copytree(pkg_src, code / "src" / "lendingclub",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(pkg_src.parents[1] / "pyproject.toml", code)
    v = cards["regressao"]["versoes"]
    (pkg / "requirements.txt").write_text(
        "\n".join(f"{k}=={val}" for k, val in v.items() if k != "python")
        + "\npyarrow\n", encoding="utf-8")
    (pkg / "README.md").write_text(PACKAGE_README.format(
        reg=PRODUCTION["regressao"], clf=PRODUCTION["classificacao"],
        reg_point=cards["regressao"]["momento_da_previsao"],
        clf_point=cards["classificacao"]["momento_da_previsao"],
        versions=", ".join(f"{k} {val}" for k, val in v.items())),
        encoding="utf-8")
    prod_zip = dep / "lendingclub_producao.zip"
    _zip_dir(pkg, prod_zip, zipfile.ZIP_DEFLATED)

    # Todos os modelos finais (para análise; os .joblib já vêm comprimidos)
    finals = dep / "lendingclub_modelos_finais.zip"
    with zipfile.ZipFile(finals, "w", zipfile.ZIP_STORED) as z:
        for tarefa in PRODUCTION:
            src = model_dir(paths, tarefa)
            for f in sorted(src.glob("*.joblib")) + [src / "teste_resumo.csv"]:
                z.write(f, f"modelos/{tarefa}/{f.name}")
        z.writestr("modelos/LEIA-ME.md", (
            "Todos os modelos finais da Fase 4, treinados no treino completo "
            "de cada tarefa.\nCarregar com joblib.load (precisa do pacote "
            "lendingclub instalado: classes do pipeline e o kNN/MLP "
            "próprios; o MLP precisa também do PyTorch).\n"
            "Pré-processar com o preprocessador.joblib da mesma tarefa e "
            "converter para float32 antes de prever.\n"
            "Métricas no teste: teste_resumo.csv.\n"))
    for f in (prod_zip, finals):
        print(f"  pacote: {f.name} ({f.stat().st_size / 1e6:.1f} MB)")
    return prod_zip


def _zip_dir(folder: Path, target: Path, method) -> None:
    with zipfile.ZipFile(target, "w", method) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(folder))


# ---------------------------------------------------------------------------
# 3. Teste de carregamento
# ---------------------------------------------------------------------------

def smoke_test(paths: Paths, prod_zip: Path, out_tab: Path,
               n: int = 3000) -> None:
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(prod_zip) as z:
            z.extractall(tmp)
        for tarefa, nome in PRODUCTION.items():
            s = LoanScorer.from_package(Path(tmp), tarefa)
            test = pd.read_parquet(paths.processed_dir
                                   / f"{tarefa}_teste.parquet")
            test = test.sample(min(n, len(test)), random_state=RANDOM_STATE)
            out = s.predict(test, strict=False)
            ref = pd.read_parquet(model_dir(paths, tarefa)
                                  / f"previsoes_{nome}.parquet")
            m = out.merge(ref, on="id", suffixes=("", "_gravado"))
            if tarefa == "regressao":
                diff = np.abs(m["taxa_prevista"] - m["previsto"]).max()
            else:
                diff = max(np.abs(m[f"p_{c}"] - m[f"p_{c}_gravado"]).max()
                           for c in (0, 1, 2))
            ok = len(m) == len(test) and diff < 1e-6
            raw = json.loads((Path(tmp) / tarefa / "exemplo_pedido_bruto.json"
                              ).read_text(encoding="utf-8"))
            one = s.predict(raw)          # strict: tem de passar a validação
            print(f"  carregamento {tarefa}: {len(m)} previsões, diferença "
                  f"máxima {diff:.1e} -> {'OK' if ok else 'FALHOU'}; pedido "
                  f"bruto -> {one.iloc[0].to_dict()}")
            rows.append({"tarefa": tarefa, "modelo": nome,
                         "previsoes_comparadas": len(m),
                         "diferenca_maxima": diff, "resultado":
                         "OK" if ok else "FALHOU",
                         "pedido_exemplo": json.dumps(
                             one.iloc[0].to_dict(), default=str)})
    pd.DataFrame(rows).to_csv(out_tab / "teste_carregamento.csv", index=False)
    if not all(r["resultado"] == "OK" for r in rows):
        raise SystemExit("O pacote não reproduz as previsões gravadas")


# ---------------------------------------------------------------------------
# 4. Demonstração da monitorização
# ---------------------------------------------------------------------------

def top_variables(paths: Paths, tarefa: str, k: int = 10) -> list:
    # A importância por permutação foi calculada para o HGB (Fase 4); serve
    # de guia para as variáveis a vigiar também na logística.
    res = paths.tables_dir / "resultados"
    files = sorted(res.glob(f"{tarefa}_importancia_*.csv"),
                   key=lambda f: not f.stem.endswith("_hgb"))
    imp = pd.read_csv(files[0])
    out = []
    for v in imp.sort_values("importancia", ascending=False)["variavel"]:
        out += PRICE_GROUP if v.startswith("preço") else [v]
        if len(out) >= k:
            break
    return out[:k]


def quarter(dates: pd.Series) -> pd.Series:
    return pd.to_datetime(dates).dt.to_period("Q").astype(str)


def recent_train(train: pd.DataFrame, n_quarters: int = 4,
                 per_quarter: int = 50_000) -> pd.DataFrame:
    """Últimos trimestres do treino (amostra por trimestre), para verificar
    o monitor dentro do treino."""
    q = quarter(train["issue_d"])
    keep = sorted(q.unique())[-n_quarters:]
    d = train.assign(periodo=q)
    return pd.concat([g.sample(min(per_quarter, len(g)),
                               random_state=RANDOM_STATE)
                      for p, g in d[d["periodo"].isin(keep)]
                      .groupby("periodo", sort=True)])


def features_with_score(s: LoanScorer, fe, df: pd.DataFrame, tarefa: str,
                        score=None) -> pd.DataFrame:
    F = fe.transform(s.standardize(df))
    F[SCORE[tarefa]] = (s.predict(df, strict=False)[SCORE[tarefa]]
                        .to_numpy() if score is None else score)
    return F


def monitoring_demo(paths: Paths, out_tab: Path, n_ref: int) -> dict:
    results = {}
    for tarefa, nome in PRODUCTION.items():
        t0 = time.perf_counter()
        s = LoanScorer.load(tarefa, model_dir(paths, tarefa))
        fe = s.preprocessor.named_steps["features"]
        train = pd.read_parquet(paths.processed_dir
                                / f"{tarefa}_treino.parquet")
        ref = train.sample(min(n_ref, len(train)),
                           random_state=RANDOM_STATE)
        recent = recent_train(train)
        grid_ref = M.price_reference(train)
        grid_month = str(pd.to_datetime(train["issue_d"]).max()
                         .to_period("M"))
        del train
        test = pd.read_parquet(paths.processed_dir / f"{tarefa}_teste.parquet")
        F_ref = features_with_score(s, fe, ref, tarefa)
        variables = [v for v in top_variables(paths, tarefa) if v in F_ref]
        cat = [v for v in variables
               if not pd.api.types.is_numeric_dtype(F_ref[v])]
        mon = M.PSIMonitor().fit(F_ref, [v for v in variables
                                         if v not in cat] + [SCORE[tarefa]],
                                 cat)

        # Verificação do monitor dentro do treino (correção A)
        F_rec = features_with_score(s, fe, recent, tarefa)
        F_rec["periodo"] = recent["periodo"].to_numpy()
        in_sample = mon.psi_by_period(F_rec)
        in_sample.to_csv(out_tab / f"psi_treino_{tarefa}.csv", index=False)
        rel = M.reliability(in_sample)
        rel.to_csv(out_tab / f"fiabilidade_psi_{tarefa}.csv", index=False)
        unreliable = set(rel.loc[~rel["fiavel"], "variavel"])
        pred = pd.read_parquet(model_dir(paths, tarefa)
                               / f"previsoes_{nome}.parquet")
        if tarefa == "classificacao":
            pred["p_mau"] = pred["p_1"] + pred["p_2"]
        else:
            pred = pred.rename(columns={"previsto": "taxa_prevista"})
        test = test.merge(pred.drop(columns="real"), on="id")
        test["periodo"] = quarter(test["issue_d"])
        F_test = features_with_score(s, fe, test, tarefa,
                                     test[SCORE[tarefa]].to_numpy())
        F_test["periodo"] = test["periodo"].to_numpy()
        psi = mon.psi_by_period(F_test)
        psi["tipo"] = np.where(psi["variavel"] == SCORE[tarefa], "previsão",
                               "entrada")
        psi["fiavel"] = ~psi["variavel"].isin(unreliable)
        psi.to_csv(out_tab / f"psi_{tarefa}.csv", index=False)
        # Para as variáveis não fiáveis: proporção por classe de valores,
        # nos trimestres do treino e do teste (mostra de onde vem o PSI)
        both = pd.concat([F_rec, F_test], ignore_index=True)
        for v in sorted(unreliable):
            if mon.binnings_[v].kind == "numerica":
                mon.class_table(both, v).to_csv(
                    out_tab / f"psi_classes_{tarefa}_{v}.csv", index=False)

        # Deriva de preço face à grelha do fim do treino (correção B)
        price = M.price_drift_indicators(test, grid_ref)
        price.to_csv(out_tab / f"deriva_preco_{tarefa}.csv", index=False)

        perf = test.rename(columns={
            "int_rate" if tarefa == "regressao" else "target_class": "real"})
        if tarefa == "regressao":
            perf = perf.rename(columns={"taxa_prevista": "previsto"})
            first = perf[perf["periodo"] == perf["periodo"].min()]
            base = float(np.sqrt(np.mean((first["real"]
                                          - first["previsto"]) ** 2)))
            ind = M.regression_indicators(perf, base)
            perf_states = ["estado_vies", "estado_rmse"]
        else:
            first = perf[perf["periodo"] == perf["periodo"].min()]
            b = M.baseline_classification(first)
            base = b["auc"]
            ind = M.classification_indicators(perf, b["auc"], b["ratio"])
            perf_states = ["estado_auc", "estado_calibracao"]
        ind.to_csv(out_tab / f"indicadores_{tarefa}.csv", index=False)

        rows = []
        for p, g in psi.groupby("periodo", sort=True):
            sc = g.loc[g["tipo"] == "previsão", "psi"].iloc[0]
            g = g[g["fiavel"]]                 # só as variáveis fiáveis
            e = g[g["tipo"] == "entrada"]
            r = ind[ind["periodo"] == p].iloc[0]
            pr = price[price["periodo"] == p].iloc[0]
            rows.append({
                "periodo": p,
                "psi_entradas_max": e["psi"].max(),
                "variavel_psi_max": (e.loc[e["psi"].idxmax(), "variavel"]
                                     if len(e) else ""),
                "n_atencao_ou_alerta": int((e["estado"] != "estável").sum()),
                "psi_previsoes": sc,
                "deriva_preco_abs": pr["deriva_preco_abs"],
                "estado_preco": pr["estado_preco"],
                **{k: r[k] for k in perf_states},
                "estado_global": M.worst(list(g["estado"])
                                         + [r[k] for k in perf_states]
                                         + [pr["estado_preco"]])})
        summ = pd.DataFrame(rows)
        summ.to_csv(out_tab / f"alertas_{tarefa}.csv", index=False)
        results[tarefa] = {"psi": psi, "ind": ind, "resumo": summ,
                           "base": base, "fiab": rel, "preco": price,
                           "mes_grelha": grid_month}
        print(f"\n  monitorização {tarefa} ({time.perf_counter() - t0:.0f}s;"
              f" linha de base = 1.º trimestre do teste: {base:.4f})")
        print("  verificação no treino (PSI máximo nos últimos 4 trimestres "
              "do treino):")
        print(rel.round(3).to_string(index=False))
        print(f"  PSI não fiável (não conta para o estado global): "
              f"{', '.join(sorted(unreliable)) or 'nenhuma'}")
        print(summ.round(3).to_string(index=False))
    M.RULES.to_csv(out_tab / "regras_monitorizacao.csv", index=False)
    return results


def pricing_grid(paths: Paths, out_tab: Path) -> pd.DataFrame:
    """Taxa média por grau e por sub-grau ao longo do tempo.

    Usa a coorte da regressão, que tem TODOS os empréstimos emitidos (também
    os Current), por isso não sofre da seleção dos já resolvidos. Mede a
    política de preços da plataforma: se a taxa de um mesmo sub-grau muda
    de um trimestre para o outro, mudou o preço, não o risco.
    """
    cols = ["issue_d", "grade", "sub_grade", "int_rate"]
    d = pd.concat([pd.read_parquet(paths.processed_dir
                                   / f"regressao_{p}.parquet", columns=cols)
                   for p in ("treino", "teste")], ignore_index=True)
    d = d[d["issue_d"] >= "2015-01-01"].copy()
    d["periodo"] = quarter(d["issue_d"])
    by_grade = (d.groupby(["periodo", "grade"], as_index=False)
                .agg(taxa_media=("int_rate", "mean"), n=("int_rate", "size")))
    sub = d.groupby(["periodo", "sub_grade"])["int_rate"].mean().unstack()
    weights = d.groupby(["periodo", "sub_grade"]).size().unstack()
    change = (sub.diff().abs() * weights).sum(axis=1) / weights.sum(axis=1)
    grid = pd.DataFrame({
        "periodo": sub.index, "taxa_media": d.groupby("periodo")[
            "int_rate"].mean().to_numpy(),
        "variacao_media_por_subgrau": change.to_numpy()})
    grid.loc[0, "variacao_media_por_subgrau"] = np.nan
    by_grade.to_csv(out_tab / "preco_por_grau_trimestre.csv", index=False)
    grid.to_csv(out_tab / "preco_variacao_trimestral.csv", index=False)
    print("\n  preços (coorte da regressão, todos os emitidos):")
    print(grid.round(3).to_string(index=False))
    return by_grade


def fig_pricing(by_grade: pd.DataFrame):
    apply_style()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    periods = sorted(by_grade["periodo"].unique())
    x = {p: i for i, p in enumerate(periods)}
    grades = sorted(by_grade["grade"].unique())
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(grades)))
    for g, c in zip(grades, colors):
        d = by_grade[by_grade["grade"] == g]
        ax.plot([x[p] for p in d["periodo"]], d["taxa_media"], "o-", ms=3,
                color=c, label=f"grau {g}")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.12 * (hi - lo))       # espaço para as legendas
    for p, lab in (("2017Q1", "início do teste da classificação"),
                   ("2018Q1", "início do teste da regressão")):
        if p in x:
            ax.axvline(x[p] - 0.5, color=TEXT_2, ls=":", lw=1)
            ax.annotate(lab, (x[p] - 0.5, ax.get_ylim()[1]), fontsize=7,
                        color=TEXT_2, ha="left", va="top", xytext=(3, -3),
                        textcoords="offset points")
    ax.set_xticks(range(len(periods)), periods, rotation=45, fontsize=7)
    ax.set(ylabel="taxa de juro média (%)", xlabel="trimestre de emissão",
           title="Política de preços: taxa média por grau e trimestre de "
                 "emissão")
    ax.legend(fontsize=7, ncol=7, loc="upper left",
              bbox_to_anchor=(0, -0.32))
    fig.tight_layout()
    return fig


def fig_drift(results: dict):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6),
                             gridspec_kw={"width_ratios": [1, 1.7]})
    cmap = ListedColormap(STATUS_COLORS + [GREY])
    for ax, tarefa in zip(axes, ("regressao", "classificacao")):
        psi = results[tarefa]["psi"]
        tab = psi.pivot(index="variavel", columns="periodo", values="psi")
        order = list(psi.drop_duplicates("variavel")["variavel"])
        tab = tab.loc[order]
        bad = set(psi.loc[~psi["fiavel"], "variavel"])
        lvl = np.digitize(tab.to_numpy(), M.PSI_LIMITS).astype(float)
        lvl[[v in bad for v in tab.index], :] = 3     # cinzento: não conta
        ax.imshow(lvl, cmap=cmap, vmin=0, vmax=3, aspect="auto")
        for i in range(tab.shape[0]):
            for j in range(tab.shape[1]):
                ax.text(j, i, f"{tab.iat[i, j]:.2f}".replace(".", ","),
                        ha="center", va="center", fontsize=7,
                        color=TEXT_2 if tab.index[i] in bad else "black")
        labels = [("► " if v == SCORE[tarefa] else "") + v
                  + (" (não fiável)" if v in bad else "") for v in tab.index]
        ax.set_yticks(range(len(tab)), labels, fontsize=7)
        ax.set_xticks(range(tab.shape[1]), tab.columns, fontsize=7,
                      rotation=45)
        ax.set_title(f"{TASK_TITLE[tarefa]}: PSI face ao treino")
        ax.set_xlabel("trimestre de emissão (teste)")
        ax.grid(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c)
               for c in STATUS_COLORS + [GREY]]
    fig.legend(handles, ["estável (< 0,10)", "atenção (0,10–0,25)",
                         "alerta (≥ 0,25)",
                         "não fiável (PSI ≥ 0,25 já no treino)"],
               loc="lower center", ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, -0.09))
    fig.text(0.01, -0.13, "Linhas: as 10 variáveis mais importantes e "
             "(►) a previsão do modelo. Colunas: trimestre de emissão do "
             "teste. As variáveis a cinzento não contam para o estado "
             "global.", fontsize=7, color=TEXT_2)
    fig.tight_layout()
    return fig


def fig_performance(results: dict):
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.4))
    axes = axes.ravel()
    r = results["regressao"]["ind"]
    c = results["classificacao"]["ind"]
    panels = [
        (axes[0], [(r, "regressão")], "vies",
         "viés da regressão (prevista − real, p.p.)",
         M.LIMITS["vies_abs"], True),
        (axes[1], [(c, "classificação")], "queda_auc",
         "queda da AUC bom vs. mau (classificação)",
         M.LIMITS["auc_queda"], False),
        (axes[2], [(c, "classificação")], "desvio_calibracao",
         "variação do rácio observado/previsto (classificação)",
         M.LIMITS["calibracao_rel"], False),
        (axes[3], [(results["classificacao"]["preco"], "classificação"),
                   (results["regressao"]["preco"], "regressão")],
         "deriva_preco_abs",
         "deriva de preço: |taxa − grelha do fim do treino| (p.p.)",
         M.LIMITS["preco_abs"], False),
    ]
    ylabels = ["viés (p.p.)", "queda da AUC", "variação relativa",
               "deriva (p.p.)"]
    for ax, lab in zip(axes, ylabels):
        ax.set_ylabel(lab, fontsize=8)
    for ax in axes[2:]:
        ax.set_xlabel("trimestre de emissão (teste)", fontsize=8)
    periods = sorted(set(c["periodo"]) | set(r["periodo"]))
    xpos = {p: i for i, p in enumerate(periods)}
    line_colors = {"classificação": "#257de0", "regressão": "#7a3fb0"}
    grid_month = {"classificação": results["classificacao"]["mes_grelha"],
                  "regressão": results["regressao"]["mes_grelha"]}
    for ax, series, col, lab, lim, sym in panels:
        for d, name in series:
            label = (f"{name} (grelha de {grid_month[name]})"
                     if col == "deriva_preco_abs" else name)
            ax.plot([xpos[p] for p in d["periodo"]], d[col], "o-",
                    color=line_colors[name], label=label)
        for lo, col_ in zip(lim, STATUS_COLORS[1:]):
            ax.axhline(lo, color=col_, lw=1.2, ls="--")
            if sym:
                ax.axhline(-lo, color=col_, lw=1.2, ls="--")
        ax.axhline(0, color=TEXT_2, lw=0.6)
        ax.set_xticks(range(len(periods)), periods, rotation=45, fontsize=7)
        ax.set_xlim(-0.5, len(periods) - 0.5)
        ax.set_title(lab, fontsize=9)
        if len(series) > 1:
            ax.legend(fontsize=7, loc="best")
    fig.text(0.01, -0.05, "Tracejado: limiares de atenção (amarelo) e de "
             "ação (vermelho) do plano de monitorização. Linha de base: 1.º "
             "trimestre do teste (desempenho) e grelha de preços do último "
             "mês do treino (preço).", fontsize=7, color=TEXT_2)
    fig.tight_layout()
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sem-pacotes", action="store_true",
                    help="não cria os zip (só fichas e monitorização)")
    ap.add_argument("--amostra-ref", type=int, default=100_000,
                    help="linhas do treino usadas como referência do PSI")
    args = ap.parse_args()

    paths = Paths()
    out_tab = paths.tables_dir / "operacionalizacao"
    out_tab.mkdir(parents=True, exist_ok=True)
    dep = paths.root / "outputs" / "deployment"
    dep.mkdir(parents=True, exist_ok=True)
    saver = FigureSaver(paths.figures_dir / "operacionalizacao")

    print("1. Fichas técnicas")
    cards = write_cards(paths, out_tab)
    if not args.sem_pacotes:
        print("2. Pacotes")
        prod_zip = build_packages(paths, cards, dep)
        print("3. Teste de carregamento")
        smoke_test(paths, prod_zip, out_tab)
    print("4. Monitorização (demonstração no teste)")
    res = monitoring_demo(paths, out_tab, args.amostra_ref)
    saver.save(fig_drift(res), "O1_deriva")
    saver.save(fig_performance(res), "O2_desempenho")
    saver.save(fig_pricing(pricing_grid(paths, out_tab)), "O3_precos")
    print(f"\nTabelas: {out_tab}\nFiguras: {saver.out_dir}\nPacotes: {dep}")


if __name__ == "__main__":
    main()
