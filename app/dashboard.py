"""Dashboard do projeto LendingClub (Fase 6, opcional).

Permite, sem escrever código:
  - prever a taxa e o risco de um empréstimo novo (com validação e
    explicação);
  - pontuar um ficheiro de pedidos e ver a deriva face ao treino;
  - explorar os resultados da modelação e das análises de sensibilidade;
  - treinar um modelo numa amostra e compará-lo com o de produção.

Como abrir (raiz do projeto, .venv ativo):
    pip install streamlit          # só da primeira vez
    streamlit run app/dashboard.py
Abre no navegador em http://localhost:8501.

Precisa dos modelos gravados (run_models.py) e do run_deployment.py; as
páginas de lote e de treino precisam também dos dados processados.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from lendingclub.config import CLASS_NAMES, RANDOM_STATE, Paths
from lendingclub.deployment import (PREDICTION_POINT, PRODUCTION,
                                    InputSchema, LoanScorer, evaluate,
                                    retrain)
from lendingclub.models.registry import models_for
from lendingclub.monitoring import RULES, PSIMonitor

PATHS = Paths()
MODELS = PATHS.root / "outputs" / "models"
TABLES = PATHS.tables_dir
FIGS = PATHS.figures_dir
TASK_LABEL = {"regressao": "Regressão (taxa de juro)",
              "classificacao": "Classificação (desfecho)"}
TASK_EN = {"regressao": "regression", "classificacao": "classification"}
METRICS = {"regressao": ["rmse", "mae", "r2"],
           "classificacao": ["f1_macro", "auc_macro", "accuracy",
                             "recall_c1", "recall_c2"]}

st.set_page_config(page_title="LendingClub: taxa e risco", layout="wide")


# ---------------------------------------------------------------------------
# Carregamento (em cache: só se lê uma vez por sessão)
# ---------------------------------------------------------------------------

@st.cache_resource
def scorer(task: str) -> LoanScorer:
    return LoanScorer.load(task, MODELS / task)


@st.cache_data
def table(rel: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / rel)


@st.cache_data
def data(task: str, part: str, n: int) -> pd.DataFrame:
    d = pd.read_parquet(PATHS.processed_dir / f"{task}_{part}.parquet")
    return d.sample(min(n, len(d)), random_state=RANDOM_STATE)


def example() -> dict:
    f = (PATHS.root / "outputs" / "deployment" / "pacote_producao"
         / "classificacao" / "exemplo_pedido_bruto.json")
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    return {"loan_amnt": 15000, "term": " 36 months", "annual_inc": 65000,
            "dti": 18.5, "purpose": "debt_consolidation",
            "home_ownership": "RENT", "fico_range_low": 690,
            "emp_length": "5 years", "earliest_cr_line": "Mar-2009",
            "revol_util": "55.3%", "grade": "C", "sub_grade": "C2",
            "int_rate": "13.99%", "installment": 512.6,
            "verification_status": "Source Verified"}


def _pt_int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def missing(path: Path, how: str) -> bool:
    if not path.exists():
        st.warning(f"Em falta: `{path.relative_to(PATHS.root)}`. {how}")
        return True
    return False


# ---------------------------------------------------------------------------
# Páginas
# ---------------------------------------------------------------------------

def page_overview():
    st.title("LendingClub: taxa de juro e risco de crédito")
    st.markdown(
        "Projeto de Ciência de Dados (UMa, 2026/27). Dois modelos em "
        "produção, cada um no seu **momento da previsão**:")
    c1, c2 = st.columns(2)
    for col, task in zip((c1, c2), ("regressao", "classificacao")):
        with col:
            st.subheader(TASK_LABEL[task])
            st.caption(PREDICTION_POINT[task])
            f = MODELS / task / f"ficha_{PRODUCTION[task]}.json"
            if missing(f, "Correr `python scripts/run_deployment.py`."):
                continue
            card = json.loads(f.read_text(encoding="utf-8"))
            m = card["metricas_teste"]
            keys = (["rmse", "mae", "r2"] if task == "regressao"
                    else ["f1_macro", "auc_macro", "accuracy"])
            cols = st.columns(len(keys))
            for k, cc in zip(keys, cols):
                cc.metric(k.upper().replace("_", " "), f"{m[k]:.3f}")
            st.write(f"Modelo: **{card['modelo']}**; treino "
                     f"{card['treino']['de']}–{card['treino']['ate']} "
                     f"({_pt_int(card['treino']['n'])} empréstimos); teste "
                     f"{card['teste']['de']}–{card['teste']['ate']}.")
            with st.expander("Limites"):
                for x in card["limites"]:
                    st.markdown(f"- {x}")
    f = TABLES / "sensibilidade" / "resumo" / "veredictos.csv"
    if f.exists():
        st.subheader("As suposições do desenho resistem? (análises de "
                     "sensibilidade, D17)")
        st.dataframe(table("sensibilidade/resumo/veredictos.csv"),
                     hide_index=True, width="stretch")


def _num(ex: dict, key: str, default: float, lo: float, hi: float) -> float:
    """Valor inicial de um campo, dentro dos limites do formulário."""
    try:
        v = float(str(ex.get(key, default)).rstrip("%"))
    except ValueError:
        v = default
    return min(max(v, lo), hi)


def _application_form(ex: dict) -> dict:
    st.markdown("**Candidatura** (o resto do historial de crédito vem do "
                "exemplo; edite o JSON abaixo para mudar tudo)")
    c = st.columns(4)
    app = dict(ex)
    app["loan_amnt"] = c[0].number_input(
        "Montante (USD)", 1000, 40000,
        int(_num(ex, "loan_amnt", 15000, 1000, 40000)), 500)
    term = str(ex.get("term", " 36 months")).strip()
    app["term"] = " " + c[1].selectbox("Prazo", ["36 months", "60 months"],
                                       index=0 if term.startswith("36")
                                       else 1)
    app["annual_inc"] = c[2].number_input(
        "Rendimento anual (USD)", 1000, 2_000_000,
        int(_num(ex, "annual_inc", 65000, 1000, 2_000_000)), 1000)
    app["dti"] = c[3].number_input(
        "DTI (%)", 0.0, 100.0, _num(ex, "dti", 18.0, 0.0, 100.0), 0.5)
    c = st.columns(4)
    app["fico_range_low"] = c[0].slider(
        "FICO", 600, 850, int(_num(ex, "fico_range_low", 690, 600, 850)), 5)
    purposes = ["debt_consolidation", "credit_card", "home_improvement",
                "other", "major_purchase", "medical", "car", "small_business",
                "moving", "vacation", "house", "renewable_energy"]
    p = ex.get("purpose", "debt_consolidation")
    app["purpose"] = c[1].selectbox("Finalidade", purposes,
                                    index=purposes.index(p) if p in purposes
                                    else 0)
    homes = ["RENT", "MORTGAGE", "OWN", "ANY"]
    h = ex.get("home_ownership", "RENT")
    app["home_ownership"] = c[2].selectbox("Habitação", homes,
                                           index=homes.index(h)
                                           if h in homes else 0)
    lens = ["< 1 year", "1 year", "2 years", "3 years", "4 years",
            "5 years", "6 years", "7 years", "8 years", "9 years",
            "10+ years", "(não indicado)"]
    e = ex.get("emp_length") or "(não indicado)"
    el = c[3].selectbox("Antiguidade no emprego", lens,
                        index=lens.index(e) if e in lens else len(lens) - 1)
    app["emp_length"] = None if el == "(não indicado)" else el
    app.pop("emp_length_years", None)
    return app


def page_predict():
    st.title("Prever um empréstimo novo")
    for task in PRODUCTION:
        if missing(MODELS / task / "preprocessador.joblib",
                   "Correr primeiro o `run_models.py`."):
            return
    ex = example()
    app = _application_form(ex)
    with st.expander("Todos os campos (JSON, formato do ficheiro da "
                     "LendingClub)"):
        txt = st.text_area("Pedido", json.dumps(app, indent=1,
                                                ensure_ascii=False),
                           height=260)
        try:
            app = json.loads(txt)
        except json.JSONDecodeError as err:
            st.error(f"JSON inválido: {err}")
            return

    st.subheader("1. Pré-precificação: taxa de juro prevista")
    reg = scorer("regressao")
    cand = {k: v for k, v in app.items() if k not in reg.schema.forbidden}
    chk = reg.check(cand)
    if chk.em_falta_opcionais:
        st.caption(f"Imputadas como no treino: "
                   f"{', '.join(chk.em_falta_opcionais[:12])}"
                   f"{' ...' if len(chk.em_falta_opcionais) > 12 else ''}")
    try:
        pr = reg.predict(cand).iloc[0]
        rate = pr["taxa_prevista"]
        st.metric("Taxa prevista", f"{rate:.2f}%")
        if pr.get("fora_do_dominio"):
            st.warning("Pedido fora do domínio dos dados de treino (o modelo "
                       "só viu pedidos aceites pela LendingClub): "
                       f"{pr['fora_do_dominio']}. A previsão é uma "
                       "extrapolação.")
    except ValueError as err:
        st.error(str(err))
        return

    st.subheader("2. Concessão: risco depois da precificação")
    c = st.columns(4)
    grades = list("ABCDEFG")
    g0 = str(app.get("grade", "C"))
    grade = c[0].selectbox("Grau", grades, index=grades.index(g0)
                           if g0 in grades else 2)
    sub0 = str(app.get("sub_grade", f"{grade}2"))
    sub = c[1].selectbox("Sub-grau", [f"{grade}{i}" for i in range(1, 6)],
                         index=int(sub0[-1]) - 1 if sub0[:1] == grade else 1)
    ir0 = _num(app, "int_rate", float(rate), 5.0, 31.0)
    int_rate = c[2].number_input("Taxa atribuída (%)", 5.0, 31.0,
                                 round(ir0, 2), 0.01)
    # prestação de um empréstimo amortizável (o que a LendingClub calcula)
    n = int(str(app["term"]).strip()[:2])
    r = int_rate / 1200
    inst = app["loan_amnt"] * r / (1 - (1 + r) ** -n)
    c[3].metric("Prestação mensal", f"{inst:,.2f} USD")
    full = {**app, "grade": grade, "sub_grade": sub,
            "int_rate": f"{int_rate}%", "installment": round(inst, 2)}
    clf = scorer("classificacao")
    try:
        out = clf.predict(full)
    except ValueError as err:
        st.error(str(err))
        return
    p = out.iloc[0]
    if p.get("fora_do_dominio"):
        st.warning("Fora do domínio dos dados de treino: "
                   f"{p['fora_do_dominio']}. A pontuação é uma extrapolação.")
    cols = st.columns(4)
    cols[0].metric("Good standing", f"{p['p_0']:.1%}")
    cols[1].metric("At risk", f"{p['p_1']:.1%}")
    cols[2].metric("Default", f"{p['p_2']:.1%}")
    cols[3].metric("p_mau (At risk + Default)", f"{p['p_mau']:.1%}")
    st.caption("Pontuações de um modelo treinado com pesos de classe "
               "equilibrados: servem para ORDENAR o risco, não são "
               "probabilidades calibradas (ver a ficha técnica).")
    if hasattr(clf.model, "coef_"):
        st.markdown("**Porquê?** Contribuição de cada tema para o risco "
                    "face a Good standing (log-odds; positivo = mais risco)")
        e = clf.explain(full, by="tema")
        st.bar_chart(e.pivot_table(index="tema", columns="classe",
                                   values="contribuicao", fill_value=0),
                     horizontal=True, height=300)
        with st.expander("Detalhe por variável"):
            st.caption("Variáveis muito correlacionadas (ex.: montante e "
                       "prestação) têm contribuições grandes e de sinais "
                       "opostos que se anulam: por isso o resumo é por "
                       "tema.")
            st.dataframe(clf.explain(full, by="coluna", top=10),
                         hide_index=True, width="stretch")


def page_batch():
    st.title("Pontuar um lote e verificar a deriva")
    st.markdown("Carregue um CSV com pedidos (formato do ficheiro da "
                "LendingClub ou dos dados processados). Cada pedido é "
                "validado e pontuado; as distribuições comparam-se com as "
                "do treino (PSI).")
    task = st.radio("Modelo", list(PRODUCTION), format_func=TASK_LABEL.get,
                    horizontal=True)
    f = st.file_uploader("Ficheiro CSV", type="csv")
    use_test = st.checkbox("Ou usar uma amostra do teste (2 000 pedidos)",
                           value=f is None)
    if f is not None:
        batch = pd.read_csv(f, low_memory=False)
    elif use_test:
        if missing(PATHS.processed_dir / f"{task}_teste.parquet",
                   "Correr o `build_datasets.py`."):
            return
        batch = data(task, "teste", 2000)
    else:
        return
    s = scorer(task)
    chk = s.check(batch)
    st.info(f"Validação: {chk.summary()}")
    out = s.predict(batch, strict=False)
    if "fora_do_dominio" in out:
        n_out = int((out["fora_do_dominio"] != "").sum())
        st.caption(f"Fora do domínio dos dados de treino: {n_out} de "
                   f"{len(out)} pedidos (coluna fora_do_dominio).")
    st.dataframe(out.head(200), width="stretch", hide_index=True)
    st.download_button("Descarregar as previsões (CSV)",
                       out.to_csv(index=False).encode("utf-8"),
                       file_name=f"previsoes_{task}.csv")
    if missing(PATHS.processed_dir / f"{task}_treino.parquet",
               "Sem o treino não se calcula a deriva."):
        return
    with st.spinner("A calcular a deriva face ao treino..."):
        ref = data(task, "treino", 50_000)
        fe = s.preprocessor.named_steps["features"]
        F_ref, F_new = (fe.transform(s.standardize(ref)),
                        fe.transform(s.standardize(batch)))
        score = "taxa_prevista" if task == "regressao" else "p_mau"
        F_ref[score] = s.predict(ref, strict=False)[score].to_numpy()
        F_new[score] = out[score].to_numpy()
        num = [c for c in F_ref.columns if c in F_new and
               pd.api.types.is_numeric_dtype(F_ref[c]) and
               F_ref[c].nunique() > 2]
        cat = [c for c in ("purpose", "home_ownership") if c in F_new]
        t = PSIMonitor().fit(F_ref, num, cat).psi(F_new)
    st.subheader("Deriva (PSI) face ao treino")
    st.dataframe(t.sort_values("psi", ascending=False),
                 width="stretch", hide_index=True)


def page_results():
    st.title("Resultados da modelação")
    task = st.radio("Tarefa", list(PRODUCTION), format_func=TASK_LABEL.get,
                    horizontal=True)
    f = TABLES / "resultados" / f"{task}_teste.csv"
    if not missing(f, "Correr o `analyze_results.py`."):
        st.subheader("Teste (com intervalos de confiança por bootstrap)")
        st.dataframe(table(f"resultados/{task}_teste.csv"),
                     width="stretch", hide_index=True)
    f = TABLES / "resultados" / f"{task}_vc_folds_comuns.csv"
    if f.exists():
        st.subheader("Validação cruzada temporal (folds comuns)")
        st.dataframe(table(f"resultados/{task}_vc_folds_comuns.csv"),
                     width="stretch", hide_index=True)
    st.subheader("Figuras")
    groups = sorted(p.name for p in FIGS.iterdir() if p.is_dir()) \
        if FIGS.exists() else []
    if groups:
        g = st.selectbox("Grupo", groups,
                         index=groups.index("resultados")
                         if "resultados" in groups else 0)
        figs = sorted((FIGS / g).glob("*.png"))
        if figs:
            pick = st.selectbox("Figura", figs, format_func=lambda p: p.stem)
            st.image(str(pick), width="stretch")


def page_monitoring():
    st.title("Monitorização")
    st.subheader("Regras")
    st.dataframe(RULES, width="stretch", hide_index=True)
    for task in PRODUCTION:
        f = TABLES / "operacionalizacao" / f"alertas_{task}.csv"
        if missing(f, "Correr `python scripts/run_deployment.py`."):
            continue
        st.subheader(f"Demonstração no teste: {TASK_LABEL[task]}")
        st.dataframe(table(f"operacionalizacao/alertas_{task}.csv"),
                     width="stretch", hide_index=True)
        extra = [("Deriva de preço face à grelha do fim do treino",
                  f"deriva_preco_{task}.csv"),
                 ("Verificação do PSI dentro do treino (PSI máximo nos "
                  "últimos 4 trimestres; não fiável = não conta)",
                  f"fiabilidade_psi_{task}.csv")]
        for label, name in extra:
            if (TABLES / "operacionalizacao" / name).exists():
                with st.expander(label):
                    st.dataframe(table(f"operacionalizacao/{name}"),
                                 width="stretch", hide_index=True)
    for name in ("O1_deriva", "O2_desempenho", "O3_precos"):
        f = FIGS / "operacionalizacao" / f"{name}.png"
        if f.exists():
            st.image(str(f), width="stretch")


def page_train():
    st.title("Treinar um modelo (sem programar)")
    st.markdown(
        "Treina pré-processamento + modelo numa **amostra** do treino, com "
        "os hiperparâmetros que escolher, e compara com o modelo de "
        "produção numa amostra do teste. Serve para explorar: a troca do "
        "modelo de produção segue o plano de retreino (notebook 03, "
        "secção 6), que não escolhe modelos pelo teste.")
    task = st.radio("Tarefa", list(PRODUCTION), format_func=TASK_LABEL.get,
                    horizontal=True)
    for part in ("treino", "teste"):
        if missing(PATHS.processed_dir / f"{task}_{part}.parquet",
                   "Correr o `build_datasets.py`."):
            return
    specs = {s.name: s for s in models_for(TASK_EN[task])}
    resumo = MODELS / task / "teste_resumo.csv"
    best = (pd.read_csv(resumo).drop_duplicates("modelo", keep="last")
            .set_index("modelo")["params"].to_dict()
            if resumo.exists() else {})
    c = st.columns(3)
    names = [n for n in specs if n != "dummy"]
    name = c[0].selectbox("Modelo", names,
                          index=names.index(PRODUCTION[task]),
                          format_func=lambda n: f"{n} ({specs[n].family})")
    n_train = c[1].select_slider("Linhas de treino",
                                 [10_000, 25_000, 50_000, 100_000, 200_000],
                                 value=50_000)
    n_test = c[2].select_slider("Linhas de teste", [10_000, 25_000, 50_000],
                                value=25_000)
    if name in ("knn", "mlp"):
        st.caption("O kNN e o MLP são mais lentos; o MLP precisa do PyTorch.")
    default = best.get(name, "{}")
    txt = st.text_area("Hiperparâmetros (JSON; por omissão, os escolhidos "
                       "na Fase 4)", default, height=90)
    with st.expander("Espaço de pesquisa da Fase 4"):
        st.write({k: (v if isinstance(v, list) else "contínuo (log)")
                  for k, v in specs[name].space.items()})
    if st.button("Treinar e avaliar", type="primary"):
        try:
            params = json.loads(txt)
        except json.JSONDecodeError as err:
            st.error(f"JSON inválido: {err}")
            return
        train = data(task, "treino", n_train)
        test = data(task, "teste", n_test)
        with st.spinner("A treinar..."):
            t0 = time.perf_counter()
            try:
                new = retrain(task, train, name, params)
            except Exception as err:     # hiperparâmetro inválido, etc.
                st.error(f"O treino falhou: {err}")
                return
            secs = time.perf_counter() - t0
            res = pd.DataFrame({
                f"novo: {name} ({_pt_int(n_train)} linhas)":
                    evaluate(new, test),
                f"produção: {PRODUCTION[task]}":
                    evaluate(scorer(task), test)})
        # guardado na sessão: o Streamlit volta a correr a página a cada
        # clique, e sem isto o modelo perdia-se antes de o poder guardar
        st.session_state["treino"] = {
            "task": task, "name": name, "params": params, "n": n_train,
            "scorer": new, "res": res, "secs": secs, "saved": None}
    run = st.session_state.get("treino")
    if not run or run["task"] != task:
        return
    st.success(f"{run['name']} treinado em {run['secs']:.0f} s")
    res = run["res"]
    st.dataframe(res.loc[[m for m in METRICS[task] if m in res.index]],
                 width="stretch")
    st.caption("Mesma amostra do teste para os dois. O de produção foi "
               "treinado com o treino completo.")
    if run["saved"]:
        st.info(f"Guardado em `{run['saved']}`.")
    elif st.button("Guardar como candidato"):
        d = (MODELS / "candidatos"
             / f"{task}_{run['name']}_{time.strftime('%Y%m%d_%H%M%S')}")
        d.mkdir(parents=True, exist_ok=True)
        new = run["scorer"]
        joblib.dump(new.preprocessor, d / "preprocessador.joblib",
                    compress=3)
        joblib.dump(new.model, d / f"modelo_{run['name']}.joblib",
                    compress=3)
        (d / "params.json").write_text(json.dumps(
            {"modelo": run["name"], "params": run["params"],
             "n_treino": run["n"],
             "metricas_amostra_teste": res.iloc[:, 0].to_dict()},
            indent=2, default=float), encoding="utf-8")
        run["saved"] = str(d.relative_to(PATHS.root))
        st.info(f"Guardado em `{run['saved']}` (carregar com "
                "LoanScorer.load(tarefa, pasta, modelo)).")


PAGES = {"Visão geral": page_overview,
         "Prever um empréstimo": page_predict,
         "Pontuar um lote": page_batch,
         "Resultados": page_results,
         "Monitorização": page_monitoring,
         "Treinar um modelo": page_train}

choice = st.sidebar.radio("Página", list(PAGES))
st.sidebar.caption(f"Pasta do projeto: {PATHS.root}")
PAGES[choice]()
