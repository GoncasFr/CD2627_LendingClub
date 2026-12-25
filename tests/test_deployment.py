"""Testes da Fase 6: previsão para empréstimos novos e monitorização."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

from conftest import make_model_frame
from lendingclub import monitoring as M
from lendingclub.deployment import InputSchema, LoanScorer
from lendingclub.preprocessing import build_preprocessor


def _scorer(task: str) -> tuple:
    df = make_model_frame(400, seed=1)
    pre = build_preprocessor(task).fit(df)
    X = pre.transform(df).astype(np.float32)
    rng = np.random.default_rng(0)
    if task == "regressao":
        model = Ridge().fit(X, rng.uniform(5, 25, len(df)))
    else:
        model = LogisticRegression(max_iter=500).fit(
            X, rng.choice([0, 1, 2], len(df)))
    return LoanScorer(task, pre, model, "teste"), df


def test_esquema_proibe_o_preco_so_na_regressao():
    reg, clf = InputSchema("regressao"), InputSchema("classificacao")
    for c in ("int_rate", "grade", "sub_grade", "installment",
              "verification_status"):
        assert c in reg.forbidden and c not in clf.forbidden
    for s in (reg, clf):
        assert "loan_status" in s.forbidden          # o alvo
        assert "total_pymnt" in s.forbidden          # pagamentos (leakage)
        assert "earliest_cr_line" not in s.forbidden


def test_regressao_recusa_pedido_com_a_taxa():
    s, df = _scorer("regressao")
    row = df.iloc[[0]].copy()
    with pytest.raises(ValueError, match="int_rate"):
        s.predict(row)                                # strict por omissão
    out = s.predict(row, strict=False)               # descarta as proibidas
    clean = row.drop(columns=s.schema.forbidden, errors="ignore")
    assert np.isclose(out["taxa_prevista"].iloc[0],
                      s.predict(clean)["taxa_prevista"].iloc[0])


def test_formato_bruto_da_lendingclub_da_o_mesmo_resultado():
    s, df = _scorer("classificacao")
    row = df.iloc[0]
    proc = s.predict(row.to_frame().T.infer_objects(), strict=False)
    raw = {c: row[c] for c in s.schema.allowed if c in row and
           pd.notna(row[c])}
    raw["term"] = f" {int(row['term'])} months"
    raw["int_rate"] = f"{row['int_rate']}%"
    raw["revol_util"] = f"{row['revol_util']}%"
    raw["issue_d"] = row["issue_d"].strftime("%b-%Y")
    # dia 1 do mês, como nos dados reais (o ficheiro só tem mês e ano)
    raw["earliest_cr_line"] = row["earliest_cr_line"].strftime("%b-%Y")
    if pd.notna(row["emp_length"]):
        raw["emp_length"] = row["emp_length"]
    out = s.predict(raw)
    proc_month = row.copy()
    proc_month["earliest_cr_line"] = row["earliest_cr_line"].to_period(
        "M").to_timestamp()
    ref = s.predict(proc_month.to_frame().T.infer_objects(), strict=False)
    assert np.allclose(out[["p_0", "p_1", "p_2"]],
                       ref[["p_0", "p_1", "p_2"]], atol=1e-6)
    assert np.isclose(out["p_mau"].iloc[0],
                      out["p_1"].iloc[0] + out["p_2"].iloc[0])
    assert proc.shape[0] == 1


def test_sentinelas_sao_tratadas_como_no_treino():
    s, df = _scorer("regressao")
    row = df.iloc[[0]].drop(columns=s.schema.forbidden, errors="ignore")
    a = row.copy()
    a["dti"], a["mo_sin_old_rev_tl_op"] = 999, 999       # sentinelas
    b = row.copy()
    b["dti"], b["mo_sin_old_rev_tl_op"] = np.nan, np.nan
    # dti em falta é recusado no modo estrito; aqui compara-se o resultado
    assert np.isclose(s.predict(a, strict=False)["taxa_prevista"].iloc[0],
                      s.predict(b, strict=False)["taxa_prevista"].iloc[0])


def test_validacao_aponta_o_que_falta_e_o_que_e_invalido():
    s, _ = _scorer("classificacao")
    chk = s.check({"loan_amnt": -5, "grade": "Z", "term": " 36 months"})
    assert not chk.ok
    assert "annual_inc" in chk.em_falta_obrigatorias
    assert any("grade" in x for x in chk.invalidas)
    assert any("loan_amnt" in x for x in chk.invalidas)


def test_explicacao_da_logistica():
    s, df = _scorer("classificacao")
    col = s.explain(df.iloc[[3]], by="coluna", top=500)
    tema = s.explain(df.iloc[[3]])                  # por tema (omissão)
    assert set(tema["classe"]) == {"At risk", "Default"}
    # os temas são somas das colunas: o total por classe é o mesmo
    assert np.allclose(col.groupby("classe")["contribuicao"].sum(),
                       tema.groupby("classe")["contribuicao"].sum())
    assert "preço (grau e taxa)" in set(tema["tema"])
    assert (s.explain(df.iloc[[3]], by="coluna", top=5)
            .groupby("classe").size() <= 5).all()


def test_omissos_de_nunca_ocorreu_nao_sao_avisos():
    s, df = _scorer("regressao")
    row = df.iloc[[0]].drop(columns=s.schema.forbidden + [
        "mths_since_last_delinq"], errors="ignore")
    assert "mths_since_last_delinq" not in s.check(row).em_falta_opcionais


def test_psi_zero_para_a_mesma_distribuicao_e_alto_para_outra():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 20000),
                        "c": rng.choice(["a", "b"], 20000)})
    mon = M.PSIMonitor().fit(ref, ["x"], ["c"])
    same = mon.psi(ref.sample(5000, random_state=1)).set_index("variavel")
    assert (same["psi"] < 0.01).all()
    moved = pd.DataFrame({"x": rng.normal(1, 1, 5000),
                          "c": rng.choice(["a", "b"], 5000, p=[.9, .1])})
    t = mon.psi(moved).set_index("variavel")
    assert (t["estado"] == "alerta").all()


def test_psi_conta_a_subida_dos_omissos():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 10000)})
    cur = ref.sample(5000, random_state=0).copy()
    cur.loc[cur.index[:1500], "x"] = np.nan              # 30% omissos
    assert M.PSIMonitor().fit(ref, ["x"]).psi(cur)["psi"].iloc[0] > 0.25


def test_indicadores_de_desempenho():
    per = pd.DataFrame({"periodo": ["Q1"] * 4 + ["Q2"] * 4,
                        "real": [10, 12, 14, 16, 11, 13, 15, 17],
                        "previsto": [10, 12, 14, 16, 10, 12, 14, 16]})
    t = M.regression_indicators(per, base_rmse=1.0).set_index("periodo")
    assert t.loc["Q2", "vies"] == -1.0          # prevista − real: subestima
    assert t.loc["Q2", "estado_vies"] == "alerta"
    c = pd.DataFrame({"periodo": ["Q1"] * 4 + ["Q2"] * 4,
                      "real": [0, 2, 0, 1, 0, 2, 0, 1],
                      "p_mau": [.2, .8, .3, .7, .2, .8, .3, .7]})
    b = M.baseline_classification(c[c["periodo"] == "Q1"])
    ci = M.classification_indicators(c, b["auc"], b["ratio"])
    assert np.allclose(ci["queda_auc"], 0) and np.allclose(
        ci["desvio_calibracao"], 0)
    assert M.worst(["estável", "alerta", "atenção"]) == "alerta"


def test_psi_de_uma_grelha_de_precos_e_instavel_dentro_do_treino():
    # Taxa fixada por grelha (um valor por sub-grau). O treino tem dois
    # trimestres com grelhas que diferem só 0,05 p.p. num sub-grau. Um
    # limite dos decis cai entre 10,00 e 10,05, por isso esse sub-grau
    # muda inteiro de classe de um trimestre para o outro e o PSI dispara,
    # embora o preço quase não mude. A verificação no treino apanha-o.
    rng = np.random.default_rng(0)
    n = 10_000
    train = pd.DataFrame({
        "int_rate": np.r_[np.where(rng.random(n) < 0.5, 10.00, 12.0),
                          np.where(rng.random(n) < 0.5, 10.05, 12.0)],
        "fico": rng.normal(700, 30, 2 * n),
        "periodo": ["T1"] * n + ["T2"] * n})
    mon = M.PSIMonitor().fit(train, ["int_rate", "fico"])
    by_period = mon.psi_by_period(train)
    assert (by_period.query("variavel == 'int_rate'")["psi"] > 1).all()
    rel = M.reliability(by_period).set_index("variavel")
    assert not rel.loc["int_rate", "fiavel"]
    assert rel.loc["fico", "fiavel"]


def test_deriva_de_preco_pelo_mesmo_subgrau():
    train = pd.DataFrame({
        "issue_d": pd.to_datetime(["2016-11-01", "2016-12-01",
                                   "2016-12-01", "2016-12-01"]),
        "sub_grade": ["A1", "A1", "A1", "B1"],
        "int_rate": [5.00, 5.32, 5.32, 9.44]})
    ref = M.price_reference(train)          # só o último mês conta
    assert ref["A1"] == 5.32 and ref["B1"] == 9.44
    test = pd.DataFrame({
        "periodo": ["T1", "T1", "T2", "T2", "T2"],
        "sub_grade": ["A1", "B1", "A1", "B1", "C1"],
        "int_rate": [5.32, 9.44, 5.92, 10.04, 12.0]})
    ind = M.price_drift_indicators(test, ref).set_index("periodo")
    assert ind.loc["T1", "deriva_preco_abs"] == pytest.approx(0)
    assert ind.loc["T1", "estado_preco"] == "estável"
    assert ind.loc["T2", "deriva_preco"] == pytest.approx(0.60)
    assert ind.loc["T2", "estado_preco"] == "alerta"
    assert ind.loc["T2", "cobertura"] == pytest.approx(2 / 3)


def test_dominio_de_validade_avisa_sem_recusar():
    from lendingclub.deployment import domain_flags, training_domain
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"loan_amnt": rng.uniform(1000, 40000, 5000),
                          "annual_inc": rng.uniform(2e4, 2e5, 5000),
                          "dti": rng.uniform(0, 45, 5000),
                          "fico_range_low": rng.uniform(660, 845, 5000),
                          "revol_util": rng.uniform(0, 100, 5000),
                          "term": rng.choice([36.0, 60.0], 5000),
                          "purpose": rng.choice(["car", "credit_card"], 5000),
                          "home_ownership": rng.choice(["RENT", "OWN"], 5000)})
    dom = training_domain(train, "regressao")
    assert dom["categoricas"]["term"] == ["36", "60"]
    pedidos = pd.DataFrame({"loan_amnt": [10000, 10000], "annual_inc": [5e4, 5e4],
                            "dti": [20, 80], "fico_range_low": [700, np.nan],
                            "revol_util": [50, 50], "term": [36, 48],
                            "purpose": ["car", "car"],
                            "home_ownership": ["RENT", "RENT"]})
    f = domain_flags(pedidos, dom)
    assert f.iloc[0] == ""                       # dentro do domínio
    assert "dti=80" in f.iloc[1] and "term=48" in f.iloc[1]
    assert "fico" not in f.iloc[1]               # omisso não conta
