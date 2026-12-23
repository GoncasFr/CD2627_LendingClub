"""Testes da leitura das análises de sensibilidade (sensitivity_report)."""
import json

import numpy as np
import pandas as pd

from lendingclub import sensitivity_report as S


def test_melhoria_relativa_respeita_o_sentido_da_metrica():
    assert S.rel_improvement(0.42, 0.40, True) > 0        # F1 sobe = melhor
    assert S.rel_improvement(3.8, 4.0, False) > 0         # RMSE desce = melhor
    assert S.rel_improvement(4.2, 4.0, False) < 0


def test_veredicto():
    assert S._verdict([True, True]) == "confirmada"
    assert S._verdict([False, False]) == "não confirmada"
    assert S._verdict([True, False]) == "parcial"


def test_read_ok_fica_com_o_ultimo_resultado_valido(tmp_path):
    f = tmp_path / "X.csv"
    pd.DataFrame({"key": ["a", "b", "a", "b"],
                  "rmse": [1e6, 3.9, 3.8, 9.9],
                  "status": ["suspeito", "ok", "ok", "erro"]}).to_csv(f,
                                                                      index=False)
    d = S.read_ok(f).set_index("key")
    assert d.loc["a", "rmse"] == 3.8       # o refeito substitui o suspeito
    assert d.loc["b", "rmse"] == 3.9       # o erro não conta


def _log(values, model="hgb", cw=None):
    rows = []
    for i, v in enumerate(values):
        p = {"x": i} if cw is None else {"x": i, "class_weight": cw}
        rows.append({"model": model, "params": json.dumps(p),
                     "folds": "1,2,3,4",
                     "rmse_por_fold": ",".join(f"{x:.4f}" for x in v)})
    return pd.DataFrame(rows)


def test_fold_incoerente_e_detetado_mas_uma_configuracao_pior_nao():
    base = np.array([3.1, 2.8, 3.2, 3.6])
    vals = [base * (1 + 0.01 * i) for i in range(8)]   # uniformemente piores
    vals.append(base * np.array([1, 1, 1.15, 1]))       # 1 fold corrompido
    out = S.fold_outliers(_log(vals))
    assert len(out) == 1
    assert out["fold_incoerente"].iloc[0] == "3"
    assert 13 < out["desvio_pct"].iloc[0] < 16


def test_fold_incoerente_separa_class_weight():
    # dois grupos com perfis por fold muito diferentes não são "anomalias"
    a = [np.array([0.36, 0.37, 0.41, 0.41]) + 0.001 * i for i in range(6)]
    b = [np.array([0.34, 0.35, 0.33, 0.31]) + 0.001 * i for i in range(6)]
    log = pd.concat([_log(a, "logistica", "balanced"),
                     _log(b, "logistica", None)]).rename(
        columns={"rmse_por_fold": "f1_macro_por_fold"})
    assert S.fold_outliers(log).empty


def test_d_mede_a_perda_da_configuracao_escolhida():
    d = pd.DataFrame({"tarefa": "regressao", "modelo": "hgb",
                      "posicao_na_amostra": [1, 2, 3],
                      "rmse_vc_amostra": [3.34, 3.35, 3.36],
                      "rmse_vc_completa": [3.33, 3.30, 3.40]})
    t, v = S.analyse_d(d)
    loss = t.loc[t["posicao_na_amostra"] == 1, "perda_da_escolhida_pct"]
    assert np.isclose(loss.iloc[0], 100 * 0.03 / 3.33)
    assert v["veredicto"] == "confirmada"            # 0,9% < 1%


def test_c_curva_plana_e_knn():
    rows = []
    for frac, val in ((0.5, 3.90), (1.0, 3.89)):
        for s in (1, 2, 3):
            rows.append({"tarefa": "regressao", "modelo": "hgb",
                         "fracao": frac, "semente": s, "rmse": val,
                         "n_treino": int(1000 * frac), "referencia": np.nan})
    for ref, val in ((200_000, 4.41), (1_000_000, 4.36)):
        rows.append({"tarefa": "regressao", "modelo": "knn", "fracao": np.nan,
                     "rmse": val, "n_treino": 1000, "referencia": ref})
    curves, plano, knn, v = S.analyse_c(pd.DataFrame(rows))
    assert bool(plano["plana"].iloc[0])
    assert len(knn) == 2
    assert v["veredicto"] == "parcial"               # o kNN melhora > 1%


def test_emparelha_grupos_com_numeros_trocados():
    a = pd.DataFrame({"grupo": [1, 2], "pct": [52, 48],
                      "mediana_annual_inc": [84e3, 50e3],
                      "mediana_revol_util": [52, 52],
                      "mediana_fico_range_low": [695, 680],
                      "taxa_juro_media": [12.7, 13.7]})
    b = a.iloc[::-1].assign(grupo=[1, 2])            # mesmos grupos, trocados
    assert S.match_groups(a, b) == {1: 2, 2: 1}


def test_sequencia_da_pesquisa_e_reprodutivel_e_prolonga_a_original():
    s20 = S.search_sequence("regressao", "hgb", 20)
    s60 = S.search_sequence("regressao", "hgb", 60)
    assert s60[:20] == s20 and len(set(s60)) == 60
