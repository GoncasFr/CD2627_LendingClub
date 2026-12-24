"""Leitura dos resultados das análises de sensibilidade (D17).

Não treina nenhum modelo: lê o que o run_sensitivity.py gravou em
outputs/tables/sensibilidade/ e compara com a corrida principal (Fase 4,
clustering e análises complementares). Cada função `analyse_<letra>`
devolve (tabela, veredicto), em que o veredicto aplica a regra de
interpretação registada no decisoes.md ANTES de correr (D17):

  A  a aleatória dá métricas melhores do que a temporal, em todos os modelos
  B  a sensibilidade de At risk e de Default desce com os Current
  F  desvio-padrão entre sementes < menor diferença relevante entre modelos
  G  a AUC no teste maduro muda menos de 0,005 com afinação própria
  C  com 50% do treino a métrica fica a menos de 1% da de 100%;
     kNN: mais referências melhoram menos de 1%
  D  a configuração escolhida na amostra fica a menos de 1% da melhor das 5
     na validação cruzada com o treino completo
  E  3× mais configurações melhoram o melhor valor menos de 1%
  H  k=2 estável (ARI ≥ 0,9), silhueta ≤ 0,2 e taxas de default dos
     segmentos a menos de 1 p.p. das da amostra

Os veredictos são "confirmada", "não confirmada" ou "parcial" (confirmada
nuns modelos e não noutros). Uma hipótese que falha NÃO muda os modelos
finais: entra no relatório como limitação (regra da D17).

Além disso, `fold_outliers` procura resultados corrompidos que a regra de
plausibilidade da D18 não apanha: um fold muito pior do que o padrão dos
outros folds do mesmo modelo. É um diagnóstico definido DEPOIS de ver os
dados, por isso só se reporta; não se usa para excluir resultados.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import RANDOM_STATE
from .eda import SERIES, TEXT_2, apply_style
from .evaluation import ParamSampler, config_key
from .models.registry import models_for
from .results import MODEL_COLOR, MODEL_LABEL, TASK_TITLE

TASK_EN = {"regressao": "regression", "classificacao": "classification"}
METRIC = {"regressao": "rmse", "classificacao": "f1_macro"}
HIGHER_BETTER = {"rmse": False, "mae": False, "f1_macro": True,
                 "auc_macro": True, "auc_mau": True, "auc": True,
                 "accuracy": True, "recall_c1": True, "recall_c2": True}
METRIC_LABEL = {"rmse": "RMSE (p.p.)", "f1_macro": "F1 macro",
                "auc_macro": "AUC macro", "auc_mau": "AUC bom vs. mau",
                "auc": "AUC", "accuracy": "exatidão",
                "recall_c1": "sensibilidade At risk",
                "recall_c2": "sensibilidade Default"}
REL_TOL = 0.01            # "a menos de 1% (relativo)", D17 (C, D, E)
AUC_TOL = 0.005           # G
ARI_MIN, SIL_MAX, PP_TOL = 0.9, 0.2, 1.0   # H

# Modelos e nº de configurações da pesquisa original (o E continua-a até 3×)
E_MODELS = {"regressao": ["hgb", "mlp", "floresta"],
            "classificacao": ["hgb", "logistica", "mlp", "floresta"]}
E_FACTOR = 3


def _verdict(flags: List[bool]) -> str:
    if all(flags):
        return "confirmada"
    return "não confirmada" if not any(flags) else "parcial"


def _num(x: float, d: int = 4) -> str:
    """Número em formato português (vírgula decimal)."""
    return f"{x:.{d}f}".replace(".", ",")


def _int(x: float) -> str:
    """Inteiro com espaço a separar os milhares (ex.: 1 036 660)."""
    return f"{int(x):,}".replace(",", " ")


def rel_improvement(new: float, old: float, higher_better: bool) -> float:
    """Melhoria relativa de `new` face a `old` (positiva = melhor)."""
    return (new - old) / abs(old) if higher_better else (old - new) / abs(old)


# ---------------------------------------------------------------------------
# Leitura
# ---------------------------------------------------------------------------

def read_ok(path: Path) -> pd.DataFrame:
    """Lê um registo e fica só com o último resultado válido de cada chave.

    As linhas "suspeito" ou "erro" foram refeitas (--refazer-suspeitos) e o
    resultado novo foi acrescentado no fim do ficheiro.
    """
    df = pd.read_csv(path)
    if "status" in df:
        df = df[df["status"] == "ok"]
    if "key" in df:
        df = df.drop_duplicates("key", keep="last")
    return df.reset_index(drop=True)


def load_all(sens_dir: Path) -> Dict[str, pd.DataFrame]:
    names = {"A": "A_divisao_aleatoria", "B": "B_current_como_bons",
             "C": "C_curvas", "D": "D_vc_completa", "F": "F_sementes",
             "G": "G_madura_afinada",
             "E_regressao": "E_pesquisa_regressao",
             "E_classificacao": "E_pesquisa_classificacao",
             "H_selecao": "H_selecao_k",
             "H_estabilidade_k2": "H_estabilidade_k2",
             "H_estabilidade_k3": "H_estabilidade_k3",
             "H_perfil_k2": "H_perfil_k2", "H_perfil_k3": "H_perfil_k3"}
    out = {}
    for k, n in names.items():
        f = Path(sens_dir) / f"{n}.csv"
        if not f.exists():
            raise FileNotFoundError(f"Falta {f} (correu o run_sensitivity?)")
        out[k] = read_ok(f)
    return out


def load_reference(tables_dir: Path) -> Dict[str, pd.DataFrame]:
    """Resultados da corrida principal com que cada experiência se compara."""
    t = Path(tables_dir)
    return {
        "regressao": pd.read_csv(t / "resultados" / "regressao_teste.csv"
                                 ).set_index("modelo"),
        "classificacao": pd.read_csv(
            t / "resultados" / "classificacao_teste.csv").set_index("modelo"),
        "bom_vs_mau": pd.read_csv(
            t / "resultados" / "classificacao_bom_vs_mau.csv"
        ).set_index("modelo"),
        "madura": pd.read_csv(t / "complementares" / "madura_resultados.csv"
                              ).set_index("modelo"),
        "selecao_k": pd.read_csv(t / "clustering" / "mutuarios_selecao_k.csv"),
        "estabilidade_k2": pd.read_csv(
            t / "clustering" / "mutuarios_estabilidade_k2.csv"),
        "estabilidade_k3": pd.read_csv(
            t / "clustering" / "mutuarios_estabilidade_k3.csv"),
        "perfil_k2": pd.read_csv(t / "clustering" / "mutuarios_perfil_k2.csv"),
        "perfil_k3": pd.read_csv(t / "clustering" / "mutuarios_perfil_k3.csv"),
    }


# ---------------------------------------------------------------------------
# A. Divisão aleatória vs. temporal
# ---------------------------------------------------------------------------

def analyse_a(a: pd.DataFrame, ref: Dict[str, pd.DataFrame]):
    rows = []
    for _, r in a.iterrows():
        tarefa, m = r["tarefa"], r["modelo"]
        metrics = (["rmse"] if tarefa == "regressao"
                   else ["f1_macro", "auc_macro", "auc_mau"])
        for met in metrics:
            temporal = (ref["bom_vs_mau"].loc[m, "auc_mau"] if met == "auc_mau"
                        else ref[tarefa].loc[m, met])
            aleat = float(r[met])
            hb = HIGHER_BETTER[met]
            rows.append({"tarefa": tarefa, "modelo": m, "metrica": met,
                         "temporal": temporal, "aleatoria": aleat,
                         "otimismo": (aleat - temporal) if hb
                         else (temporal - aleat),
                         "otimismo_pct": 100 * rel_improvement(
                             aleat, temporal, hb)})
    t = pd.DataFrame(rows)
    flags = list(t["otimismo"] > 0)
    # A divisão aleatória escolheria o mesmo modelo da classificação?
    clf = t[(t["tarefa"] == "classificacao") & (t["metrica"] == "f1_macro")]
    best_t = clf.loc[clf["temporal"].idxmax(), "modelo"]
    best_a = clf.loc[clf["aleatoria"].idxmax(), "modelo"]
    reg = t[t["tarefa"] == "regressao"]
    res = (f"aleatória melhor em {sum(flags)}/{len(flags)} comparações; "
           f"RMSE {_num(reg['aleatoria'].min(), 3)}–"
           f"{_num(reg['aleatoria'].max(), 3)} vs. "
           f"{_num(reg['temporal'].min(), 3)}–{_num(reg['temporal'].max(), 3)}"
           f"; melhor F1 macro: {MODEL_LABEL[best_a]} (aleatória) vs. "
           f"{MODEL_LABEL[best_t]} (temporal)")
    return t, {"exp": "A", "suposicao": "a divisão temporal é necessária",
               "resultado": res, "veredicto": _verdict(flags)}


# ---------------------------------------------------------------------------
# B. Current como Good standing
# ---------------------------------------------------------------------------

B_METRICS = ["recall_c1", "recall_c2", "accuracy", "f1_macro", "auc_macro",
             "auc_mau"]


def analyse_b(b: pd.DataFrame, ref: Dict[str, pd.DataFrame]):
    rows = []
    for _, r in b.iterrows():
        m = r["modelo"]
        for met in B_METRICS:
            sem = (ref["bom_vs_mau"].loc[m, "auc_mau"] if met == "auc_mau"
                   else ref["classificacao"].loc[m, met])
            rows.append({"modelo": m, "metrica": met, "sem_current": sem,
                         "com_current": float(r[met]),
                         "diferenca": float(r[met]) - sem})
    t = pd.DataFrame(rows)
    rec = t[t["metrica"].isin(["recall_c1", "recall_c2"])]
    flags = list(rec["diferenca"] < 0)        # hipótese: as duas descem
    def span(d: pd.Series, scale: float, digits: int) -> str:
        lo, hi = scale * d.min(), scale * d.max()
        sign = lambda x: ("+" if x > 0 else "") + _num(x, digits)  # noqa
        return (sign(lo) if sign(lo) == sign(hi)
                else f"{sign(lo)} a {sign(hi)}")

    parts = []
    for met, lab in (("recall_c1", "At risk"), ("recall_c2", "Default")):
        d = rec[rec["metrica"] == met]["diferenca"]
        parts.append(f"sensibilidade {lab} {span(d, 100, 1)} p.p.")
    f1 = t[t["metrica"] == "f1_macro"]["diferenca"]
    au = t[t["metrica"] == "auc_mau"]["diferenca"]
    res = (f"{'; '.join(parts)}; F1 macro {span(f1, 1, 3)}; "
           f"AUC bom vs. mau {span(au, 1, 3)}")
    return t, {"exp": "B", "suposicao": "excluir os Current era correto",
               "resultado": res, "veredicto": _verdict(flags)}


# ---------------------------------------------------------------------------
# F. Sementes
# ---------------------------------------------------------------------------

def relevant_gaps(ref: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Diferenças no teste com que o ruído das sementes se compara (D17).

    Regressão: HGB vs. floresta. Classificação: modelos consecutivos entre
    os 4 melhores no F1 macro. A D17 indicou "≥ 0,019" para esta última,
    mas o valor correto calcula-se aqui (a menor diferença é bem menor).
    """
    reg = ref["regressao"]["rmse"]
    out = {"regressao": pd.DataFrame([{
        "par": "HGB vs. Floresta",
        "diferenca": abs(reg["floresta"] - reg["hgb"])}])}
    f1 = ref["classificacao"]["f1_macro"].drop("dummy", errors="ignore")
    top = f1.sort_values(ascending=False).head(4)
    out["classificacao"] = pd.DataFrame([
        {"par": f"{MODEL_LABEL[a]} vs. {MODEL_LABEL[b]}",
         "diferenca": top[a] - top[b]}
        for a, b in zip(top.index[:-1], top.index[1:])])
    return out


def analyse_f(f: pd.DataFrame, ref: Dict[str, pd.DataFrame]):
    rows = []
    for (tarefa, m), g in f.groupby(["tarefa", "modelo"], sort=False):
        met = METRIC[tarefa]
        v = g[met].astype(float)
        rows.append({"tarefa": tarefa, "modelo": m, "metrica": met,
                     "n_sementes": len(v), "media": v.mean(),
                     "dp": v.std(ddof=1), "minimo": v.min(),
                     "maximo": v.max(),
                     "corrida_principal": ref[tarefa].loc[m, met]})
    order = {m: i for i, m in enumerate(MODEL_LABEL)}
    t = pd.DataFrame(rows)
    t = t.sort_values(["tarefa", "modelo"], ascending=[False, True],
                      key=lambda s: s.map(order) if s.name == "modelo"
                      else s).reset_index(drop=True)
    gaps = relevant_gaps(ref)
    flags, parts = [], []
    for tarefa, gp in gaps.items():
        sd = t[t["tarefa"] == tarefa]["dp"].max()
        for _, g in gp.iterrows():
            ok = bool(sd < g["diferenca"])
            flags.append(ok)
            parts.append(f"{g['par']} {_num(g['diferenca'], 4)} "
                         f"{'>' if ok else '≤'} dp {_num(sd, 4)}")
    return t, {"exp": "F", "suposicao": "os resultados não dependem do acaso",
               "resultado": "; ".join(parts), "veredicto": _verdict(flags)}


# ---------------------------------------------------------------------------
# G. Afinação própria na coorte madura
# ---------------------------------------------------------------------------

def analyse_g(g: pd.DataFrame, ref: Dict[str, pd.DataFrame]):
    rows = []
    for _, r in g.iterrows():
        m = r["modelo"]
        old = ref["madura"].loc[m, "auc"]
        rows.append({"modelo": m, "auc_reaproveitada": old,
                     "auc_afinada": float(r["auc"]),
                     "auc_ic_inf": float(r["auc_ic_inf"]),
                     "auc_ic_sup": float(r["auc_ic_sup"]),
                     "diferenca": float(r["auc"]) - old,
                     "params": r["params"]})
    t = pd.DataFrame(rows)
    flags = list(t["diferenca"].abs() < AUC_TOL)
    res = "; ".join(f"{MODEL_LABEL[r.modelo]} {_num(r.auc_reaproveitada, 3)} "
                    f"→ {_num(r.auc_afinada, 3)}"
                    for r in t.itertuples())
    return t, {"exp": "G", "suposicao": "não era preciso afinar na coorte "
               "madura", "resultado": res, "veredicto": _verdict(flags)}


# ---------------------------------------------------------------------------
# C. Curvas de aprendizagem
# ---------------------------------------------------------------------------

def analyse_c(c: pd.DataFrame):
    curves = c[c["fracao"].notna()].copy()
    rows = []
    for (tarefa, m, frac), g in curves.groupby(["tarefa", "modelo", "fracao"],
                                               sort=False):
        met = METRIC[tarefa]
        v = g[met].astype(float)
        rows.append({"tarefa": tarefa, "modelo": m, "fracao": frac,
                     "n_treino": int(g["n_treino"].iloc[0]),
                     "metrica": met, "media": v.mean(), "minimo": v.min(),
                     "maximo": v.max(), "n_sementes": len(v)})
    t = pd.DataFrame(rows).sort_values(["tarefa", "modelo", "fracao"])
    plateau, flags, parts = [], [], []
    for (tarefa, m), g in t.groupby(["tarefa", "modelo"], sort=False):
        g = g.set_index("fracao")
        met = METRIC[tarefa]
        if 0.5 not in g.index or 1.0 not in g.index:
            continue
        d = rel_improvement(g.loc[1.0, "media"], g.loc[0.5, "media"],
                            HIGHER_BETTER[met])
        ok = abs(d) < REL_TOL
        flags.append(ok)
        plateau.append({"tarefa": tarefa, "modelo": m, "metrica": met,
                        "media_50pct": g.loc[0.5, "media"],
                        "media_100pct": g.loc[1.0, "media"],
                        "melhoria_pct": 100 * d, "plana": ok})
        if not ok:
            parts.append(f"{MODEL_LABEL[m]} ({tarefa[:3]}.) "
                         f"{'+' if d > 0 else ''}{_num(100 * d, 1)}%")
    p = pd.DataFrame(plateau)
    # kNN: nº de pontos de referência
    knn = c[c["referencia"].notna()].copy()
    krows = []
    for tarefa, g in knn.groupby("tarefa", sort=False):
        met = METRIC[tarefa]
        g = g.sort_values("referencia").set_index("referencia")
        base = g.loc[200_000, met] if 200_000 in g.index else np.nan
        top = g.index.max()
        d = rel_improvement(g.loc[top, met], base, HIGHER_BETTER[met])
        ok = abs(d) < REL_TOL
        flags.append(ok)
        for ref_n, r in g.iterrows():
            krows.append({"tarefa": tarefa, "referencia": int(ref_n),
                          "metrica": met, "valor": float(r[met])})
        if not ok:
            parts.append(f"kNN ({tarefa[:3]}.) 200 mil → "
                         f"{int(top / 1000)} mil: "
                         f"+{_num(100 * d, 2)}%")
    k = pd.DataFrame(krows)
    n_ok = sum(flags)
    res = (f"{n_ok}/{len(flags)} curvas planas"
           + (f"; fora da regra: {', '.join(parts)}" if parts else ""))
    return t, p, k, {"exp": "C", "suposicao": "os dados chegam",
                     "resultado": res, "veredicto": _verdict(flags)}


# ---------------------------------------------------------------------------
# D. Amostra de 300 mil vs. treino completo
# ---------------------------------------------------------------------------

def analyse_d(d: pd.DataFrame):
    rows, flags = [], []
    for (tarefa, m), g in d.groupby(["tarefa", "modelo"], sort=False):
        met = METRIC[tarefa]
        hb = HIGHER_BETTER[met]
        full = g.set_index("posicao_na_amostra")[f"{met}_vc_completa"]
        samp = g.set_index("posicao_na_amostra")[f"{met}_vc_amostra"]
        best_pos = full.idxmax() if hb else full.idxmin()
        gap = rel_improvement(full[best_pos], full[1], hb)   # ≥ 0
        ok = gap < REL_TOL
        flags.append(ok)
        rank_full = full.rank(ascending=not hb).astype(int)
        for pos in sorted(full.index):
            rows.append({"tarefa": tarefa, "modelo": m, "metrica": met,
                         "posicao_na_amostra": int(pos),
                         "vc_amostra": samp[pos], "vc_completa": full[pos],
                         "posicao_na_completa": int(rank_full[pos]),
                         "perda_da_escolhida_pct": 100 * gap if pos == 1
                         else np.nan})
    t = pd.DataFrame(rows)
    ch = t[t["posicao_na_amostra"] == 1]
    res = "; ".join(f"{MODEL_LABEL[r.modelo]} ({r.tarefa[:3]}.) "
                    f"{_num(r.perda_da_escolhida_pct, 2)}%"
                    for r in ch.itertuples())
    return t, {"exp": "D", "suposicao": "a amostra de 300 mil chega para "
               "afinar", "resultado": "perda da configuração escolhida: "
               + res, "veredicto": _verdict(flags)}


# ---------------------------------------------------------------------------
# E. Pesquisa 3× maior
# ---------------------------------------------------------------------------

def _folds(row) -> Tuple[List[int], np.ndarray]:
    met = [c for c in row.index if c.endswith("_por_fold")][0]
    return ([int(x) for x in str(row["folds"]).split(",")],
            np.array([float(x) for x in str(row[met]).split(",")]))


def search_sequence(tarefa: str, model: str, n: int) -> List[str]:
    """As n primeiras configurações do gerador (determinístico) da pesquisa."""
    spec = {s.name: s for s in models_for(TASK_EN[tarefa])}[model]
    return [config_key(model, p)
            for p in ParamSampler(spec.space, n, RANDOM_STATE)]


def analyse_e(logs: Dict[str, pd.DataFrame]):
    """Melhor valor com as configurações originais vs. com 3× mais.

    A ordem das configurações é a do gerador (e não a das linhas do
    ficheiro: as refeitas ficaram no fim), por isso a curva "melhor até
    agora" é a que se teria obtido a correr a pesquisa de uma vez.
    """
    rows, curves, flags = [], [], []
    choice = []
    for tarefa, models in E_MODELS.items():
        log = logs[tarefa]
        met = METRIC[tarefa]
        hb = HIGHER_BETTER[met]
        by_key = log.set_index("key")
        for m in models:
            n0 = {s.name: s for s in models_for(TASK_EN[tarefa])}[m].n_iter
            seq = search_sequence(tarefa, m, n0 * E_FACTOR)
            vals = np.array([by_key.loc[k, met] if k in by_key.index
                             else np.nan for k in seq], float)
            best_so_far = (np.fmax.accumulate(vals) if hb
                           else np.fmin.accumulate(vals))
            b0, b1 = best_so_far[n0 - 1], best_so_far[-1]
            gain = rel_improvement(b1, b0, hb)
            flags.append(gain < REL_TOL)
            rows.append({"tarefa": tarefa, "modelo": m, "metrica": met,
                         "n_original": n0, "n_total": len(seq),
                         "n_validas": int(np.isfinite(vals).sum()),
                         "melhor_original": b0, "melhor_3x": b1,
                         "melhoria_pct": 100 * gain})
            for i, v in enumerate(best_so_far, 1):
                curves.append({"tarefa": tarefa, "modelo": m, "n": i,
                               "n_relativo": i / n0, "melhor": v,
                               "melhoria_pct": 100 * rel_improvement(
                                   v, b0, hb)})
            # valor nos folds comuns da configuração que o modelo escolheria
            for fase, n in (("original", n0), ("3x", len(seq))):
                cand = [k for k in seq[:n] if k in by_key.index]
                best = (max if hb else min)(cand,
                                            key=lambda k: by_key.loc[k, met])
                choice.append({"tarefa": tarefa, "fase": fase, "modelo": m,
                               "key": best, "vc": by_key.loc[best, met],
                               "_row": by_key.loc[best]})
    t, cv = pd.DataFrame(rows), pd.DataFrame(curves)
    # Escolha ENTRE famílias nos folds comuns (os 2 mais recentes)
    ch = pd.DataFrame(choice)
    out = []
    for (tarefa, fase), g in ch.groupby(["tarefa", "fase"], sort=False):
        common = sorted(set.intersection(*[set(_folds(r)[0])
                                           for r in g["_row"]]))
        for _, r in g.iterrows():
            ids, v = _folds(r["_row"])
            out.append({"tarefa": tarefa, "fase": fase, "modelo": r["modelo"],
                        "vc_propria": r["vc"],
                        "vc_folds_comuns": float(np.mean(
                            [v[ids.index(i)] for i in common])),
                        "folds_comuns": ",".join(map(str, common))})
    fam = pd.DataFrame(out)
    winners = {}
    for (tarefa, fase), g in fam.groupby(["tarefa", "fase"], sort=False):
        hb = HIGHER_BETTER[METRIC[tarefa]]
        w = g.loc[g["vc_folds_comuns"].idxmax() if hb
                  else g["vc_folds_comuns"].idxmin(), "modelo"]
        winners[(tarefa, fase)] = w
    fam["vencedor"] = [winners[(r.tarefa, r.fase)] == r.modelo
                       for r in fam.itertuples()]
    same = all(winners[(tf, "original")] == winners[(tf, "3x")]
               for tf in E_MODELS)
    res = (f"melhoria máxima {_num(t['melhoria_pct'].max(), 2)}% "
           f"({MODEL_LABEL[t.loc[t['melhoria_pct'].idxmax(), 'modelo']]}); "
           f"escolha entre famílias {'igual' if same else 'MUDA'}")
    return t, cv, fam, {"exp": "E", "suposicao": "20 configurações chegam",
                        "resultado": res, "veredicto": _verdict(flags)}


# ---------------------------------------------------------------------------
# H. Clustering com todos os mutuários
# ---------------------------------------------------------------------------

MATCH_COLS = ["pct", "mediana_annual_inc", "mediana_revol_util",
              "mediana_fico_range_low", "taxa_juro_media"]


def match_groups(a: pd.DataFrame, b: pd.DataFrame) -> Dict[int, int]:
    """Emparelha os grupos de dois perfis (os números dos grupos são
    arbitrários): a permutação com o perfil mais parecido."""
    za, zb = a[MATCH_COLS].to_numpy(float), b[MATCH_COLS].to_numpy(float)
    scale = np.vstack([za, zb]).std(0) + 1e-9
    best, best_cost = None, np.inf
    for perm in itertools.permutations(range(len(b))):
        cost = np.abs((za - zb[list(perm)]) / scale).sum()
        if cost < best_cost:
            best, best_cost = perm, cost
    return {int(a["grupo"].iloc[i]): int(b["grupo"].iloc[j])
            for i, j in enumerate(best)}


def analyse_h(h: Dict[str, pd.DataFrame], ref: Dict[str, pd.DataFrame]):
    rows = []
    sil_full = h["H_selecao"].set_index("k")["silhueta"]
    sil_samp = ref["selecao_k"][ref["selecao_k"]["algoritmo"] == "kmeans"
                                ].set_index("k")["silhueta"]
    for k in (2, 3):
        prof_f, prof_s = h[f"H_perfil_k{k}"], ref[f"perfil_k{k}"]
        pairs = match_groups(prof_s, prof_f)
        stab_f = h[f"H_estabilidade_k{k}"]["ari"]
        stab_s = ref[f"estabilidade_k{k}"]["ari"]
        for gs, gf in pairs.items():
            s = prof_s.set_index("grupo").loc[gs]
            f = prof_f.set_index("grupo").loc[gf]
            rows.append({"k": k, "grupo_amostra": gs, "grupo_completo": gf,
                         "pct_amostra": s["pct"], "pct_completo": f["pct"],
                         "default_amostra": s["taxa_default_pct"],
                         "default_completo": f["taxa_default_pct"],
                         "diferenca_pp": f["taxa_default_pct"]
                         - s["taxa_default_pct"],
                         "silhueta_amostra": sil_samp.get(k, np.nan),
                         "silhueta_completo": sil_full.get(k, np.nan),
                         "ari_medio_amostra": stab_s.mean(),
                         "ari_medio_completo": stab_f.mean(),
                         "ari_min_completo": stab_f.min()})
    t = pd.DataFrame(rows)
    k2 = t[t["k"] == 2]
    flags = [bool(k2["ari_medio_completo"].iloc[0] >= ARI_MIN),
             bool(k2["silhueta_completo"].iloc[0] <= SIL_MAX),
             bool((k2["diferenca_pp"].abs() < PP_TOL).all())]
    res = (f"k=2: ARI médio {_num(k2['ari_medio_completo'].iloc[0], 3)}, "
           f"silhueta {_num(k2['silhueta_completo'].iloc[0], 3)}, default "
           f"dos segmentos a {_num(k2['diferenca_pp'].abs().max(), 2)} p.p."
           f" da amostra")
    return t, {"exp": "H", "suposicao": "a amostra de 100 mil chega para o "
               "clustering", "resultado": res, "veredicto": _verdict(flags)}


# ---------------------------------------------------------------------------
# Diagnóstico: folds incoerentes (corrupção silenciosa)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# I. Rótulos observáveis na data do treino (D21)
# ---------------------------------------------------------------------------

I_AUC_TOL = 0.01          # I2: a AUC bom vs. mau muda menos de 0,01
I_METRICS = ["f1_macro", "auc_mau", "auc_macro", "accuracy", "recall_c0",
             "recall_c1", "recall_c2"]


def load_i(sens_dir: Path) -> Optional[Dict[str, pd.DataFrame]]:
    """Resultados da análise I, se já correu (é opcional)."""
    d = Path(sens_dir)
    files = {"validacao": "I_validacao_regra", "rotulos": "I_rotulos_treino",
             "modelos": "I_rotulos_a_data"}
    if not (d / f"{files['validacao']}.csv").exists():
        return None
    out = {}
    for k, n in files.items():
        f = d / f"{n}.csv"
        out[k] = (read_ok(f) if k == "modelos" else pd.read_csv(f)) \
            if f.exists() else None
    return out


def analyse_i(i: Dict[str, pd.DataFrame], ref: Dict[str, pd.DataFrame]):
    """Veredictos I1-I3 (D21). Se a regra foi rejeitada, não há modelos."""
    if i["modelos"] is None or i["rotulos"] is None:
        res = "regra de reconstrução rejeitada na validação (ver I_validacao_regra)"
        return pd.DataFrame(), [{"exp": f"I{k}", "suposicao": s,
                                 "resultado": res, "veredicto": "não testada"}
                                for k, s in I_HYPOTHESES.items()]
    rows = []
    for _, r in i["modelos"].iterrows():
        m = r["modelo"]
        for met in I_METRICS:
            main = (ref["bom_vs_mau"].loc[m, "auc_mau"] if met == "auc_mau"
                    else ref["classificacao"].loc[m, met])
            rows.append({"modelo": m, "metrica": met, "estado_2019": main,
                         "estado_fim_2016": float(r[met]),
                         "diferenca": float(r[met]) - main})
    t = pd.DataFrame(rows)
    rot = i["rotulos"].set_index("desenho")
    ar_main, ar_i = rot["pct_at_risk"].iloc[0], rot["pct_at_risk"].iloc[1]
    au = t[t["metrica"] == "auc_mau"].set_index("modelo")["diferenca"]
    f1 = t[t["metrica"] == "f1_macro"].set_index("modelo")["diferenca"]

    def fmt(d: pd.Series, digits: int = 3) -> str:
        return "; ".join(f"{MODEL_NAME.get(m, m)} {'+' if v > 0 else ''}"
                         f"{_num(v, digits)}" for m, v in d.items())

    n_main, n_i = rot["n"].iloc[0], rot["n"].iloc[1]
    out = [
        {"exp": "I1", "suposicao": I_HYPOTHESES[1],
         "resultado": (f"At risk no treino {_num(ar_main, 2)}% -> "
                       f"{_num(ar_i, 2)}% (n {_int(n_main)} -> "
                       f"{_int(n_i)})"),
         "veredicto": _verdict([ar_i > ar_main])},
        {"exp": "I2", "suposicao": I_HYPOTHESES[2],
         "resultado": f"AUC bom vs. mau: {fmt(au)}",
         "veredicto": _verdict(list(au.abs() < I_AUC_TOL))},
        {"exp": "I3", "suposicao": I_HYPOTHESES[3],
         "resultado": f"F1 macro: {fmt(f1)}",
         "veredicto": _verdict(list(f1 > 0))},
    ]
    return t, out


I_HYPOTHESES = {
    1: "com o estado no fim de 2016, o treino fica mais parecido com o teste",
    2: "a ordenação do risco não depende do desenho dos rótulos",
    3: "rótulos gerados como os do teste melhoram as decisões",
}
MODEL_NAME = {"logistica": "logística", "hgb": "HGB"}


def fold_outliers(log: pd.DataFrame, tol: float = 0.10) -> pd.DataFrame:
    """Linhas com um fold muito fora do padrão do próprio modelo.

    Para cada fold calcula-se o rácio valor / mediana desse fold entre as
    configurações do mesmo modelo (e do mesmo class_weight, que muda muito
    o perfil por fold). Numa linha normal os rácios dos vários folds são
    parecidos (uma configuração melhor é melhor em todos); marca-se a linha
    quando um fold se afasta mais de `tol` (10%) da mediana dos rácios da
    própria linha.
    """
    out = []
    met = [c for c in log.columns if c.endswith("_por_fold")][0]

    def group(r):
        cw = json.loads(r["params"]).get("class_weight", "-")
        return f"{r['model']}|{cw}|{r['folds']}"

    log = log.assign(_g=log.apply(group, axis=1))
    for _, g in log.groupby("_g"):
        if len(g) < 5 or len(str(g["folds"].iloc[0]).split(",")) < 3:
            continue
        F = np.array([[float(x) for x in s.split(",")] for s in g[met]])
        ratio = F / np.median(F, axis=0)
        dev = np.abs(ratio - np.median(ratio, axis=1, keepdims=True))
        for i in np.where(dev.max(axis=1) > tol)[0]:
            j = int(dev[i].argmax())
            r = g.iloc[i]
            out.append({"model": r["model"], "params": r["params"],
                        "folds": r["folds"], "valores": r[met],
                        "fold_incoerente": str(r["folds"]).split(",")[j],
                        "desvio_pct": 100 * dev[i, j]})
    return pd.DataFrame(out, columns=["model", "params", "folds", "valores",
                                      "fold_incoerente", "desvio_pct"])


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def fig_a(t: pd.DataFrame):
    apply_style()
    panels = [("regressao", "rmse"), ("classificacao", "f1_macro"),
              ("classificacao", "auc_mau")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, (tarefa, met) in zip(axes, panels):
        d = t[(t["tarefa"] == tarefa) & (t["metrica"] == met)]
        x = np.arange(len(d))
        for off, col, lab, c in ((-0.2, "temporal", "temporal (teste)",
                                  SERIES[0]),
                                 (0.2, "aleatoria", "aleatória", SERIES[1])):
            bars = ax.bar(x + off, d[col], 0.38, color=c, label=lab)
            for b, v in zip(bars, d[col]):
                ax.annotate(_num(v, 3), (b.get_x() + b.get_width() / 2, v),
                            ha="center", va="bottom", fontsize=7,
                            xytext=(0, 2), textcoords="offset points")
        lo = min(d["temporal"].min(), d["aleatoria"].min())
        hi = max(d["temporal"].max(), d["aleatoria"].max())
        ax.set_ylim(lo - 0.35 * (hi - lo), hi + 0.25 * (hi - lo))
        ax.set_xticks(x, [MODEL_LABEL[m] for m in d["modelo"]])
        ax.set_title(f"{TASK_TITLE[tarefa]}: {METRIC_LABEL[met]}")
        ax.set_ylabel(METRIC_LABEL[met] + (" (menor = melhor)"
                                           if met == "rmse" else ""))
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower right", ncol=2, fontsize=8,
               bbox_to_anchor=(1.0, -0.07))
    fig.suptitle("A. Divisão aleatória vs. temporal (mesmos modelos e "
                 "hiperparâmetros)", fontsize=10, fontweight="bold")
    fig.text(0.01, -0.03, "A aleatória mistura os anos do treino e do teste; "
             "o teste temporal é o da Fase 4. O eixo vertical não começa "
             "em zero.", fontsize=7, color=TEXT_2)
    fig.tight_layout()
    return fig


def fig_c(curves: pd.DataFrame, knn: pd.DataFrame):
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6),
                             gridspec_kw={"height_ratios": [1.4, 1]})
    for col, tarefa in enumerate(("regressao", "classificacao")):
        ax = axes[0, col]
        met = METRIC[tarefa]
        d = curves[curves["tarefa"] == tarefa]
        for m, g in d.groupby("modelo", sort=False):
            c = MODEL_COLOR.get(m, SERIES[0])
            ax.plot(g["n_treino"], g["media"], "o-", color=c, ms=4,
                    label=MODEL_LABEL[m])
            ax.fill_between(g["n_treino"], g["minimo"], g["maximo"],
                            color=c, alpha=0.18, lw=0)
        half = d[d["fracao"] == 0.5]["n_treino"].iloc[0]
        ax.axvline(half, color=TEXT_2, ls=":", lw=1)
        ax.annotate("50%", (half, ax.get_ylim()[1]), fontsize=7,
                    color=TEXT_2, ha="right", va="top",
                    xytext=(-2, -2), textcoords="offset points")
        ax.set_xscale("log")
        ax.set(title=f"{TASK_TITLE[tarefa]}: curva de aprendizagem",
               xlabel="linhas de treino (escala log)",
               ylabel=METRIC_LABEL[met])
        ax.legend(fontsize=7, ncol=2)
        ax = axes[1, col]
        k = knn[knn["tarefa"] == tarefa]
        ax.plot(k["referencia"], k["valor"], "o-", color=MODEL_COLOR["knn"],
                ms=4, label="kNN")
        ax.axvline(200_000, color=TEXT_2, ls=":", lw=1)
        ax.annotate("200 mil (usado)", (200_000, ax.get_ylim()[1]),
                    fontsize=7, color=TEXT_2, ha="left", va="top",
                    xytext=(2, -2), textcoords="offset points")
        ax.set_xscale("log")
        ax.set(title=f"{TASK_TITLE[tarefa]}: kNN vs. nº de referências",
               xlabel="pontos de referência (escala log)",
               ylabel=METRIC_LABEL[met])
    fig.text(0.01, -0.02, "Avaliação no último semestre do treino (não no "
             "teste). Banda: mínimo–máximo de 3 sementes. kNN: 50 mil "
             "pontos de avaliação.", fontsize=7, color=TEXT_2)
    fig.tight_layout()
    return fig


def fig_f(f: pd.DataFrame, stats: pd.DataFrame):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, tarefa in zip(axes, ("regressao", "classificacao")):
        met = METRIC[tarefa]
        st = stats[stats["tarefa"] == tarefa].reset_index(drop=True)
        for i, r in st.iterrows():
            v = f[(f["tarefa"] == tarefa) & (f["modelo"] == r["modelo"])][met]
            c = MODEL_COLOR.get(r["modelo"], SERIES[0])
            ax.scatter(v, np.full(len(v), i), color=c, s=28, alpha=0.8,
                       zorder=3)
            ax.scatter([r["corrida_principal"]], [i], marker="D",
                       facecolor="none", edgecolor=TEXT_2, s=55, zorder=4,
                       lw=1.2)
            ax.annotate(f"dp {_num(r['dp'], 4)}", (r["maximo"], i),
                        xytext=(6, -3), textcoords="offset points",
                        fontsize=7, color=TEXT_2)
        ax.set_yticks(range(len(st)), [MODEL_LABEL[m] for m in st["modelo"]])
        ax.set_ylim(-0.6, len(st) - 0.4)
        ax.set(title=f"{TASK_TITLE[tarefa]}: 5 sementes (teste)",
               xlabel=METRIC_LABEL[met])
    fig.text(0.01, -0.03, "Pontos: as 5 sementes. Losango: a corrida "
             "principal (Fase 4). dp: desvio-padrão entre sementes.",
             fontsize=7, color=TEXT_2)
    fig.tight_layout()
    return fig


def fig_e(curves: pd.DataFrame):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
    for ax, tarefa in zip(axes, ("regressao", "classificacao")):
        d = curves[(curves["tarefa"] == tarefa)
                   & (curves["n_relativo"] >= 1)]
        for m, g in d.groupby("modelo", sort=False):
            ax.step(g["n_relativo"], g["melhoria_pct"], where="post",
                    color=MODEL_COLOR.get(m, SERIES[0]),
                    label=MODEL_LABEL[m])
        ax.axvline(1, color=TEXT_2, ls=":", lw=1)
        ax.axhline(100 * REL_TOL, color=SERIES[7], ls="--", lw=1)
        ax.annotate("limiar de 1%", (3, 100 * REL_TOL), ha="right",
                    va="bottom", fontsize=7, color=SERIES[7],
                    xytext=(0, 2), textcoords="offset points")
        ax.set(title=f"{TASK_TITLE[tarefa]}: pesquisa continuada",
               xlabel="configurações / nº original (1 = pesquisa original)",
               xlim=(1, 3), ylim=(-0.1, 1.25))
        ax.legend(fontsize=7, loc="center left")
    axes[0].set_ylabel("melhoria do melhor valor na VC (%)")
    fig.tight_layout()
    return fig
