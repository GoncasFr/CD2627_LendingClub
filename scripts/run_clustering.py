"""Fase 4: clustering de mutuários e de estados.

Como correr (raiz do projeto, .venv ativo; ~10-20 minutos):
    python scripts/run_clustering.py
    python scripts/run_clustering.py --k-mutuarios 4 --k-estados 3

1.ª execução sem --k: calcula os critérios para todos os k e escolhe,
provisoriamente, o k com maior silhueta (K-Means). A escolha final do k
deve ser feita olhando para as figuras e tabelas de seleção (silhueta,
cotovelo, BIC, tamanho do menor grupo, interpretabilidade); depois volta-se
a correr com --k-mutuarios / --k-estados.

Saídas
------
outputs/tables/clustering/
    mutuarios_selecao_k.csv         critérios por k e algoritmo
    mutuarios_perfil_k<k>.csv       perfil dos grupos + taxa de juro e default
    mutuarios_estabilidade_k<k>.csv ARI bootstrap
    estados_selecao_k.csv, estados_grupos_k<k>.csv,
    estados_resumo_k<k>.csv, estados_excluidos.csv
    (o k entra no nome: soluções com k diferentes não se substituem)
outputs/figures/clustering/
    k1_mutuarios_selecao, k2_mutuarios_perfil_k<k>,
    k3_estados_dendrograma, k4_estados_grupos_k<k>   (PNG + PDF)
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")  # gera ficheiros sem abrir janelas

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from lendingclub.analysis import load_eda_data, states_2013_2016  # noqa: E402
from lendingclub.clustering import (BorrowerClustering,  # noqa: E402
                                    StateClustering)
from lendingclub.config import RANDOM_STATE, Paths  # noqa: E402
from lendingclub.eda import FigureSaver  # noqa: E402
from lendingclub.evaluation import tuning_sample  # noqa: E402


def best_k(table: pd.DataFrame, col: str) -> int:
    return int(table.loc[table[col].idxmax(), "k"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-mutuarios", type=int, default=None,
                    help="número de grupos de mutuários (por defeito, o "
                         "escolhido pelas medidas internas)")
    ap.add_argument("--k-estados", type=int, default=None,
                    help="número de grupos de estados (idem)")
    ap.add_argument("--amostra", type=int, default=100_000,
                    help="mutuários do treino usados no clustering")
    ap.add_argument("--min-emprestimos", type=int, default=1000,
                    help="mínimo de aceites para um estado entrar")
    ap.add_argument("--so", choices=["mutuarios", "estados"], default=None,
                    help="corre só um dos dois cenários")
    args = ap.parse_args()

    paths = Paths()
    tab = paths.tables_dir / "clustering"
    tab.mkdir(parents=True, exist_ok=True)
    saver = FigureSaver(paths.figures_dir / "clustering")

    if args.so != "estados":
        print("=== Mutuários ===", flush=True)
        train = pd.read_parquet(paths.processed_dir
                                / "regressao_treino.parquet")
        sample = tuning_sample(train, args.amostra,
                               random_state=RANDOM_STATE)
        outcome = pd.read_parquet(
            paths.processed_dir / "classificacao_treino.parquet",
            columns=["id", "target_class"]).set_index("id")["target_class"]
        del train
        bc = BorrowerClustering()
        res = bc.prepare(sample)
        print(f"Amostra {res.Z.shape[0]:,} × {res.Z.shape[1]} variáveis; "
              "a calcular critérios para k = 2..10 ...", flush=True)
        sel = bc.select_k(res)
        sel.round(4).to_csv(tab / "mutuarios_selecao_k.csv", index=False)
        km = sel[sel["algoritmo"] == "kmeans"]
        print(km[["k", "silhueta", "calinski_harabasz", "davies_bouldin",
                  "menor_grupo_pct"]].round(3).to_string(index=False))
        saver.save(bc.fig_selection(sel), "k1_mutuarios_selecao")
        k = args.k_mutuarios or best_k(km, "silhueta")
        if args.k_mutuarios is None:
            print(f"k provisório (maior silhueta K-Means): {k}")
        bc.fit(res, k)
        stab = bc.stability(res)
        stab.round(4).to_csv(tab / f"mutuarios_estabilidade_k{k}.csv",
                              index=False)
        print(f"Estabilidade (ARI bootstrap): média {stab['ari'].mean():.3f}"
              f", mínimo {stab['ari'].min():.3f}")
        prof = bc.profile(res, outcome)
        prof.to_csv(tab / f"mutuarios_perfil_k{k}.csv")
        print(prof.to_string())
        saver.save(bc.fig_profile(res), f"k2_mutuarios_perfil_k{k}")
        plt.close("all")

    if args.so != "mutuarios":
        print("\n=== Estados (2013–2016) ===", flush=True)
        states = states_2013_2016(load_eda_data(paths))
        sc = StateClustering(min_loans=args.min_emprestimos)
        res = sc.prepare(states)
        res.excluded.to_csv(tab / "estados_excluidos.csv")
        print(f"{len(res.data)} estados usados; excluídos (< "
              f"{args.min_emprestimos} aceites): "
              f"{', '.join(res.excluded.index) or 'nenhum'}")
        sel = sc.select_k(res)
        sel.round(4).to_csv(tab / "estados_selecao_k.csv", index=False)
        print(sel.round(3).to_string(index=False))
        k = args.k_estados or best_k(sel, "silhueta_kmeans")
        if args.k_estados is None:
            print(f"k provisório (maior silhueta K-Means): {k}")
        groups = sc.fit(res, k)
        groups.round(3).to_csv(tab / f"estados_grupos_k{k}.csv")
        summary = sc.summary(res)
        summary.to_csv(tab / f"estados_resumo_k{k}.csv")
        print(summary.to_string())
        saver.save(sc.fig_dendrogram(res), "k3_estados_dendrograma")
        saver.save(sc.fig_map(res), f"k4_estados_grupos_k{k}")
        plt.close("all")
    print("\nConcluído.")


if __name__ == "__main__":
    main()
