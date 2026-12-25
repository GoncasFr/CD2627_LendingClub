"""Análises de sensibilidade (D17): testam as suposições do desenho.

Hipóteses e regras de interpretação registadas no decisoes.md (D17) ANTES
de correr. Nenhuma experiência muda os modelos finais nem usa o teste para
escolher. Requer que run_models.py e run_complementary.py já tenham corrido.

Como correr (raiz do projeto, .venv ativo)
------------------------------------------
    python scripts/run_sensitivity.py --piloto     # ~10-20 min: verifica tudo
    python scripts/run_sensitivity.py              # corrida longa (~8-10 h)
    python scripts/run_sensitivity.py --so A,B     # só algumas experiências
    python scripts/run_sensitivity.py --refazer-suspeitos
        # marca os resultados impossíveis já gravados e volta a calcular
        # só esses (num processo novo, com os dados recarregados; ver D18)

Retoma: se parar, volta a correr o mesmo comando; cada experiência continua
onde ficou. Uma experiência com erro fica registada e as seguintes correm.

Saídas: outputs/tables/sensibilidade/ (ou sensibilidade_piloto/)
    <experiência>.csv       resultados, linha a linha
    estado.csv              estado, início, fim e duração de cada experiência
    outputs/models/registo_sensibilidade_*.txt   tudo o que saiu no ecrã
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from datetime import datetime

import pandas as pd

from lendingclub.config import Paths
from lendingclub.sensitivity import (EXPERIMENTS, Context, Settings,
                                     mark_suspects)


class Tee:
    def __init__(self, path):
        self.file = open(path, "a", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--piloto", action="store_true",
                    help="versão pequena (amostras de 40 mil linhas) para "
                         "testar o código e estimar os tempos")
    ap.add_argument("--so", default="",
                    help="letras das experiências, ex.: A,B,F")
    ap.add_argument("--refazer-suspeitos", action="store_true",
                    help="refaz só as linhas com resultados impossíveis "
                         "ou com erro")
    args = ap.parse_args()

    paths = Paths()
    out = paths.tables_dir / ("sensibilidade_piloto" if args.piloto
                              else "sensibilidade")
    out.mkdir(parents=True, exist_ok=True)
    logs = paths.root / "outputs" / "models"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    sys.stdout = Tee(logs / f"registo_sensibilidade_{stamp}"
                     f"{'_piloto' if args.piloto else ''}.txt")
    sys.stderr = sys.stdout

    ctx = Context(paths, out, Settings.pilot() if args.piloto
                  else Settings(), pilot=args.piloto)
    state_path = out / "estado.csv"
    state = (pd.read_csv(state_path) if state_path.exists()
             else pd.DataFrame(columns=["exp", "nome", "status", "inicio",
                                        "fim", "minutos", "erro"]))
    wanted = {x.strip().upper() for x in args.so.split(",") if x.strip()}
    print(f"Início: {datetime.now():%Y-%m-%d %H:%M} | piloto={args.piloto}")
    if args.refazer_suspeitos:
        cv0 = pd.read_csv(paths.root / "outputs" / "models" / "regressao"
                          / "cv_resultados.csv")
        max_rmse = float(cv0.loc[cv0["model"] == "dummy", "rmse"].min())
        print(f"Regra: RMSE acima de {max_rmse:.4f} (Dummy na VC) = "
              "resultado impossível")
        todo = mark_suspects(out, max_rmse)
        if not todo:
            print("Nenhum resultado suspeito ou com erro: nada a refazer.")
            return
        print("A refazer: " + ", ".join(f"{k} ({n} linha(s))"
                                         for k, n in sorted(todo.items())))
        state = state[~state["exp"].isin(todo)]
        wanted = set(todo)
    try:
        import torch
        print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'não (CPU)'}")
    except ImportError:
        print("PyTorch não instalado: a MLP é saltada.")

    t_all = time.perf_counter()
    for code, name, func in EXPERIMENTS:
        if wanted and code not in wanted:
            continue
        done = state[(state["exp"] == code) & (state["status"] == "ok")]
        if not done.empty:
            print(f"\n=== {code}. {name}: já feita, saltada ===")
            continue
        print(f"\n=== {code}. {name} ({datetime.now():%H:%M}) ===",
              flush=True)
        start = datetime.now()
        t0 = time.perf_counter()
        status, err = "ok", ""
        try:
            func(ctx)
        except Exception as exc:                      # noqa: BLE001
            status, err = "erro", f"{type(exc).__name__}: {exc}"[:300]
            traceback.print_exc()
        minutes = (time.perf_counter() - t0) / 60
        print(f"--- {code}: {status} em {minutes:.1f} min ---", flush=True)
        state = state[state["exp"] != code]
        state = pd.concat([state, pd.DataFrame([{
            "exp": code, "nome": name, "status": status,
            "inicio": f"{start:%Y-%m-%d %H:%M}",
            "fim": f"{datetime.now():%Y-%m-%d %H:%M}",
            "minutos": round(minutes, 1), "erro": err}])],
            ignore_index=True)
        state.to_csv(state_path, index=False)

    print(f"\nTotal: {(time.perf_counter() - t_all) / 60:.1f} min")
    print(state.to_string(index=False))
    print(f"Fim: {datetime.now():%Y-%m-%d %H:%M}")


if __name__ == "__main__":
    main()
