# Risco de crédito e taxa de juro na LendingClub (2013–2018)

**Mestrado em Engenharia Informática — Universidade da Madeira**
**Unidade curricular:** Ciência de Dados (2026/2027)
**Autor:** Gonçalo Franquinho

Projeto organizado segundo o *Data Analytics Lifecycle*. A **Parte 1** cobre as
Fases 1 a 3 (Discovery, preparação de dados e planeamento de modelos); a
**Parte 2** cobre as Fases 4 a 6 (modelação, avaliação e operacionalização).

---

## 1. Tarefas

| Tarefa | Pergunta | Momento de previsão | Alvo |
|---|---|---|---|
| Regressão | Que taxa de juro receberia este candidato? | antes da precificação | `int_rate` |
| Classificação | Qual será o desfecho do empréstimo? | na originação | 3 classes de `loan_status` (Good standing / At risk / Default) |
| Clustering | Que perfis de mutuários e de estados existem? | — | — |

## 2. Estrutura do repositório

```
├── src/
│   ├── lendingclub/          pacote do projeto (programação orientada a objetos)
│   │   ├── config.py         caminhos, datas de corte, constantes
│   │   ├── parsing.py        conversões determinísticas (texto -> datas/números)
│   │   ├── eligibility.py    elegibilidade das 151 colunas por tarefa
│   │   ├── loaders.py        leitura dos ficheiros accepted e rejected
│   │   ├── cleaning.py       limpeza determinística e registo de exclusões
│   │   ├── cohorts.py        coortes de regressão, classificação e madura
│   │   ├── splits.py         partições temporais e validação cruzada temporal
│   │   ├── features.py       engenharia de features + catálogo
│   │   ├── preprocessing.py  pipelines scikit-learn por tarefa
│   │   ├── eda.py            figuras da análise exploratória
│   │   ├── hypothesis.py     testes de hipóteses (effect size, bootstrap, Holm)
│   │   ├── dimred.py         PCA e UMAP
│   │   ├── analysis.py       funções partilhadas por scripts e notebook
│   │   ├── evaluation.py     métricas, validação temporal, pesquisa, bootstrap
│   │   ├── results.py        análise dos resultados (VC, bootstrap, importância)
│   │   ├── clustering.py     segmentos de mutuários e grupos de estados
│   │   ├── complementary.py  coorte madura, mudança de proporções, equidade
│   │   ├── sensitivity.py    análises de sensibilidade (D17)
│   │   ├── sensitivity_report.py  veredictos e figuras das análises de sensibilidade
│   │   ├── label_availability.py  estado de cada empréstimo numa data anterior (análise I, D21)
│   │   ├── deployment.py     previsão para empréstimos novos, fichas técnicas, retreino
│   │   ├── monitoring.py     deriva (PSI), desempenho e regras de monitorização
│   │   └── models/
│   │       ├── knn.py        kNN de raiz em NumPy (árvore k-d e pesquisa por blocos)
│   │       ├── torch_mlp.py  rede neuronal (MLP) em PyTorch
│   │       └── registry.py   modelos e espaços de hiperparâmetros
│   └── profiling.py          auditoria dos ficheiros brutos
├── scripts/                  passos pesados, corridos uma vez
├── app/dashboard.py          dashboard (Streamlit): prever, explorar, monitorizar, treinar
├── notebooks/
│   ├── 01_preparacao_eda.ipynb   Parte 1: preparação, EDA, hipóteses, features
│   ├── 02_modelacao.ipynb        Parte 2: modelos, avaliação, clustering, análises complementares e de sensibilidade
│   └── 03_operacionalizacao.ipynb  Fase 6: plano de implementação, previsão, monitorização, retreino
├── tests/                    testes automáticos (pytest)
├── outputs/
│   ├── profiling/            tabelas da auditoria
│   ├── figures/              figuras (PNG para o notebook, PDF para o LaTeX)
│   ├── tables/               tabelas de evidência (elegibilidade, exclusões, ...)
│   └── models/               resultados da Parte 2 (modelos .joblib não versionados)
├── r_scripts/01_parte1.R     Parte 1 em R (coorte e H1–H6, comparados com o Python)
├── docs/decisoes.md          registo de decisões metodológicas (D0–D21)
├── reports/                  relatório em LaTeX
└── datasets/                 dados (NÃO versionados; instruções em datasets/README.md)
```

## 3. Dados (descarregar à parte)

Os dados não estão no GitHub (cerca de 3,3 GB). Descarregar do Kaggle:
<https://www.kaggle.com/datasets/wordsforthewise/lending-club>

1. Descarregar e descompactar os dois ficheiros.
2. Colocá-los na pasta `datasets/` com **estes nomes exatos**:
   - `datasets/accepted_2007_to_2018Q4.csv`
   - `datasets/rejected_2007_to_2018Q4.csv`

Instruções completas, com o tamanho de cada ficheiro e uma verificação, em
[`datasets/README.md`](datasets/README.md).

## 4. Instalação

Requer Python 3.11 ou superior (testado com 3.12.3 em Linux Mint). As
versões das bibliotecas estão fixadas no `pyproject.toml`: são as do
ambiente em que os resultados foram obtidos.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install -e ".[dashboard]"      # só para o dashboard (Streamlit)
```

O `pip install -e` instala o pacote `lendingclub` em modo editável e todas as
dependências declaradas no `pyproject.toml`.

**PyTorch (rede neuronal da Parte 2)** é instalado à parte, porque a versão
depende da placa gráfica. Para GPUs NVIDIA recentes (por exemplo RTX 50,
que exigem CUDA 12.8 ou superior):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Sem GPU: `pip install torch --index-url https://download.pytorch.org/whl/cpu`
(funciona igual, mais devagar). Sem PyTorch, o resto do projeto funciona e a
rede neuronal é saltada.

**R (verificação da Parte 1)**: testado com R 4.3.3. Instalar os dois pacotes
uma vez, dentro do R:

```r
install.packages(c("data.table", "nanoparquet"))
```

O `nanoparquet` lê os ficheiros `.parquet` sem as dependências do `arrow`.

## 5. Execução (por esta ordem)

| # | Comando | O que faz | Tempo aprox. |
|---|---|---|---|
| 1 | `python src/profiling.py` | Auditoria dos CSV brutos → `outputs/profiling/` | 2 min |
| 2 | `python scripts/build_datasets.py` | Limpeza, coortes e partições → `datasets/processed/*.parquet` e tabelas de exclusões | 1–2 min |
| 3 | `python scripts/build_features_report.py` | Catálogo de features e verificação do pipeline | 30 s |
| 4 | `python scripts/run_eda.py` | Figuras A1–F3 e testes de hipóteses H1–H6 | 2–5 min |
| 5 | `Rscript r_scripts/01_parte1.R` | Parte 1 em R: coorte e H1–H6 numa implementação independente, comparada com o Python → `outputs/tables/r/` | 5–10 min |
| 6 | `python scripts/run_dimred.py` | PCA e UMAP (G1, G2) | 1 min |
| 7 | `jupyter lab notebooks/01_preparacao_eda.ipynb` | Notebook da Parte 1 (explica e reproduz tudo) | 3–5 min |
| 8 | `python scripts/run_models.py --piloto` | Mede tempos e estima a duração da corrida real | 15–40 min |
| 9 | `python scripts/run_models.py` | Afinação (validação temporal) e avaliação final no teste | várias horas |
| 10 | `python scripts/analyze_results.py` | Comparação dos modelos, bom vs. mau, erros por grau, importância | 10–20 min |
| 11 | `python scripts/run_clustering.py --k-mutuarios 2 --k-estados 3` | Clustering de mutuários e de estados (ver D13) | 10–20 min |
| 12 | `python scripts/run_complementary.py` | Coorte madura, mudança de proporções, equidade | < 15 min |
| 13 | `python scripts/run_sensitivity.py` (primeiro com `--piloto`) | Análises de sensibilidade às suposições do desenho (D17; a I, rótulos observáveis na data do treino, é a D21) | 6–10 h (a I sozinha, `--so I`: ~30 min) |
| 14 | `python scripts/analyze_sensitivity.py` | Veredicto de cada hipótese da D17 e da D21, tabelas e figuras S1–S4 | segundos |
| 15 | `jupyter lab notebooks/02_modelacao.ipynb` | Notebook da Parte 2 (lê os resultados gravados; não treina) | < 1 min |
| 16 | `python scripts/run_deployment.py` | Fase 6: fichas técnicas, pacotes dos modelos (zip), teste de carregamento, monitorização | 2–5 min |
| 17 | `jupyter lab notebooks/03_operacionalizacao.ipynb` | Notebook da Fase 6 (plano de implementação, previsão ao vivo, monitorização) | < 1 min |
| 18 | `streamlit run app/dashboard.py` | Dashboard (opcional; `pip install -e ".[dashboard]"` da primeira vez) | abre no navegador |

Os passos 8 e 12 podem ser interrompidos e retomados: volta a correr o mesmo
comando e continua onde parou (cada configuração e cada modelo final ficam
gravados assim que terminam). Se o passo 13 gravar resultados impossíveis
(por exemplo, por instabilidade do hardware, ver D18),
`python scripts/run_sensitivity.py --refazer-suspeitos` marca-os e refá-los.

Testes automáticos: `pytest` (a partir da raiz do projeto).

## 6. Decisões metodológicas principais

- **Coorte a partir de 2013:** antes disso cerca de 25 colunas de bureau não eram recolhidas.
- **Uma coorte por tarefa:** a regressão inclui empréstimos `Current` (a taxa é conhecida desde a emissão); a classificação exclui-os.
- **Partições por data de calendário:** regressão treino 2013–2017 / teste 2018; classificação treino 2013–2016 / teste 2017–2018.
- **Fotografia única do estado (março de 2019):** a classificação é uma validação *out-of-time* numa fotografia única, não um *backtest* histórico; uma coorte complementar de empréstimos já terminados mede o enviesamento.
- **Elegibilidade por momento de previsão:** grau, sub-grau, prestação e verificação de rendimento proibidos na regressão; 37 colunas de *leakage* excluídas das duas tarefas.
- **Transformações aprendidas só no treino**, dentro de pipelines scikit-learn.

A justificação completa de cada decisão está nos notebooks e no registo de
decisões [`docs/decisoes.md`](docs/decisoes.md) (D0–D21: decisão, evidência,
alternativas rejeitadas e, nas análises de sensibilidade, as hipóteses
registadas antes de correr).
