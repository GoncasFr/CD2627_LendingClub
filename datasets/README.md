# Dados

Os dados **não estão no GitHub**: os dois ficheiros têm cerca de 3,3 GB e o
GitHub não aceita ficheiros acima de 100 MB. Esta pasta fica no repositório
só com estas instruções.

## 1. Origem

**Lending Club Loan Data (2007–2018)**, publicado no Kaggle por
*wordsforthewise*: <https://www.kaggle.com/datasets/wordsforthewise/lending-club>

| Ficheiro | Linhas | Colunas | Conteúdo |
|---|---|---|---|
| `accepted_2007_to_2018Q4.csv` | 2 260 701 (33 de rodapé, sem dados) | 151 | empréstimos concedidos, com o perfil de crédito e o estado em março de 2019 |
| `rejected_2007_to_2018Q4.csv` | 27 648 741 | 9 | pedidos recusados |

## 2. Como obter e onde colocar

1. Entrar no Kaggle (é preciso uma conta gratuita) e descarregar o conjunto
   de dados na página acima (botão *Download*).
2. Descompactar. Os ficheiros vêm dentro de pastas e, por vezes,
   comprimidos (`.csv.gz`): descompactar também esses.
3. Colocar os dois CSV **nesta pasta** (`datasets/`), com **estes nomes
   exatos**:

```
datasets/
├── README.md                      (este ficheiro)
├── accepted_2007_to_2018Q4.csv
└── rejected_2007_to_2018Q4.csv
```

4. Confirmar, na raiz do projeto:

```bash
python -c "from lendingclub.config import Paths; p = Paths(); print(p.accepted_csv.exists(), p.rejected_csv.exists())"
```

Deve aparecer `True True`.

## 3. O que o projeto gera a partir daqui

| Pasta / ficheiro | Gerado por | Conteúdo |
|---|---|---|
| `datasets/processed/*.parquet` | `scripts/build_datasets.py` | coortes limpas e partições de treino e teste de cada tarefa |
| `datasets/processed/ultimo_pagamento.parquet` | `scripts/run_sensitivity.py --so I` | data do último pagamento, só para reconstruir o estado numa data anterior (análise I) |

Nada disto é versionado (está no `.gitignore`): volta a gerar-se com os
scripts, pela ordem indicada no `README.md` da raiz.

## 4. Notas sobre os dados

- O `loan_status` é uma **fotografia de março de 2019**, confirmada por três
  colunas independentes (`last_pymnt_d`, `last_credit_pull_d` e
  `next_pymnt_d`; ver `outputs/profiling/`).
- Não há linhas nem identificadores duplicados. `member_id` está 100% vazio,
  por isso não é possível identificar mutuários com mais de um empréstimo.
- No ficheiro de recusados, `Risk_Score = 0` significa omisso e a coluna do
  DTI vem como texto com `%` (o enunciado e o `cleaning.py` tratam ambos).
