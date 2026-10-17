# Modelação Preditiva de Risco de Crédito no Mercado P2P (LendingClub)
**Mestrado em Engenharia Informática — Universidade da Madeira**  
**Unidade Curricular:** Ciência de Dados (2026/2027)  
**Autor:** Gonçalo Franquinho  

---

## 1. Objetivos do Projeto (Fases 1 a 3)
Este repositório documenta a implementação prática das três primeiras fases do ciclo analítico sobre a base de dados histórica da LendingClub (2007–2018):
* **Regressão Pré-Precificação:** Estimação da taxa de juro nominal (`int_rate`) sem fuga de informação.
* **Classificação Ordinal a 3 Classes:** Antecipação do desfecho do crédito (*Good standing*, *At risk*, *Default*) no momento da concessão contratual.
* **Clustering Não-Supervisionado:** Mapeamento de perfis patrimoniais e de solvabilidade.

---

## 2. Metodologia e Salvaguardas Metodológicas
* **Auditoria Anti-Leakage:** Exclusão sistemática de variáveis de cobrança pós-originação (`total_pymnt`, `recoveries`, `last_fico_*`) e de variáveis determinísticas da taxa na regressão (`grade`, `sub_grade`, `installment`).
* **Mitigação do Viés de Censura à Direita:** Exclusão estrita de empréstimos com estado ativo (`Current`) sem mora registada.
* **Particionamento Temporal:** Corte cronológico fixado em 01/01/2017:
  * **Treino Histórico (2007–2016):** 1 129 813 registos (utilizados na análise exploratória, testes e engenharia).
  * **Teste Final Held-Out (2017–2018):** 249 789 registos blindados contra leitura.
* **Inferência Estatística:** Testes formais (Mann-Whitney U, Welch's t-test e Qui-Quadrado) subordinados à análise de pressupostos e dimensão do efeito (*effect size*).
* **Engenharia de Atributos:** 12 novas variáveis financeiras com salvaguarda de denominadores e estabilização via *Winsorization*.

---

## 3. Estrutura do Repositório
* `notebooks/`: Caderno Jupyter com análise exploratória, PCA, UMAP e engenharia de atributos em Python.
* `r_scripts/`: Pipeline analítico completo em R (`01_analysis_and_hypotheses.R`) validando a consistência dos testes e variáveis.
* `outputs/`: 
  * `figures/`: Gráficos gerados (formatos vetorial PDF e imagem PNG).
  * `tables/`: Tabelas descritivas exportadas.
* `reports/`: Código-fonte em LaTeX (formato conferência IEEE) e relatório intercalar compilado.
* `datasets/`: Pasta local para acomodar os dados (ignorada no versionamento devido ao volume de dados).

---

## 4. Instruções de Reprodução

### Requisitos em Python
Para preparar o ambiente virtual e executar a análise exploratória em Python:
1. Criar e ativar o ambiente virtual:
   python3 -m venv .venv
   source .venv/bin/activate
2. Instalar as dependências necessárias:
   pip install pandas numpy scipy matplotlib seaborn scikit-learn umap-learn optuna
3. Executar o caderno Jupyter:
   jupyter notebook notebooks/01_eda_and_hypotheses.ipynb

### Requisitos em R
Para reproduzir os testes estatísticos e a engenharia de atributos via terminal:
1. Executar o script R diretamente:
   Rscript r_scripts/01_analysis_and_hypotheses.R
