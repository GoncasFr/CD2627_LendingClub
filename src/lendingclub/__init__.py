"""Pacote do projeto LendingClub (Ciência de Dados, UMa 2026/27).

Módulos da etapa 1 (preparação de dados):
    config       caminhos, datas de corte e constantes
    parsing      conversões determinísticas (texto -> datas/números)
    eligibility  matriz de elegibilidade das colunas por tarefa
    loaders      leitura dos ficheiros accepted e rejected
    cleaning     limpeza determinística e registo de exclusões
    cohorts      construção das coortes de cada tarefa
    splits       partições temporais e validação cruzada por períodos

Módulos da etapa 2 (features e pré-processamento):
    features       FeatureEngineer e catálogo das features novas
    preprocessing  pipelines por tarefa (transformações aprendidas)

Módulos da etapa 3 (EDA e testes de hipóteses):
    eda          EDAPlotter: figuras A1-F3 e diagnóstico das features
    hypothesis   HypothesisTester: testes, effect sizes, bootstrap, Holm
    dimred       DimensionalityReducer: PCA (G1) e UMAP (G2)
    analysis     funções partilhadas pelo script run_eda.py e pelo notebook
"""

__version__ = "0.2.0"
