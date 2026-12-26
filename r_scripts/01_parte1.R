# =============================================================================
# Parte 1 em R: coorte e testes de hipóteses H1–H6
# =============================================================================
#
# O enunciado pede que as perguntas da Parte 1 sejam implementadas em Python
# e em R. Este script refaz, numa implementação independente, os testes de
# hipóteses do notebook 01 (H1–H6) sobre os MESMOS dados: os ficheiros
# processados por scripts/build_datasets.py (coorte a partir de 2013, só os
# treinos e a amostra de 1% dos recusados de 2013–2016; o teste nunca é lido
# nos testes de hipóteses).
#
# Diferença deliberada face ao Python: aqui tudo (estatísticas, valores-p,
# tamanhos de efeito e o bootstrap de 500 reamostragens dos IC a 95%) usa
# TODOS os dados; o Python usa uma amostra aleatória de 100 mil
# observações por teste. Por isso os números não coincidem até à última
# casa. A comparação gravada mostra, por hipótese, a diferença entre o
# efeito do R e o do Python em erros-padrão da amostra do Python e se a
# decisão (Holm, 5%) é a mesma. A verificação de que as duas
# implementações fazem o mesmo cálculo com os mesmos dados está no
# notebook 01 (secção 6.1), que recalcula os efeitos do Python com todos
# os dados.
#
# Como correr (na raiz do projeto, depois do build_datasets.py e do
# run_eda.py):
#     Rscript r_scripts/01_parte1.R
#
# Pacotes (instalar uma vez, dentro do R):
#     install.packages(c("data.table", "nanoparquet"))
#
# Saídas (outputs/tables/r/):
#     resumo_coorte_r.csv        tamanhos e proporções das classes
#     hipoteses_r.csv            H1–H6: teste, n, estatística, p, Holm,
#                                efeito com IC95%, magnitude, decisão
#     comparacao_python_r.csv    efeito R vs. Python e mesma decisão?
# =============================================================================

suppressPackageStartupMessages({
  for (p in c("data.table", "nanoparquet")) {
    if (!requireNamespace(p, quietly = TRUE)) {
      stop(sprintf("Falta o pacote '%s'. No R: install.packages(c(\"data.table\", \"nanoparquet\"))", p))
    }
  }
  library(data.table)
})

SEED <- 42
N_BOOT <- 500              # reamostragens do bootstrap (como no Python)
ALPHA <- 0.05
EDA_END <- as.Date("2017-01-01")            # fim do período da EDA
RISK_SCORE_CHANGE <- as.Date("2013-11-05")  # Risk_Score deixa de ser FICO

# --- caminhos ----------------------------------------------------------------
project_root <- function() {
  env <- Sys.getenv("LENDINGCLUB_ROOT")
  if (nzchar(env)) return(normalizePath(env))
  arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(arg)) return(normalizePath(file.path(dirname(sub("^--file=", "", arg[1])), "..")))
  normalizePath(getwd())
}
ROOT <- project_root()
PROC <- file.path(ROOT, "datasets", "processed")
OUT <- file.path(ROOT, "outputs", "tables", "r")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

read_cols <- function(name, cols) {
  f <- file.path(PROC, paste0(name, ".parquet"))
  if (!file.exists(f)) stop("Não encontro ", f, ": correr primeiro scripts/build_datasets.py")
  d <- tryCatch(nanoparquet::read_parquet(f, col_select = cols),
                error = function(e) nanoparquet::read_parquet(f)[, cols])
  d <- as.data.table(d)
  for (c in names(d)) {
    if (inherits(d[[c]], c("POSIXct", "Date", "IDate"))) d[[c]] <- as.Date(d[[c]])
    if (is.factor(d[[c]])) d[[c]] <- as.character(d[[c]])
  }
  d
}

cat("A ler os dados processados de", PROC, "\n")
clf <- read_cols("classificacao_treino",
                 c("issue_d", "target_class", "dti", "purpose", "fico_range_low"))
reg <- read_cols("regressao_treino",
                 c("issue_d", "loan_amnt", "term", "int_rate",
                   "fico_range_low", "fico_range_high"))
rej <- read_cols("rejected_amostra",
                 c("application_date", "amount_requested", "risk_score"))
rej <- rej[application_date < EDA_END]
acc_1316 <- reg[issue_d < EDA_END]

# --- 1. resumo da coorte -----------------------------------------------------
n_rows <- function(name, col) nrow(read_cols(name, col))
clf_te <- read_cols("classificacao_teste", "target_class")
prop <- function(y) round(100 * as.numeric(table(factor(y, levels = 0:2))) / length(y), 2)
resumo <- data.table(
  particao = c("regressao_treino", "regressao_teste",
               "classificacao_treino", "classificacao_teste"),
  n = c(nrow(reg), n_rows("regressao_teste", "issue_d"), nrow(clf), nrow(clf_te)),
  emitidos_de = c(as.character(min(reg$issue_d)), NA, as.character(min(clf$issue_d)), NA),
  emitidos_ate = c(as.character(max(reg$issue_d)), NA, as.character(max(clf$issue_d)), NA),
  pct_good = c(NA, NA, prop(clf$target_class)[1], prop(clf_te$target_class)[1]),
  pct_at_risk = c(NA, NA, prop(clf$target_class)[2], prop(clf_te$target_class)[2]),
  pct_default = c(NA, NA, prop(clf$target_class)[3], prop(clf_te$target_class)[3]))
fwrite(resumo, file.path(OUT, "resumo_coorte_r.csv"))
print(resumo)

# --- 2. funções dos testes ---------------------------------------------------
set.seed(SEED)

magnitude <- function(name, v) {
  cuts <- if (startsWith(name, "d")) c(0.2, 0.5, 0.8) else c(0.1, 0.3, 0.5)
  c("desprezável", "pequeno", "médio", "grande")[findInterval(abs(v), cuts) + 1]
}

# r = 2·U_a/(na·nb) − 1 (r > 0: valores de a tendem a ser maiores)
rank_biserial <- function(a, b) {
  r <- frank(c(a, b), ties.method = "average")
  u <- sum(r[seq_along(a)]) - length(a) * (length(a) + 1) / 2
  2 * u / (as.numeric(length(a)) * length(b)) - 1
}

# d de Cohen com a média simples das variâncias (como no Python)
cohen_d <- function(a, b) (mean(a) - mean(b)) / sqrt((var(a) + var(b)) / 2)

# V de Cramér a partir da tabela de contingência (qui-quadrado sem
# correção de continuidade, como no chisq.test(correct = FALSE))
cramers_v <- function(tab) {
  e <- outer(rowSums(tab), colSums(tab)) / sum(tab)
  chi <- sum((tab - e)^2 / e)
  sqrt(chi / (sum(tab) * (min(dim(tab)) - 1)))
}

# IC a 95% por bootstrap de percentis: reamostra cada grupo com reposição
boot_ci <- function(stat_fun, a, b) {
  bs <- replicate(N_BOOT, stat_fun(sample(a, replace = TRUE),
                                   sample(b, replace = TRUE)))
  as.numeric(quantile(bs, c(0.025, 0.975)))
}

clean <- function(x) { x <- suppressWarnings(as.numeric(x)); x[!is.na(x)] }

results <- list()
add <- function(code, test, n, stat, p, effect_name, effect, ci) {
  results[[length(results) + 1]] <<- data.table(
    codigo = code, teste = test, n = n, estatistica = stat, p_valor = p,
    efeito = effect_name, valor_efeito = effect,
    ic95_inf = ci[1], ic95_sup = ci[2])
}

mann_whitney <- function(code, a, b, alternative) {
  a <- clean(a); b <- clean(b)
  res <- wilcox.test(a, b, alternative = alternative, exact = FALSE)
  add(code, sprintf("Mann-Whitney U (%s)", alternative),
      sprintf("%d; %d", length(a), length(b)),
      as.numeric(res$statistic), res$p.value, "r rank-biserial",
      rank_biserial(a, b), boot_ci(rank_biserial, a, b))
}

welch_t <- function(code, a, b, alternative) {
  a <- clean(a); b <- clean(b)
  res <- t.test(a, b, alternative = alternative, var.equal = FALSE)
  add(code, sprintf("t de Welch (%s)", alternative),
      sprintf("%d; %d", length(a), length(b)),
      as.numeric(res$statistic), res$p.value, "d de Cohen",
      cohen_d(a, b), boot_ci(cohen_d, a, b))
}

chi2 <- function(code, x, y) {
  ok <- !is.na(x) & !is.na(y)
  x <- x[ok]; y <- y[ok]
  tab <- table(x, y)
  res <- chisq.test(tab, correct = FALSE)
  # bootstrap sobre as linhas: cada par (x, y) vira um código inteiro e a
  # tabela de cada reamostragem conta-se com tabulate (rápido)
  fx <- factor(x); fy <- factor(y)
  nx <- nlevels(fx); ny <- nlevels(fy)
  codes <- (as.integer(fx) - 1L) * ny + as.integer(fy)
  bs <- replicate(N_BOOT, {
    t <- matrix(tabulate(sample(codes, replace = TRUE), nx * ny),
                nrow = nx, byrow = TRUE)
    cramers_v(t[rowSums(t) > 0, colSums(t) > 0, drop = FALSE])
  })
  add(code, "Qui-quadrado de independência", sprintf("%d", length(x)),
      as.numeric(res$statistic), res$p.value, "V de Cramér",
      cramers_v(tab), as.numeric(quantile(bs, c(0.025, 0.975))))
}

# --- 3. H1–H6 (mesmas perguntas, dados e testes do notebook 01) --------------
cat("\nA correr H1–H6 com todos os dados (bootstrap com", N_BOOT,
    "reamostragens; 5 a 10 minutos)...\n")
c0 <- clf[target_class == 0]
c2 <- clf[target_class == 2]

# H1: DTI maior em Default?
mann_whitney("H1", c2$dti, c0$dti, "greater")

# H2: finalidade associada ao desfecho (sem At risk; finalidades < 1% agrupadas)
two <- clf[target_class != 1]
purpose <- as.character(two$purpose)
freq <- prop.table(table(purpose))
purpose[purpose %in% names(freq)[freq < 0.01]] <- "outras (<1%)"
chi2("H2", purpose, ifelse(two$target_class == 0, "Good", "Default"))

# H3: montante pedido difere entre aceites e recusados (2013–2016)
mann_whitney("H3", acc_1316$loan_amnt, rej$amount_requested, "two.sided")

# H4: pontuação menor nos recusados (jan–out 2013, Risk_Score = FICO)
rej_w <- rej[application_date >= as.Date("2013-01-01") & application_date < RISK_SCORE_CHANGE]
acc_w <- acc_1316[issue_d < as.Date("2013-11-01")]
mann_whitney("H4", rej_w$risk_score,
             (acc_w$fico_range_low + acc_w$fico_range_high) / 2, "less")

# H5: taxa maior a 60 meses (treino da regressão)
welch_t("H5", reg[term == 60]$int_rate, reg[term == 36]$int_rate, "greater")

# H6: FICO maior em Good standing
mann_whitney("H6", c0$fico_range_low, c2$fico_range_low, "greater")

res <- rbindlist(results)
res[, p_holm := p.adjust(p_valor, method = "holm")]
res[, magnitude := mapply(magnitude, efeito, valor_efeito)]
res[, decisao := ifelse(p_holm < ALPHA, "rejeita H0", "não rejeita H0")]
fwrite(res, file.path(OUT, "hipoteses_r.csv"))

# --- 4. comparação com o Python (notebook 01) --------------------------------
py_file <- file.path(ROOT, "outputs", "tables", "hypothesis_results.csv")
if (file.exists(py_file)) {
  py <- fread(py_file)[, .(codigo, efeito_python = valor_efeito,
                           ic95_inf_python = ic95_inf, ic95_sup_python = ic95_sup,
                           p_holm_python = p_holm)]
  cmp <- merge(res[, .(codigo, efeito, efeito_r = valor_efeito, p_holm_r = p_holm)],
               py, by = "codigo")
  cmp[, diferenca := efeito_r - efeito_python]
  # erro-padrão do efeito do Python a partir do seu IC (largura / 3,92)
  cmp[, diferenca_em_ep := diferenca / ((ic95_sup_python - ic95_inf_python) / 3.92)]
  cmp[, r_dentro_do_ic_python := efeito_r >= ic95_inf_python & efeito_r <= ic95_sup_python]
  cmp[, mesma_decisao := (p_holm_r < ALPHA) == (p_holm_python < ALPHA)]
  fwrite(cmp, file.path(OUT, "comparacao_python_r.csv"))
  cat("\nComparação com o Python:\n")
  print(cmp[, .(codigo, efeito, efeito_python = round(efeito_python, 4),
                efeito_r = round(efeito_r, 4), diferenca_em_ep = round(diferenca_em_ep, 2),
                r_dentro_do_ic_python, mesma_decisao)])
  cat(sprintf("\nEfeitos do R dentro do IC95%% do Python: %d de %d; mesma decisão: %d de %d\n",
              sum(cmp$r_dentro_do_ic_python), nrow(cmp), sum(cmp$mesma_decisao), nrow(cmp)))
} else {
  cat("\n(", py_file, "não existe: correr scripts/run_eda.py para comparar)\n")
}

cat("\nResultados em", OUT, "\n")
print(res[, .(codigo, teste, estatistica = signif(estatistica, 6), p_holm = signif(p_holm, 3),
              efeito, valor_efeito = round(valor_efeito, 4),
              ic95 = sprintf("[%.4f; %.4f]", ic95_inf, ic95_sup), magnitude, decisao)])
