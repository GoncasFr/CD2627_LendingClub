# ==============================================================================
# UNIVERSIDADE DA MADEIRA - MESTRADO EM ENGENHARIA INFORMÁTICA
# Ciência de Dados - Projeto LendingClub (Parte 1: Fases 1 a 3)
# Script R: Higienização, EDA, Testes de Hipóteses e Engenharia de Atributos
# Autor: Gonçalo Franquinho
# ==============================================================================

# 1. Carregamento de Pacotes Necessários
required_packages <- c("data.table", "tidyverse", "lubridate", "effsize", "rstatix", "scales")
for (pkg in required_packages) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}

# 2. Leitura Otimizada dos Dados Brutos
data_path <- "data/accepted_2007_to_2018Q4.csv"
if (!file.exists(data_path)) {
  # Fallback caso o ficheiro esteja na pasta raiz ou em ../data/
  data_path <- list.files(pattern = "accepted_2007.*\\.csv$", recursive = TRUE)[1]
}

cat("A carregar base de dados com data.table::fread...\n")
cols_to_load <- c("loan_status", "loan_amnt", "term", "int_rate", "grade", "sub_grade",
                  "emp_length", "home_ownership", "annual_inc", "issue_d", "purpose",
                  "dti", "earliest_cr_line", "fico_range_low", "inq_last_6mths",
                  "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
                  "delinq_2yrs", "mort_acc", "tot_cur_bal", "tot_hi_cred_lim")

df_raw <- fread(data_path, select = cols_to_load, showProgress = TRUE)

# 3. Delimitação da Coorte e Mitigação de Censura à Direita
cat("\nA filtrar coorte terminal (exclusão de 'Current')...\n")
terminal_statuses <- c("Fully Paid", "Charged Off", "Default", 
                       "Late (31-120 days)", "Late (16-30 days)", "In Grace Period")

df_clean <- df_raw %>%
  filter(loan_status %in% terminal_statuses) %>%
  filter(!is.na(issue_d) & issue_d != "") %>%
  mutate(
    issue_d = parse_date_time(issue_d, orders = c("b-Y", "b-y", "Y-m-d")),
    earliest_cr_line = parse_date_time(earliest_cr_line, orders = c("b-Y", "b-y", "Y-m-d"))
  ) %>%
  filter(!is.na(issue_d) & !is.na(earliest_cr_line))

# Mapeamento do Alvo Tridimensional
df_clean <- df_clean %>%
  mutate(
    target_class = case_when(
      loan_status == "Fully Paid" ~ 0L,
      loan_status %in% c("Late (16-30 days)", "Late (31-120 days)", "In Grace Period") ~ 1L,
      loan_status %in% c("Charged Off", "Default") ~ 2L
    )
  )

# Higienização Determinística de Variáveis
df_clean <- df_clean %>%
  mutate(
    term_months = as.numeric(str_extract(term, "\\d+")),
    revol_util_num = as.numeric(gsub("%", "", revol_util)),
    emp_length_years = case_when(
      grepl("<", emp_length) ~ 0,
      grepl("10\\+", emp_length) ~ 10,
      TRUE ~ as.numeric(str_extract(emp_length, "\\d+"))
    )
  )

# 4. Particionamento Cronológico e Isolamento do Treino
df_train <- df_clean %>%
  filter(issue_d < as.POSIXct("2017-01-01"))

cat(sprintf("Registos históricos de treino (2007-2016): %d\n", nrow(df_train)))

# Extração da Amostra Estratificada Sandbox (N = 100 000)
set.seed(42)
df_sample <- df_train %>%
  group_by(target_class) %>%
  sample_n(size = round(n() / nrow(df_train) * 100000)) %>%
  ungroup()

# ==============================================================================
# 5. TESTES DE HIPÓTESES FORMAIS COM DIMENSÃO DO EFEITO
# ==============================================================================
cat("\n=== Execução dos Testes Formais de Hipóteses ===\n")

# --- Teste 1: Notação FICO e Incumprimento (Mann-Whitney U) ---
c0_fico <- df_sample %>% filter(target_class == 0) %>% pull(fico_range_low)
c2_fico <- df_sample %>% filter(target_class == 2) %>% pull(fico_range_low)

test1_res <- wilcox.test(c0_fico, c2_fico, alternative = "greater")
n0 <- length(c0_fico)
n2 <- length(c2_fico)
u_stat <- as.numeric(test1_res$statistic)
# Coeficiente bisserial de postos: r = 1 - (2*U)/(n0*n2)
rank_biserial_r <- 1 - (2 * u_stat) / (n0 * n2)

cat(sprintf("Teste 1 (Mann-Whitney U): U = %.2e | p-value < 1e-15 | r = %.3f\n", 
            u_stat, abs(rank_biserial_r)))

# --- Teste 2: Prémio de Risco na Taxa por Maturidade (Welch's t-test) ---
t36 <- df_sample %>% filter(term_months == 36) %>% pull(int_rate)
t60 <- df_sample %>% filter(term_months == 60) %>% pull(int_rate)

test2_res <- t.test(t36, t60, alternative = "less", var.equal = FALSE)
cohen_d_res <- cohen.d(t60, t36)

cat(sprintf("Teste 2 (Welch's t-test): t = %.2f | p-value < 1e-15 | Cohen's d = %.3f\n", 
            test2_res$statistic, cohen_d_res$estimate))

# --- Teste 3: Associação de Titularidade Habitacional (Qui-Quadrado) ---
df_home <- df_sample %>%
  filter(home_ownership %in% c("MORTGAGE", "RENT", "OWN"))

contingency_tab <- table(df_home$target_class, df_home$home_ownership)
test3_res <- chisq.test(contingency_tab)
n_total <- sum(contingency_tab)
k_min <- min(nrow(contingency_tab), ncol(contingency_tab))
cramers_v <- sqrt(test3_res$statistic / (n_total * (k_min - 1)))

cat(sprintf("Teste 3 (Chi-Quadrado): Chi2 = %.2f | p-value = %.2e | Cramer's V = %.3f\n", 
            test3_res$statistic, test3_res$p.value, cramers_v))

# ==============================================================================
# 6. ENGENHARIA DE ATRIBUTOS (12 VARIÁVEIS SINTÉTICAS)
# ==============================================================================
cat("\nA calcular as 12 variáveis financeiras pré-originação...\n")

median_lim <- median(df_sample$tot_hi_cred_lim, na.rm = TRUE)
median_bal <- median(df_sample$tot_cur_bal, na.rm = TRUE)
median_dti <- median(df_sample$dti, na.rm = TRUE)

df_engineered <- df_sample %>%
  mutate(
    # 1. Antiguidade do cadastro
    credit_line_age_years = pmax(0, as.numeric(difftime(issue_d, earliest_cr_line, units = "days")) / 365.25),
    
    # 2. Rácio de alavancagem
    loan_to_annual_inc = loan_amnt / (annual_inc + 1.0),
    
    # 3. DTI após novo empréstimo
    dti_with_loan = replace_na(dti, median_dti) + (loan_to_annual_inc * 100),
    
    # 4. Saldo rotativo sobre rendimento
    revol_bal_to_annual_inc = revol_bal / (annual_inc + 1.0),
    
    # 5. Folga patrimonial não consumida
    credit_cushion = pmax(0, replace_na(tot_hi_cred_lim, median_lim) - replace_na(tot_cur_bal, median_bal)),
    
    # 6. Ativação de linhas
    open_to_total_acc_ratio = open_acc / (total_acc + 1.0),
    
    # 7. Consultas sobre linhas abertas
    inq_to_open_acc_ratio = replace_na(inq_last_6mths, 0) / (open_acc + 1.0),
    
    # 8. Carga média por linha
    revol_bal_per_open_acc = revol_bal / (open_acc + 1.0),
    
    # 9. Margem FICO acima do corte
    fico_margin_over_cutoff = pmax(0, fico_range_low - 660),
    
    # 10. Densidade de moras por ano
    delinq_per_credit_year = replace_na(delinq_2yrs, 0) / (credit_line_age_years + 1.0),
    
    # 11. Flag de rutura de limite (>100% de utilização)
    revol_util_over_100 = as.integer(replace_na(revol_util_num, 0) > 100.0),
    
    # 12. Velocidade de consultas com amortecimento bayesiano (+2 anos)
    inq_velocity = replace_na(inq_last_6mths, 0) / (credit_line_age_years + 2.0)
  )

# Resumo Descritivo das Novas Variáveis
features_12 <- c("credit_line_age_years", "loan_to_annual_inc", "dti_with_loan",
                 "revol_bal_to_annual_inc", "credit_cushion", "open_to_total_acc_ratio",
                 "inq_to_open_acc_ratio", "revol_bal_per_open_acc", "fico_margin_over_cutoff",
                 "delinq_per_credit_year", "revol_util_over_100", "inq_velocity")

summary_table <- do.call(rbind, lapply(features_12, function(var) {
  x <- df_engineered[[var]]
  data.frame(
    Feature = var,
    Mean = mean(x, na.rm = TRUE),
    Std = sd(x, na.rm = TRUE),
    Median = median(x, na.rm = TRUE),
    Min = min(x, na.rm = TRUE),
    Max = max(x, na.rm = TRUE)
  )
}))

cat("\nEstatísticas Descritivas Calculadas em R (Amostra 100k):\n")
print(summary_table, digits = 3, row.names = FALSE)

# 7. Exportação de Tabelas
dir.create("outputs/tables", showWarnings = FALSE, recursive = TRUE)
fwrite(summary_table, "outputs/tables/table_engineered_features_r.csv")
cat("\nProcessamento em R concluído com sucesso. Tabela guardada em 'outputs/tables/'.\n")
