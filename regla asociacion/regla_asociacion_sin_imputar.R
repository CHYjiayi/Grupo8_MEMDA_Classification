#  REGLAS DE ASOCIACIÓN CON LA BASE SIN IMPUTAR----------------------
#  Objetivo: repetir el análisis de reglas (mismos pasos y parámetros) con la
#  base limpia antes de imputar (01_datos_eda, con NA) y comprobar si la
#  imputación cambia los antecedentes importantes de divorced = Sí / No.
#  En las reglas de asociación un NA no es un problema: el individuo
#  simplemente no tiene ítem de esa variable.
#
#  Orden del script:
#  1. Preparación de la base
#  2. Base transaccional
#  3. Funciones (las mismas que en regla_asociacion_eclat4.R)
#  4. Reglas con divorced en el consecuente
#  5. Estabilidad: frente a la muestra y frente al soporte
#  6. Resultados
#  7. Comparación con la base imputada
#  8. Guardar las reglas
# ---------------------------------------------------------------------

library(arules)
library(tidyverse)

set.seed(2026)   # para la comprobación de estabilidad (mitades al azar)


# PREPARACIÓN DE LA BASE--------
# Mismos individuos (train) y mismas variables que en el análisis principal
# (sin years_married), para que la única diferencia sea la imputación.
vars_ar   <- setdiff(names(readRDS(file.path("datos", "05_datos_reglas.rds"))), "years_married")
ids_train <- readRDS(file.path("datos", "03_datos_outliers.rds")) %>%
    filter(conjunto == "train") %>%
    pull(ID)

# Escalas 0-10 -> tres tramos de igual amplitud (rango 0-10)
tres <- function(x) cut(x, c(-Inf, 10/3, 20/3, Inf), labels = c("bajo", "medio", "alto"))
# Variables continuas -> terciles (mismo número de individuos por tramo)
terc <- function(x) discretize(x, method = "frequency", breaks = 3,
                               labels = c("bajo", "medio", "alto"))

datos_na <- readRDS(file.path("datos", "01_datos_eda.rds")) %>%
    filter(ID %in% ids_train) %>%
    select(all_of(vars_ar)) %>%
    mutate(
        positive_negative_ratio = cut(positive_negative_ratio, c(-Inf, 1, 5, Inf),
                                      labels = c("<1", "1-5", ">=5"), right = FALSE),
        n_children    = cut(n_children, c(-Inf, 0, 2, Inf), labels = c("0", "1-2", "3+")),
        age_gap_years = cut(age_gap_years, c(-Inf, 2, 5, Inf), labels = c("0-2", "3-5", "6+")),
        across(c(contempt, criticism, defensiveness, stonewalling,
                 repair_attempt_success, financial_stress), tres),
        across(c(age_at_marriage, household_income_usd,
                 conflict_frequency_weekly, shared_activities_weekly), terc),
        divorced = factor(divorced, labels = c("No", "Sí")),
        across(where(is.character), factor)
    )

## Comprobaciones--------------
nrow(datos_na) == length(ids_train)                  # mismos individuos que en la base imputada (35999)
stopifnot(all(sapply(datos_na, is.factor)))          # que todas las variables son factores
round(100 * colMeans(is.na(datos_na)), 1)            # % de NA por variable (= % que se imputó)


# BASE TRANSACCIONAL--------------
ttr_na <- as(datos_na, "transactions")
N      <- length(ttr_na)
N
table(size(ttr_na))     # ya no todos tienen 18 ítems: cada NA es un ítem menos

# tasa de cada clase (referencia del lift)
round(itemFrequency(ttr_na)[c("divorced=Sí", "divorced=No")], 3)


# FUNCIONES ----------
# Reglas con la clase en el consecuente
# Eclat solo encuentra itemsets frecuentes;
# las reglas se generan a partir de ellos con ruleInduction().
# y nos quedamos con las que tienen la clase en el consecuente.
# Con el consecuente fijo, lift = confianza / prob(clase): fijar un lift mínimo
# es fijar una confianza mínima, conf_min = lift_min * prob(clase).
reglas_clase <- function(trans, clase, supp, lift_min, maxlen = 4) {
    p   <- unname(itemFrequency(trans)[clase])
    its <- eclat(trans, parameter = list(support = supp, minlen = 2, maxlen = maxlen),
                 control = list(verbose = FALSE))
    its <- subset(its, subset = items %in% clase)      # solo los itemsets que contienen la clase de var. resp
    r   <- ruleInduction(its, trans, confidence = lift_min * p)
    r   <- r[rhs(r) %in% clase]                        # consecuente = clase
    r   <- r[!is.redundant(r, measure = "confidence")] # quitamos las redundantes
    sort(r, by = "lift")
}

# % del top que vuelve a salir al repetir el análisis en dos mitades al azar
estabilidad_mitades <- function(reglas, trans, clase, supp, lift_min, top_n = 20) {
    n       <- length(trans)
    mitad_1 <- sample(n, floor(n / 2))
    mitad_2 <- setdiff(seq_len(n), mitad_1)
    top     <- labels(head(reglas, top_n))
    c(mitad_1 = mean(top %in% labels(reglas_clase(trans[mitad_1], clase, supp, lift_min))),
      mitad_2 = mean(top %in% labels(reglas_clase(trans[mitad_2], clase, supp, lift_min))))
}

# Variables que más aparecen en el antecedente de un conjunto de reglas
vars_lhs <- function(r) sort(table(sub("=.*", "", unlist(LIST(lhs(r))))), decreasing = TRUE)

# Variables del antecedente del top-30 con varios soportes
comparar_soportes <- function(trans, clase, lift_min, soportes = c(0.005, 0.01, 0.02),
                              ref = 0.01, top_n = 30) {
    tops   <- lapply(soportes, function(s) head(reglas_clase(trans, clase, s, lift_min), top_n))
    tablas <- lapply(tops, vars_lhs)
    vars   <- unique(unlist(lapply(tablas, names)))
    m <- sapply(tablas, function(t) setNames(as.numeric(t), names(t))[vars])
    m[is.na(m)] <- 0
    dimnames(m) <- list(vars, paste0("soporte_", soportes))
    list(variables_top = m[order(-m[, which(soportes == ref)]), ],
         individuos_regla_mas_debil = setNames(
             sapply(tops, function(r) round(min(quality(r)$support) * length(trans))),
             paste0("soporte_", soportes)))
}

# Tabla de las mejores reglas
tabla_reglas <- function(r, n = 20, n_total = N) {
    DATAFRAME(head(r, n), separate = TRUE) %>%
        select(-any_of("itemset")) %>%
        mutate(n_individuos = round(support * n_total), .after = support) %>%   # con el soporte sin redondear
        mutate(across(where(is.numeric), ~ round(.x, 3)))
}

# REGLAS CON DIVORCED EN EL CONSECUENTE--------------
# Mismos parámetros que en el análisis principal (justificados allí)
SOPORTE  <- 0.01
LIFT_MIN <- 1.3

reglas_si_na <- reglas_clase(ttr_na, "divorced=Sí", SOPORTE, LIFT_MIN)
reglas_no_na <- reglas_clase(ttr_na, "divorced=No", SOPORTE, LIFT_MIN)
c(n_reglas_si = length(reglas_si_na), n_reglas_no = length(reglas_no_na))


# ESTABILIDAD DE LOS RESULTADOS -------------
## Frente a la muestra -------------
estabilidad_mitades(reglas_si_na, ttr_na, "divorced=Sí", SOPORTE, LIFT_MIN)   # % del top-20 que se repite
estabilidad_mitades(reglas_no_na, ttr_na, "divorced=No", SOPORTE, LIFT_MIN)

## Frente al soporte -------------
comparar_soportes(ttr_na, "divorced=Sí", LIFT_MIN)
comparar_soportes(ttr_na, "divorced=No", LIFT_MIN)


# RESULTADOS: ANTECEDENTES IMPORTANTES-------------
## Cada ítem por separado (un solo antecedente) -------------
items_si_na <- reglas_clase(ttr_na, "divorced=Sí", SOPORTE, lift_min = 1, maxlen = 2)
items_no_na <- reglas_clase(ttr_na, "divorced=No", SOPORTE, lift_min = 1, maxlen = 2)
knitr::kable(tabla_reglas(items_si_na, n = length(items_si_na)), caption = "Ítems asociados con el divorcio (base sin imputar)")
knitr::kable(tabla_reglas(items_no_na, n = length(items_no_na)), caption = "Ítems asociados con el no divorcio (base sin imputar)")

## Combinaciones más generales, que afectan a más individuos (top por soporte, con lift >= 1.5) -------------
inspect(head(sort(subset(reglas_si_na, subset = lift >= 1.5), by = "support"), 10))
inspect(head(sort(subset(reglas_no_na, subset = lift >= 1.5), by = "support"), 10))

## Combinaciones más fuertes (top por lift) -------------
knitr::kable(tabla_reglas(reglas_si_na), caption = "Las 20 reglas con mayor lift: divorcio (base sin imputar)")
knitr::kable(tabla_reglas(reglas_no_na), caption = "Las 20 reglas con mayor lift: no divorcio (base sin imputar)")


# COMPARACIÓN CON LA BASE IMPUTADA-------------
imp     <- readRDS(file.path("datos", "05_reglas.rds"))   # reglas del análisis principal (base imputada)
ttr_imp <- as(select(readRDS(file.path("datos", "05_datos_reglas.rds")), -years_married), "transactions")

# número de reglas
data.frame(clase       = c("Sí", "No"),
           imputada    = c(length(imp$reglas_si), length(imp$reglas_no)),
           sin_imputar = c(length(reglas_si_na), length(reglas_no_na)))

# % del top-20 de la base imputada que también sale con la base sin imputar
round(c(si = mean(labels(head(imp$reglas_si, 20)) %in% labels(reglas_si_na)),
        no = mean(labels(head(imp$reglas_no, 20)) %in% labels(reglas_no_na))), 2)

# lift de cada ítem por separado, imputada vs sin imputar
# (si los ítems importantes y su lift son parecidos, la imputación no cambia la conclusión)
items_si_imp <- reglas_clase(ttr_imp, "divorced=Sí", SOPORTE, lift_min = 1, maxlen = 2)
items_no_imp <- reglas_clase(ttr_imp, "divorced=No", SOPORTE, lift_min = 1, maxlen = 2)
lift_items <- function(r) setNames(round(quality(r)$lift, 2), labels(lhs(r)))
full_join(enframe(lift_items(items_si_imp), "item", "lift_imputada"),
          enframe(lift_items(items_si_na),  "item", "lift_sin_imputar"), by = "item")
full_join(enframe(lift_items(items_no_imp), "item", "lift_imputada"),
          enframe(lift_items(items_no_na),  "item", "lift_sin_imputar"), by = "item")



# GUARDAR LAS REGLAS-------------
saveRDS(list(reglas_si = reglas_si_na, reglas_no = reglas_no_na,
             parametros = c(soporte = SOPORTE, lift_min = LIFT_MIN)),
        file.path("datos", "05_reglas_sin_imputar.rds"))

#compara reglas con base imputada y sin:
round(c(si = mean(labels(imp$reglas_si) %in% labels(reglas_si_na)),
        no = mean(labels(imp$reglas_no) %in% labels(reglas_no_na))), 2)
#si   no 
#0.87 0.93 