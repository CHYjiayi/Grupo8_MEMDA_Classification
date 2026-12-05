#  REGLAS DE ASOCIACIÓN----------------------
#  Objetivo: descubrir los antecedentes que más se asocian con el
#  divorcio (divorced = Sí) y con el no divorcio (divorced = No), y
#  comprobar que el resultado es estable
#
#  Orden del script:
#  1. Preparación de la base (y decisión sobre years_married)
#  2. Base transaccional y exploración
#  3. Itemsets frecuentes (eclat), descriptivo
#  4. Funciones
#  5. Selección de parámetros: lift (-> confianza) y soporte
#  6. Reglas con divorced en el consecuente
#  7. Estabilidad: frente a la muestra y frente al soporte
#  8. Resultados: antecedentes importantes
#  9. Visualización
#  10. Anexo: efecto de incluir years_married
#  11. Guardar las reglas
# ---------------------------------------------------------------------

library(arules)
library(arulesViz)
library(tidyverse)

set.seed(2026)   # para la comprobación de estabilidad (mitades al azar)


# PREPARACIÓN DE LA BASE--------
base <- readRDS(file.path("datos", "03_datos_outliers.rds"))

# Escalas 0-10 -> tres tramos de igual amplitud (rango 0-10)
tres <- function(x) cut(x, c(-Inf, 10/3, 20/3, Inf), labels = c("bajo", "medio", "alto"))
# Variables continuas -> terciles (mismo número de individuos por tramo)
terc <- function(x) discretize(x, method = "frequency", breaks = 3,
                               labels = c("bajo", "medio", "alto"))

datos_ar <- base %>%
    filter(conjunto == "train") %>%          #divorced es NA en test--> sin test
    select(-ID, -conjunto,
           -both_employed, -cohabited_before, -religious_attendance) %>%
    mutate(
        years_married = cut(years_married, c(-Inf, 5, 10, 20, Inf),
                            labels = c("<5", "5-10", "10-20", ">20"), right = FALSE),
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
rm(base)

## Comprobaciones--------------
stopifnot(all(sapply(datos_ar, is.factor)))       # que todas las variables son factores
colSums(is.na(datos_ar))                          # un NA = el individuo no tiene ítem de esa variable
frec_niveles <- unlist(lapply(datos_ar, function(x) prop.table(table(x))))
round(sort(frec_niveles)[1:5], 3)                 # niveles menos frecuentes (el mínimo: positive_negative_ratio=<1, 3.8 %)

saveRDS(datos_ar, file.path("datos", "05_datos_reglas.rds"))

# Decisión sobre la variable `years_married`: se discretiza, pero NO entra en el análisis
# principal. En los divorciados mide la duración hasta el divorcio, es decir,
# depende del propio consecuente (produce sesgo). En el anexo del script se
# comprueba qué pasa si se incluye (también el análisis que hemos hecho en script de AR_eclat anterior.
datos_ar_sin <- select(datos_ar, -years_married)


# BASE TRANSACCIONAL Y EXPLORACIÓN--------------
ttr <- as(datos_ar_sin, "transactions")   # base principal (sin years_married)
N   <- length(ttr)                        # numero de individuos de train
N                                         #N=35999
summary(ttr)
table(size(ttr))                          # cada individuo tiene un ítem por variable (18)

# tasa de cada clase de var.respuesta = referencia del lift (lift máximo posible = 1 / prob.)
p_si <- mean(datos_ar$divorced == "Sí")
p_no <- 1 - p_si
round(c(p_si = p_si, lift_max_si = 1 / p_si, p_no = p_no, lift_max_no = 1 / p_no), 3)

frec_items <- sort(itemFrequency(ttr, type = "relative"), decreasing = TRUE)
head(frec_items, 10)               # los items más frecuentes
tail(frec_items, 10)               # los menos frecuentes
itemFrequencyPlot(ttr, topN = 30, cex.names = 0.6, main = "Los 30 ítems más frecuentes")


# ITEMSETS FRECUENTES
# utilizando el soporte 0.03 ~ frecuencia del ítem menos frecuente (0.038): así
# cualquier ítem puede aparecer en algún itemset. 
# pongo minlen = 2 porque los itemsets de un solo ítem ya están en frec_items.
itemsets <- eclat(ttr,
                  parameter = list(support = 0.03, minlen = 2, maxlen = 4),
                  control   = list(verbose = FALSE))
summary(itemsets)
inspect(head(sort(itemsets, by = "support"), 15))

itemsets_div <- subset(itemsets, subset = items %in% "divorced=Sí")
inspect(head(sort(itemsets_div, by = "support"), 10))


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

# Número de reglas según el soporte mínimo
tabla_soportes <- function(trans, lift_min,
                           soportes = c(0.005, 0.01, 0.02, 0.03, 0.05, 0.1)) {
    data.frame(
        soporte          = soportes,
        n_individuos_min = ceiling(soportes * length(trans)),
        n_reglas_si      = sapply(soportes, function(s) length(reglas_clase(trans, "divorced=Sí", s, lift_min))),
        n_reglas_no      = sapply(soportes, function(s) length(reglas_clase(trans, "divorced=No", s, lift_min)))
    )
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

# Anexo years_married
peso_ym <- function(r) mean(lhs(r) %pin% "years_married=")   # % de reglas que contienen years_married
sin_ym  <- function(r) r[!(lhs(r) %pin% "years_married=")]   # reglas que no la contienen


# SELECCIÓN DE PARÁMETROS-----------
## Lift mínimo (-> confianza mínima) -------------
# lift >= 1.3: el antecedente aumenta un 30 % la probabilidad de la clase
# respecto a la tasa base. Es el mismo criterio para "Sí" y "No" y es
# alcanzable por las dos clases (lift máximo: 2.17 para Sí y 1.85 para No).
# La confianza mínima se deduce de él:
LIFT_MIN <- 1.3
round(c(conf_min_si = LIFT_MIN * p_si, conf_min_no = LIFT_MIN * p_no), 3)   # 0.598 y 0.702

## Soporte mínimo -------------
# número de reglas (no redundantes, lift >= 1.3) según el soporte mínimo
tabla_soportes(ttr, LIFT_MIN)

SOPORTE <- 0.01

# REGLAS CON DIVORCED EN EL CONSECUENTE--------------
reglas_si <- reglas_clase(ttr, "divorced=Sí", SOPORTE, LIFT_MIN)
reglas_no <- reglas_clase(ttr, "divorced=No", SOPORTE, LIFT_MIN)

# numero de reglas (no redundantes). Muchas son variantes del mismo patrón,
# por eso no se interpretan una a una sino resumidas.
c(n_reglas_si = length(reglas_si), n_reglas_no = length(reglas_no))
summary(reglas_si)
summary(reglas_no)


# ESTABILIDAD DE LOS RESULTADOS -------------
## Frente a la muestra -------------
# Dividimos train en dos mitades al azar y repetimos el análisis en cada una:
# si las mejores reglas vuelven a salir en las dos mitades, no dependen de la muestra.
estabilidad_mitades(reglas_si, ttr, "divorced=Sí", SOPORTE, LIFT_MIN)   # % del top-20 que se repite
estabilidad_mitades(reglas_no, ttr, "divorced=No", SOPORTE, LIFT_MIN)

## Frente al soporte -------------
# Repetimos el análisis con la mitad (0.005) y el doble (0.02) del soporte y
# contamos cuántas veces aparece cada variable en el antecedente del top-30.
# Si las variables más frecuentes son las mismas, la conclusión no depende del
# soporte. 'individuos_regla_mas_debil': con 0.005 las mejores reglas se apoyan
# en menos individuos (más extremas).
comparar_soportes(ttr, "divorced=Sí", LIFT_MIN)
comparar_soportes(ttr, "divorced=No", LIFT_MIN)


# RESULTADOS: ANTECEDENTES IMPORTANTES-------------
# Dos preguntas distintas:
#  - FUERZA: cuánto aumenta la probabilidad de la clase -> lift
#  - ALCANCE: a cuántos individuos afecta -> soporte
# Las reglas de mayor lift suelen tener soporte bajo (perfiles concretos, a
# menudo con niveles minoritarios como contempt=alto) y las de mayor soporte,
# un lift más bajo. Por eso se miran las dos cosas por separado.

## Cada ítem por separado (un solo antecedente) -------------
# Un ítem es un antecedente importante si por sí solo tiene lift >= 1.3.
# Los ítems mayoritarios con lift cercano a 1 (p. ej. premarital_counseling=No,
# lift 1.06) aparecen en muchas reglas solo como "acompañantes": no son importantes.
items_si <- reglas_clase(ttr, "divorced=Sí", SOPORTE, lift_min = 1, maxlen = 2)
items_no <- reglas_clase(ttr, "divorced=No", SOPORTE, lift_min = 1, maxlen = 2)
knitr::kable(tabla_reglas(items_si, n = length(items_si)), caption = "Ítems asociados con el divorcio (lift >= 1)")
knitr::kable(tabla_reglas(items_no, n = length(items_no)), caption = "Ítems asociados con el no divorcio (lift >= 1)")

## Combinaciones más generales, que afectan a más individuos (top por soporte, con lift >= 1.5) -------------
# lift >= 1.5: entre el mínimo (1.3) y el máximo de las reglas (~1.95), para que
# sean generales pero con un aumento claro del riesgo
inspect(head(sort(subset(reglas_si, subset = lift >= 1.5), by = "support"), 10))
inspect(head(sort(subset(reglas_no, subset = lift >= 1.5), by = "support"), 10))

## Combinaciones más fuertes (top por lift): tablas para la memoria -------------
tabla_si <- tabla_reglas(reglas_si)
tabla_no <- tabla_reglas(reglas_no)
knitr::kable(tabla_si, caption = "Las 20 reglas con mayor lift: divorcio")
knitr::kable(tabla_no, caption = "Las 20 reglas con mayor lift: no divorcio")


# VISUALIZACIÓN -------------
# Con el consecuente fijo, confianza y lift son proporcionales: se colorea
# por el número de ítems de la regla, que sí aporta información nueva.
plot(reglas_si, measure = c("support", "lift"), shading = "order")
plot(reglas_si, method = "two-key plot")
plot(head(reglas_si, 30), method = "grouped")


# ANEXO: EFECTO DE INCLUIR years_married-------------
# Mismo análisis (mismo soporte y lift) pero con years_married, para
# justificar su exclusión.
ttr_con_ym    <- as(datos_ar, "transactions")
reglas_si_con <- reglas_clase(ttr_con_ym, "divorced=Sí", SOPORTE, LIFT_MIN)
reglas_no_con <- reglas_clase(ttr_con_ym, "divorced=No", SOPORTE, LIFT_MIN)
c(n_reglas_si_con = length(reglas_si_con), n_reglas_no_con = length(reglas_no_con))

# cuánto pesa la variable? (% de reglas que la contienen, en total y en el top-20)
round(c(si_todas = peso_ym(reglas_si_con), si_top20 = peso_ym(head(reglas_si_con, 20)),
        no_todas = peso_ym(reglas_no_con), no_top20 = peso_ym(head(reglas_no_con, 20))), 2)

# variables más presentes en el antecedente del top-30 si se incluye years_married
vars_lhs(head(reglas_si_con, 30))
vars_lhs(head(reglas_no_con, 30))

# comprobación: el soporte y la confianza de una regla no dependen de las
# variables que no están en ella, así que las reglas SIN years_married son
# exactamente las reglas del análisis completo que no la contienen. Lo que
# cambia es qué reglas llegan al top (antes las ocupaba years_married).
setequal(labels(sin_ym(reglas_si_con)), labels(reglas_si))  # TRUE
setequal(labels(sin_ym(reglas_no_con)), labels(reglas_no))  # TRUE


# GUARDAR
# CSV: solo las 50 mejores reglas (por lift) de cada clase, las que se interpretan
write(head(reglas_si, 50), file = file.path("datos", "reglas_divorcio_si.csv"), sep = ",")
write(head(reglas_no, 50), file = file.path("datos", "reglas_divorcio_no.csv"), sep = ",")
# RDS: todas las reglas finales (sin years_married), para que el análisis sea reproducible.
# Las reglas con years_married no se guardan: solo sirven para el anexo y se pueden recalcular.
saveRDS(list(reglas_si = reglas_si, reglas_no = reglas_no,
             parametros = c(soporte = SOPORTE, lift_min = LIFT_MIN)),
        file.path("datos", "05_reglas.rds"))

#compara reglas con base imputada y sin:
#round(c(si = mean(labels(imp$reglas_si) %in% labels(reglas_si_na)),
#        +         no = mean(labels(imp$reglas_no) %in% labels(reglas_no_na))), 2)
#si   no 
#0.87 0.93 