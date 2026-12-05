#  REGLAS DE ASOCIACIÓN

library(arules)
library(arulesViz)
library(tidyverse)

set.seed(2026)   # para el estudio de estabilidad por submuestras

# ---------------------------------------------------------------------
# 0. PREPARACIÓN DE LA BASE
# ---------------------------------------------------------------------
base <- readRDS(file.path("datos", "03_datos_outliers.rds"))

# Escalas 0-10 -> tres tramos de igual amplitud (rango 0-10)
tres <- function(x) cut(x, c(-Inf, 10/3, 20/3, Inf), labels = c("bajo", "medio", "alto"))
# Variables continuas -> terciles (mismo número de individuos por tramo)
terc <- function(x) discretize(x, method = "frequency", breaks = 3,
                               labels = c("bajo", "medio", "alto"))

datos_ar <- base %>%
    filter(conjunto == "train") %>%          # divorced es NA en test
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

# Comprobaciones
stopifnot(all(sapply(datos_ar, is.factor)))       # todas las variables son factores
colSums(is.na(datos_ar))                          # un NA = el individuo no tiene ítem de esa variable
frec_niveles <- unlist(lapply(datos_ar, function(x) prop.table(table(x))))
round(sort(frec_niveles)[1:5], 3)                 # niveles menos frecuentes (todos >= ~5 %)

saveRDS(datos_ar, file.path("datos", "05_datos_reglas.rds"))


# base transaccional y exploración--------
ttr <- as(datos_ar, "transactions")
N   <- length(ttr)                 # numero de individuos de train
N                                  #N=35999
summary(ttr)
table(size(ttr))                   # cada individuo tiene un ítem por variable

# tase de cada clase de var.respuesta = referencia del lift (lift máximo posible = 1 / prob.)
p_si <- mean(datos_ar$divorced == "Sí")
p_no <- 1 - p_si
round(c(p_si = p_si, lift_max_si = 1 / p_si, p_no = p_no, lift_max_no = 1 / p_no), 3)

frec_items <- sort(itemFrequency(ttr, type = "relative"), decreasing = TRUE)
head(frec_items, 10)               # los items más frecuentes
tail(frec_items, 10)               # los menos frecuentes
itemFrequencyPlot(ttr, topN = 30, cex.names = 0.6, main = "Los 30 ítems más frecuentes")


# Itemsets frecuentes aplicando ecalt -------------------
# utilizando el soporte 0.03 ~ frecuencia del ítem menos frecuente: así cualquier ítem
# puede aparecer en algún itemset. minlen = 2 porque los itemsets de un
# solo ítem ya están en frec_items.
itemsets <- eclat(ttr,
                  parameter = list(support = 0.03, minlen = 2, maxlen = 4),
                  control   = list(verbose = FALSE))
summary(itemsets)
inspect(head(sort(itemsets, by = "support"), 15))

itemsets_div <- subset(itemsets, subset = items %in% "divorced=Sí")
inspect(head(sort(itemsets_div, by = "support"), 10))


# Fuciones para las reglas con el divorcio en el consecuente-----------
# con el consecuente fijo (el objetivo: 'divorced'), lift = confianza / prob(clase): fijar una confianza
# mínima es fijar un lift mínimo. Por eso solo se elige LIFT_MIN y la
# confianza se deduce, es decir, conf_min = LIFT_MIN * prob(clase). Así el criterio es
# el mismo para "Sí" y "No" ("la regla aumenta el riesgo un 30 % sobre la
# tasa base, si lift =1.3") y ordenar por lift o por confianza da el mismo orden.
#
# utilizamos apriori() con 'appearance' para fijar el consecuente
# da las mismas reglas que eclat() + ruleInduction() + subset(rhs),
# aquí, la aplicamos para estudiar la estabilidad 

reglas_clase <- function(trans, clase, supp, lift_min, maxlen = 4) {
    p <- unname(itemFrequency(trans)[clase])
    r <- apriori(trans,
                 parameter  = list(supp = supp, conf = lift_min * p,
                                   minlen = 2, maxlen = maxlen),
                 appearance = list(rhs = clase, default = "lhs"),
                 control    = list(verbose = FALSE))
    r <- r[!is.redundant(r, measure = "confidence")]
    sort(r, by = "lift")
}

# Cobertura de un conjunto de reglas:
#  - cobertura: % de los individuos de la clase descritos por al menos una regla
#  - precision: % de la clase entre los individuos que cumple alguna regla
cobertura <- function(r, trans, clase) {
    if (length(r) == 0) return(c(cobertura = NA_real_, precision = NA_real_))
    cubierto <- Matrix::colSums(is.subset(lhs(r), trans)) > 0
    es_clase <- trans %in% clase
    c(cobertura = mean(cubierto[es_clase]),
      precision = mean(es_clase[cubierto]))
}

# Sensibilidad al soporte: numero de reglas, lift máximo, cobertura del top y
# solapamiento del top con el obtenido con el soporte de referencia.
tabla_soportes <- function(trans, clase,
                           soportes = c(0.005, 0.01, 0.02, 0.03, 0.05, 0.1),
                           lifts = c(1.2, 1.3, 1.5), top_n = 20, ref = 0.01) {
    reglas  <- map(soportes, ~ reglas_clase(trans, clase, .x, min(lifts)))
    top_ref <- labels(head(subset(reglas[[which(soportes == ref)]],
                                  subset = lift >= 1.3), top_n))
    map2_dfr(soportes, reglas, function(s, r) {
        q   <- quality(r)
        top <- head(subset(r, subset = lift >= 1.3), top_n)
        n_l <- setNames(as.list(sapply(lifts, function(l) sum(q$lift >= l))),
                        paste0("n_reglas_lift", lifts))
        as_tibble(c(
            list(soporte = s, n_individuos_min = ceiling(s * length(trans))),
            n_l,
            list(lift_max        = if (length(r)) max(q$lift) else NA_real_,
                 soporte_med_top = if (length(top)) median(quality(top)$support) else NA_real_,
                 cobertura_top   = unname(cobertura(top, trans, clase)["cobertura"]),
                 solape_top_ref  = length(intersect(labels(top), top_ref)) / top_n)
        ))
    })
}

# Estabilidad: % de B submuestras (frac de los datos) en que reaparece cada regla
estabilidad <- function(trans, clase, supp, lift_min, B = 20, frac = 0.5) {
    ref <- reglas_clase(trans, clase, supp, lift_min)
    if (length(ref) == 0) return(ref)
    n   <- length(trans)
    aparece <- map(seq_len(B), function(b) {
        sub <- trans[sample(n, floor(frac * n))]
        labels(ref) %in% labels(reglas_clase(sub, clase, supp, lift_min))
    })
    quality(ref)$estabilidad <- Reduce(`+`, aparece) / B
    ref
}

# Análisis completo para las dos clases
analisis_reglas <- function(trans, supp, lift_min, top_n = 20, B = 20) {
    res <- map(c(si = "divorced=Sí", no = "divorced=No"), function(clase) {
        r <- estabilidad(trans, clase, supp, lift_min, B = B)
        quality(r)$coverage <- interestMeasure(r, "coverage", transactions = trans)
        quality(r)$p_holm   <- p.adjust(interestMeasure(r, "fishersExactTest",
                                                        transactions = trans),
                                        method = "holm")
        # Reglas representativas: aparecen en >= 80 % de las submuestras y son significativas
        repr <- subset(r, subset = estabilidad >= 0.8 & p_holm < 0.05)
        list(todas = r,
             repr  = repr,
             cob   = cobertura(head(repr, top_n), trans, clase))
    })
    res
}

tabla_reglas <- function(r, n = 20) {
    DATAFRAME(head(r, n), separate = TRUE) %>%
        mutate(across(where(is.numeric), ~ round(.x, 3)))
}

# Variables que más aparecen en el antecedente de las mejores reglas
vars_lhs <- function(r) sort(table(sub("=.*", "", unlist(LIST(lhs(r))))), decreasing = TRUE)


# Selección de soporte y de confianza (lift) -------------
# vemos que years_married puede introducir sesgo entonces, miramos 
# tambien analisis con base sin years_married:
ttr_sin <- as(select(datos_ar, -years_married), "transactions")
bases   <- list(con_years = ttr, sin_years = ttr_sin)

grids <- map(bases, function(tr)
    bind_rows(Sí = tabla_soportes(tr, "divorced=Sí"),
              No = tabla_soportes(tr, "divorced=No"), .id = "clase"))
grids$con_years
grids$sin_years

# indicaciones para la tabla, nos sirve para elegir el soporte:
#  - n_individuos_min: evidencia mínima de cada regla (con 0.01 son cientos).
#  - Si al bajar el soporte el número de reglas se dispara pero el lift
#    máximo y la cobertura del top apenas cambian, bajar más no aporta
#    patrones nuevos: solo reglas con menos individuos.
#  - solape_top_ref: fracción del top-20 que coincide con el de soporte 0.01.
#    Si con 0.005 el top cambia mucho, es porque el ranking por lift premia
#    reglas de soporte muy bajo (más inestables) -> no conviene bajar.
#  - El ítem menos frecuente tiene ~5 % de soporte: con soporte >= 0.05 sus
#    combinaciones no podrían aparecer -> el soporte tiene que ser < 0.05.
# Valores elegidos (CONFIRMAR con la tabla):
SOPORTE  <- 0.01
LIFT_MIN <- 1.3     # +30 % de riesgo sobre la tasa base
round(c(conf_min_si = LIFT_MIN * p_si, conf_min_no = LIFT_MIN * p_no), 3)

# Comprobación: eclat + ruleInduction da exactamente las mismas reglas
its_si <- eclat(ttr, parameter = list(support = SOPORTE, minlen = 2, maxlen = 4),
                control = list(verbose = FALSE))
its_si <- subset(its_si, subset = items %in% "divorced=Sí")
r_ecl  <- ruleInduction(its_si, ttr, confidence = LIFT_MIN * p_si)
r_ecl  <- subset(r_ecl, subset = rhs %in% "divorced=Sí")
r_ecl  <- r_ecl[!is.redundant(r_ecl, measure = "confidence")]
setequal(labels(r_ecl), labels(reglas_clase(ttr, "divorced=Sí", SOPORTE, LIFT_MIN)))  # TRUE
rm(its_si, r_ecl)


# Reglas de divorcio: CON Y SIN years_married
res <- map(bases, analisis_reglas, supp = SOPORTE, lift_min = LIFT_MIN)

# numero de reglas, cuántas son representativas y cobertura del top-20
map_dfr(res, function(x) map_dfr(x, function(y)
    tibble(n_reglas = length(y$todas), n_repr = length(y$repr),
           cobertura_top20 = y$cob["cobertura"], precision_top20 = y$cob["precision"]),
    .id = "clase"), .id = "base")

# Distribución de la estabilidad: si muchas reglas tienen estabilidad baja,
# el resultado depende de la muestra (suele pasar cuando reglas con soporte cerca del mínimo)
summary(quality(res$con_years$si$todas)$estabilidad)
summary(quality(res$sin_years$si$todas)$estabilidad)

# Efecto de quitar years_married
# En los divorciados years_married es la duración hasta el divorcio, así que
# las reglas "years_married=<5 -> divorced=Sí" y "years_married=>20 ->
# divorced=No" son en parte mecánicas (cómo se mide la variable), no
# asociaciones explicativas.

# cuánto pesaba la variable?
peso_ym <- function(r) mean(lhs(r) %pin% "years_married=")
map_dfr(res$con_years, ~ tibble(todas = peso_ym(.x$todas),
                                top20 = peso_ym(head(.x$repr, 20))), .id = "clase")

# comprobación: el soporte y la confianza de una regla no dependen de las
# variables que no están en ella, así que las reglas SIN years_married son
# exactamente las reglas del análisis completo que no la contienen. Lo que
# cambia es qué reglas llegan al top (antes las ocupaba years_married).
sin_ym <- function(r) subset(r, subset = !(lhs %pin% "years_married="))
setequal(labels(sin_ym(res$con_years$si$todas)), labels(res$sin_years$si$todas))  # TRUE
setequal(labels(sin_ym(res$con_years$no$todas)), labels(res$sin_years$no$todas))  # TRUE

# variables más presentes en el antecedente del top-30, con y sin years_married
map(res, ~ list(si = vars_lhs(head(.x$si$repr, 30)), no = vars_lhs(head(.x$no$repr, 30))))


# resultado fianl (SIN years_married)
reglas_si <- res$sin_years$si$repr
reglas_no <- res$sin_years$no$repr

# Top por lift (reglas más "fuertes") ...
inspect(head(reglas_si, 10))
inspect(head(reglas_no, 10))
# ... y por soporte (reglas más generales, que afectan a más individuos)
inspect(head(sort(subset(reglas_si, subset = lift >= 1.5), by = "support"), 10))

# Ejemplo: reglas cuyo antecedente contiene un ítem concreto
inspect(head(subset(reglas_si, subset = lhs %in% "marriage_number=Tercer matrimonio"), 5))

tabla_si <- tabla_reglas(reglas_si)
tabla_no <- tabla_reglas(reglas_no)
knitr::kable(tabla_si, caption = "Las 20 reglas representativas con mayor lift: divorcio")
knitr::kable(tabla_no, caption = "Las 20 reglas representativas con mayor lift: no divorcio")


# reglas finales
# Con el consecuente fijo, confianza y lift son proporcionales: se colorea
# por estabilidad, que sí aporta información nueva.
plot(reglas_si, measure = c("support", "lift"), shading = "estabilidad")
plot(reglas_si, method = "two-key plot")
plot(head(reglas_si, 30), method = "grouped")


# guardar las reglas
write(reglas_si, file = file.path("datos", "reglas_divorcio_si.csv"), sep = ",")
write(reglas_no, file = file.path("datos", "reglas_divorcio_no.csv"), sep = ",")
saveRDS(list(final = list(reglas_si = reglas_si, reglas_no = reglas_no),
             con_years = res$con_years, grids = grids,
             parametros = c(soporte = SOPORTE, lift_min = LIFT_MIN)),
        file.path("datos", "05_reglas.rds"))
