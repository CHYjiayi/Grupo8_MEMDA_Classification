library(arules)
library(arulesViz)
library(tidyverse)


# la base de datos para la reglas de asociación--------------------
base <- readRDS(file.path("datos", "03_datos_outliers.rds"))

tres <- function(x) cut(x, c(-Inf, 10/3, 20/3, Inf), labels = c("bajo", "medio", "alto"))
terc <- function(x) discretize(x, method = "frequency", breaks = 3,
                               labels = c("bajo", "medio", "alto"))

row.names(base) <- base$ID #ponemos ID como rowname
datos_reglas <- base %>%
    filter(conjunto == "train") %>%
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

str(datos_reglas)                                 #confirma que todas son factores
sapply(datos_reglas, function(x) round(prop.table(table(x)), 2))  # comprobamos que niveles sin soporte muy bajo, por ejemplo, menor de 3%--> el minimo el tercero matrimonio con 5%

saveRDS(datos_reglas, file.path("datos", "05_datos_reglas.rds"))
rm(datos_reglas)
rm(base)


# la base solo train (divorced es NA en test), sin ID ni conjunto, sin las 3
# variables descartadas y con todas las numéricas discretizadas.
datos_ar <- readRDS(file.path("datos", "05_datos_reglas.rds"))
dim(datos_ar)
str(datos_ar)
#summary(datos_ar)

# la tasa base de divorcio: es la referencia del lift
(p_divorcio <- mean(datos_ar$divorced == "Sí"))

# tansformación en base transaccional -----------------
ttr <- as(datos_ar, "transactions")

ttr                       # numero de transacciones (individuos) e ítems (variable=nivel)
summary(ttr)
#inspect(ttr[1:3])

SIZE <- size(ttr)
table(SIZE)

#parte exploratoria----------------------------
# Soporte de los ítems
frequency_items <- itemFrequency(ttr, type = "relative")
frequency_items %>% sort(decreasing = TRUE) %>% head(10)
frequency_items %>% sort() %>% head(10)        # los menos frecuentes (todos > 3 %)
itemFrequencyPlot(ttr, topN = 30, cex.names = 0.6, main = "frecuancia de 30 items más frecuentes")
itemFrequencyPlot(ttr, support = 0.3, cex.names = 0.6, main ="ítems con soporte ≥ 0.30")

# ITEMSETS FRECUENTES (ECLAT) --------------------------
itemsets <- eclat(ttr,
                  parameter = list(support = 0.05, minlen  = 1, maxlen  = 4),
                  control = list(verbose = FALSE))
summary(itemsets)

top_20_itemsets <- sort(itemsets, by = "support", decreasing = TRUE)[1:20]
inspect(top_20_itemsets)
inspect(sort(itemsets[size(itemsets) > 1], decreasing = TRUE)[1:20])

# Itemsets que contienen el divorcio
itemsets_divorcio <- arules::subset(itemsets, subset = items %in% "divorced=Sí")
inspect(sort(itemsets_divorcio[size(itemsets_divorcio) > 1], by = "support")[1:10])


# REGLAS GENERALES ENTRE TODAS LAS VARIABLES ---------------------
# como Eclat no genera reglas: se obtienen de los itemsets con ruleInduction().
# El soporte se fija en eclat() y la confianza en ruleInduction().
itemsets_010 <- eclat(ttr, 
                      parameter = list(support = 0.10, minlen = 2, maxlen = 4),
                      control = list(verbose = FALSE))
rules <- ruleInduction(itemsets_010, ttr, confidence = 0.8)
rules
summary(rules)

inspect(sort(x = rules, decreasing = TRUE, by = "confidence")[1:5])
inspect(sort(x = rules, decreasing = TRUE, by = "lift")[1:5])

# Reglas redundantes
reglas_Noredund <- rules[!is.redundant(x = rules, measure = "confidence")]
reglas_Noredund
inspect(sort(reglas_Noredund, by = "lift")[1:10])


# REGLAS CON EL DIVORCIO EN EL CONSECUENTE ------------
# (sobre el lift: máximo 1/0.46 ≈ 2.17; exigimos lift >= 1.3)
# Itemsets con soporte >= 0.01 (al menos ~360 individuos)
itemsets_001 <- eclat(ttr, 
                      parameter = list(support = 0.01, minlen = 2, maxlen = 4),
                      control = list(verbose = FALSE))
length(itemsets_001)

# Solo los itemsets que contienen el divorcio: el resto no puede dar reglas
# con divorced en el consecuente, y así ruleInduction() va mucho más rápido
itemsets_si <- arules::subset(itemsets_001, subset = items %in% "divorced=Sí")
itemsets_no <- arules::subset(itemsets_001, subset = items %in% "divorced=No")

reglas_si <- ruleInduction(itemsets_si, ttr, confidence = 0.6)
reglas_si <- subset(reglas_si, subset = rhs %in% "divorced=Sí")   # consecuente = divorcio
reglas_si
summary(reglas_si)

# Quitamos redundantes y nos quedamos con lift >= 1.3
reglas_si <- reglas_si[!is.redundant(reglas_si, measure = "confidence")]
reglas_si <- subset(reglas_si, subset = lift >= 1.3)
reglas_si <- sort(reglas_si, by = "lift")
length(reglas_si)
inspect(reglas_si[1:10])

# NO divorcio (lift máximo ~ 1/0.54 = 1.85; con lift >= 1.3, confianza >= 0.70)
reglas_no <- ruleInduction(itemsets_no, ttr, confidence = 0.7)
reglas_no <- subset(reglas_no, subset = rhs %in% "divorced=No")
reglas_no <- reglas_no[!is.redundant(reglas_no, measure = "confidence")]
reglas_no <- sort(subset(reglas_no, subset = lift >= 1.3), by = "lift")
length(reglas_no)
inspect(reglas_no[1:10])

# Reglas cuyo antecedente contiene un ítem concreto
filtrado_reglas <- subset(reglas_si, subset = lhs %in% "marriage_number=Tercer matrimonio")
inspect(sort(filtrado_reglas, by = "lift")[1:5])

# ¿Qué variables aparecen más en el antecedente de las mejores reglas?
vars_lhs <- function(r) sort(table(sub("=.*", "", unlist(LIST(lhs(r))))), decreasing = TRUE)
vars_lhs(head(reglas_si, 30))
vars_lhs(head(reglas_no, 30))


# TABLA DE LAS MEJORES REGLAS -------------------------------
tabla_si <- DATAFRAME(head(reglas_si, 20), separate = TRUE)
tabla_no <- DATAFRAME(head(reglas_no, 20), separate = TRUE)
tabla_si[, c("support", "confidence", "lift")] <- round(tabla_si[, c("support", "confidence", "lift")], 3)
tabla_no[, c("support", "confidence", "lift")] <- round(tabla_no[, c("support", "confidence", "lift")], 3)
knitr::kable(tabla_si, caption = "Las 20 reglas con mayor lift para el divorcio")
knitr::kable(tabla_no, caption = "Las 20 reglas con mayor lift para el no divorcio")
# years_married = >20 domina las reglas del no divorcio en parte por cómo se mide 
#(en los divorciados es la duración hasta el divorcio), no solo porque proteja.


# VISUALIZACIÓN ---------------------------------------------
# los gráficos de detalle se hacen con las mejores reglas
plot(reglas_si, measure = c("support", "lift"), shading = "confidence")
plot(reglas_si, method = "two-key plot")
plot(head(reglas_si, 30), method = "grouped")


# GUARDAR LAS REGLAS ----------------------------------------
write(reglas_si, file = file.path("datos", "reglas_divorcio_si.csv"), sep = ",")
write(reglas_no, file = file.path("datos", "reglas_divorcio_no.csv"), sep = ",")
saveRDS(list(reglas_si = reglas_si, reglas_no = reglas_no),
        file.path("datos", "05_reglas.rds"))
