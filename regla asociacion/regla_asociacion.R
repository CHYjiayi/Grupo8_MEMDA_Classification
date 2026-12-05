library(arules)
library(arulesViz)
library(tidyverse)


# la base de datos para la reglas de asociación--------------------
base <- readRDS(file.path("datos", "03_datos_outliers.rds"))

tres <- function(x) cut(x, c(-Inf, 10/3, 20/3, Inf), labels = c("bajo", "medio", "alto"))
terc <- function(x) discretize(x, method = "frequency", breaks = 3,
                               labels = c("bajo", "medio", "alto"))

row.names(base) <- base[,2] #ponemos ID como rowname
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

set.seed(123)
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

ttr                       # nº de transacciones (individuos) e ítems (variable=nivel)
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

# ITEMSETS FRECUENTES--------------------------
itemsets <- apriori(data = ttr,
                    parameter = list(support = 0.05,
                                     minlen  = 1,
                                     maxlen  = 4,
                                     target  = "frequent itemset"),
                    control = list(verbose = FALSE))
summary(itemsets)

top_20_itemsets <- sort(itemsets, by = "support", decreasing = TRUE)[1:20]
inspect(top_20_itemsets)
inspect(sort(itemsets[size(itemsets) > 1], decreasing = TRUE)[1:20])

# Itemsets que contienen el divorcio
itemsets_divorcio <- arules::subset(itemsets, subset = items %in% "divorced=Sí")
inspect(sort(itemsets_divorcio[size(itemsets_divorcio) > 1], by = "support")[1:10])


# REGLAS GENERALES ENTRE TODAS LAS VARIABLES---------------------
# Probamos varias combinaciones de soporte y confianza,
# y miramos cuántas reglas salen con cada una.
rules <- apriori(ttr, parameter = list(support = 0.05, confidence = 0.8, maxlen = 4, minlen = 2),
                 control = list(verbose = FALSE))
rules
rules <- apriori(ttr, parameter = list(support = 0.10, confidence = 0.8, maxlen = 4, minlen = 2),
                 control = list(verbose = FALSE))
rules
summary(rules)

inspect(sort(x = rules, decreasing = TRUE, by = "confidence")[1:5])
inspect(sort(x = rules, decreasing = TRUE, by = "lift")[1:5])

# Reglas redundantes: una regla es redundante si una más
# general (con menos ítems en el antecedente) tiene igual o más confianza
reglas_Noredund <- rules[!is.redundant(x = rules, measure = "confidence")]
reglas_Noredund
inspect(sort(reglas_Noredund, by = "lift")[1:10])

# REGLAS CON EL DIVORCIO EN EL CONSECUENTE------------
# nuestro objetivo principal: ¿qué perfiles se asocian al divorcio?
#
# Sobre el lift: lift = confianza / P(consecuente).
#  - P(divorced=Sí) ≈ 0.46, así que el lift máximo posible es 1/0.46 ≈ 2.17
#    (confianza del 100 %).
#  - criterio: lift = 1: el perfil no cambia la tasa de divorcio (existe independencia).
#  - Exigimos lift >= 1.3: la tasa de divorcio del perfil es al menos un
#    30 % superior a la media (confianza >= 0.6).
#  - CAMBIO: la confianza de clase (0.8) exigiría lift >= 1.74; es un valor
#    demasiado alto aquí y dejaría fuera reglas relevantes.
#
# Soporte 0.01 = al menos ~360 individuos en cada regla (n ≈ 36.000).

reglas_si <- apriori(ttr,
                     parameter  = list(support = 0.01, confidence = 0.6, minlen = 1, maxlen = 4),
                     appearance = list(rhs = "divorced=Sí", default = "lhs"),
                     control    = list(verbose = FALSE))
reglas_si
summary(reglas_si)

# Quitamos redundantes y nos quedamos con lift >= 1.3
reglas_si <- reglas_si[!is.redundant(reglas_si, measure = "confidence")]
reglas_si <- subset(reglas_si, subset = lift >= 1.3)
reglas_si <- sort(reglas_si, by = "lift")
length(reglas_si)
inspect(reglas_si[1:10])

# Lo mismo para el NO divorcio. P(divorced=No) ≈ 0.54: lift máximo ≈ 1.85=1/0.54.
# Con lift >= 1.3 la confianza necesaria es >= 0.70.
reglas_no <- apriori(ttr,
                     parameter  = list(support = 0.01, confidence = 0.7, minlen = 1, maxlen = 4),
                     appearance = list(rhs = "divorced=No", default = "lhs"),
                     control    = list(verbose = FALSE))
reglas_no <- reglas_no[!is.redundant(reglas_no, measure = "confidence")]
reglas_no <- sort(subset(reglas_no, subset = lift >= 1.3), by = "lift")
length(reglas_no)
inspect(reglas_no[1:10])

# reglas cuyo antecedente contiene un ítem concreto
filtrado_reglas <- subset(reglas_si, subset = lhs %in% "marriage_number=Tercer matrimonio")
inspect(sort(filtrado_reglas, by = "lift")[1:5])

# ¿Qué variables aparecen más en el antecedente de las mejores reglas?
vars_lhs <- function(r) sort(table(sub("=.*", "", unlist(LIST(lhs(r))))), decreasing = TRUE)
vars_lhs(head(reglas_si, 30))
vars_lhs(head(reglas_no, 30))


# VISUALIZACIÓN ------------------
# con muchas reglas los gráficos no se leen; usamos las mejores.
top_si <- head(reglas_si, 50)

plot(reglas_si, measure = c("support", "lift"), shading = "confidence")
plot(reglas_si, method = "two-key plot")
plot(top_si, method = "grouped")


