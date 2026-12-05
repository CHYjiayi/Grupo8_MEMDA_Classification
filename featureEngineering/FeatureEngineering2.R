# Preprocesado (III): ingeniería de variables ---------------------------------
# Tres partes, como en las diapositivas de clase:
#  - transformación: unidades y escalas, log y Box-Cox, codificación de las
#    categóricas, forma funcional de las numéricas, discretización
#    (coerciones) y estandarización / normalización;
#  - extracción: variables nuevas a partir de las que ya hay (agregados,
#    indicadores sintéticos, cocientes e indicadores binarios) e interacciones;
#  - selección: preselección (varianza, correlaciones, combinaciones
#    lineales), criterio lógico, reducción de la dimensión (PCA, MCA, FAMD),
#    filtros y métodos embebidos.
# Orden: 1) preselección, como diagnóstico; 2) transformación; 3) extracción;
# 4) selección. La selección va al final porque los métodos embebidos (step,
# LASSO) suponen que cada variable entra con la forma adecuada: con la forma
# equivocada, una variable útil puede parecer irrelevante.
#
# Criterio de decisión: como en los apuntes, el script no programa ninguna
# validación cruzada. Todo se calcula con train:
#  - modelos anidados (una versión es un caso particular de la otra): test de
#    razón de verosimilitudes (LRT);
#  - para elegir entre varias opciones: AIC de la regresión logística (el BIC
#    se muestra como referencia). El AIC estima el error de predicción en datos
#    nuevos: equivale asintóticamente a una validación cruzada leave-one-out
#    (Stone, 1977), así que es el criterio coherente con un objetivo
#    predictivo sin programar validación cruzada. Penaliza cada parámetro con
#    2, una cantidad fija que no depende de n: solo acepta una complicación si
#    su mejora del ajuste supera el coste de sobreajuste. El BIC (penalización
#    log(n) = 10.5) busca el modelo "verdadero", no el que mejor predice.
# Algunos métodos embebidos (4.4) llevan su propia validación cruzada
# interna para elegir su parámetro, como cuando se usan en clase: cv.glmnet
# (lambda del LASSO), rpart (poda del árbol) y gbm (número de árboles). El
# random forest mide la importancia con las filas que cada árbol no usó
# (out-of-bag). En ningún otro sitio se usa validación cruzada.
# La capacidad predictiva fuera de muestra (AUC) se evaluará en la fase de
# modelización, al ajustar los hiperparámetros.
#
# Selección: filtros y métodos embebidos. Los wrappers (apartado 5.2.2 de los
# apuntes) no se aplican: buscan el mejor subconjunto reentrenando y evaluando
# el modelo para muchas combinaciones de variables, lo que es muy costoso
# (los propios apuntes lo señalan) y exige evaluar fuera de muestra.
#
# Métodos que no son de los apuntes (se citan):
#  - coeficiente xi: Chatterjee (2021), "A new coefficient of correlation",
#    JASA 116(536);
#  - GAM con selección: Marra y Wood (2011), "Practical variable selection for
#    generalized additive models", CSDA 55(7);
#  - Boruta y variables sombra: Kursa y Rudnicki (2010), JSS 36(11);
#  - AIC y validación cruzada: Stone (1977), "An asymptotic equivalence of
#    choice of model by cross-validation and Akaike's criterion", JRSS B 39(1).
#
# Entrada: datos/03_datos_outliers.rds (Outliers.R). Outliers.R no modifica
# las observaciones (ninguna se elimina ni se corrige): tiene los mismos datos
# que la base imputada de Preprocesado.R.
#
# Salida: una base por tipo de modelo, todas sin escalar (la estandarización
# se hace en la modelización, dentro de cada fold)
#  - datos/04_feature_lineal.rds      logística, LASSO/ridge, LDA, SVM lineal, redes
#  - datos/04_feature_arboles.rds     CART, random forest, boosting
#  - datos/04_feature_distancias.rds  kNN, SVM radial, naive Bayes
#  - datos/04_feature_completa.rds    todas las columnas
#  - datos/04_info_feature.rds        parámetros y decisiones
#  - datos/04_info_feature.xlsx       las mismas tablas en Excel
#
# Paquetes nuevos (pROC y glmnet ya se instalaron en Preprocesado.R):
# install.packages(c("caret", "corrplot", "XICOR", "vcd", "car", "fastDummies",
#                    "psych", "mgcv", "rpart", "randomForest", "gbm",
#                    "FactoMineR", "factoextra", "patchwork",
#                    "writexl", "FSinR", "Boruta"))
# FSinR (ejemplo de los apuntes) y Boruta solo se usan en
# apartados concretos; si no están instalados, esos apartados no se ejecutan.
#
# Los comentarios "Resultado:" son de la ejecución del 07/11/2026 con
# datos/03_datos_outliers.rds (criterio AIC, corte de la bisagra estimado,
# variables sombra y Box-Cox en la base de distancias).
#
# Los cálculos lentos se guardan en la carpeta "cache_feature", en una
# subcarpeta con la huella de la base imputada: si se rehace Preprocesado.R,
# la huella cambia y todo se recalcula. Se puede borrar.

# 0. Librerías, datos y funciones comunes --------------------------------------
library(dplyr)
library(tidyr)
library(ggplot2)
library(patchwork)
library(caret)
library(corrplot)
library(XICOR)
library(vcd)
library(pROC)
library(splines)

## 0.1 Datos
# Base tras el análisis de outliers (Outliers.R). La base de EDA.R solo se usa
# para saber qué valores de n_children eran NA (apartado 3.3).
base     <- readRDS(file.path("datos", "03_datos_outliers.rds"))
base_eda <- readRDS(file.path("datos", "01_datos_eda.rds"))

# Huella (8 caracteres) de un objeto, como en Preprocesado.R
huella <- function(x) {
  f <- tempfile(); writeBin(serialize(x, NULL, version = 3), f)
  h <- unname(tools::md5sum(f)); unlink(f)
  substr(h, 1, 8)
}
# Guarda en disco el resultado de un cálculo lento; si ya existe, lo carga.
# Carpeta propia para cada versión de la base imputada.
dir_cache <- file.path("cache_feature", huella(base))
en_cache <- function(nombre, expr) {
  f <- file.path(dir_cache, paste0(nombre, ".rds"))
  if (file.exists(f)) return(readRDS(f))
  dir.create(dir_cache, recursive = TRUE, showWarnings = FALSE)
  res <- expr
  if (!is.null(res)) saveRDS(res, f)
  res
}

var_resp    <- "divorced"
var_id      <- "ID"
predictoras <- setdiff(names(base), c("conjunto", var_id, var_resp))
var_num     <- predictoras[sapply(base[predictoras], is.numeric)]
var_cat     <- predictoras[sapply(base[predictoras], is.factor)]
var_ord     <- c("marriage_number", "education_level", "religious_attendance")
var_bin     <- setdiff(var_cat, var_ord)
dinamica    <- c("criticism", "contempt", "defensiveness", "stonewalling",
                 "repair_attempt_success", "positive_negative_ratio",
                 "conflict_frequency_weekly", "shared_activities_weekly")

es_tr <- base$conjunto == "train"
y     <- base[[var_resp]][es_tr]

stopifnot(nrow(base) == 45000, sum(es_tr) == 35999, !anyNA(base[predictoras]),
          all(y %in% 0:1), all(is.na(base[[var_resp]][!es_tr])),
          identical(base[[var_id]], base_eda[[var_id]]),
          all(sapply(base[var_bin], function(x) levels(x)[1] == "No")))
c(numericas = length(var_num), binarias = length(var_bin), ordinales = length(var_ord))

## 0.2 Codificación numérica de las categóricas
# Binarias: 1 = "Sí", 0 = "No". Ordinales: 1, 2, 3... en el orden de niveles
# fijado en EDA.R (de menos a más). Es la codificación que se usa en todo el
# script; en 2.3 se comprueba que el entero no pierde información frente a las
# dummies.
cod <- base[predictoras]
for (v in var_bin) cod[[v]] <- as.integer(base[[v]] != "No")
for (v in var_ord) cod[[v]] <- as.integer(base[[v]])
lapply(base[var_ord], levels)

## 0.3 Funciones comunes
# Logística sin el aviso de probabilidades 0 o 1 (aparece con los tramos de
# muchos años casados, donde casi nadie se divorcia; no es un problema)
sin_aviso_01 <- function(expr) withCallingHandlers(expr,
  warning = function(w) if (grepl("fitted probabilities numerically", conditionMessage(w)))
    invokeRestart("muffleWarning"))
# Logística binaria. Si el ajuste no converge, avisa y apunta la fórmula en
# no_converge (se revisa en 5.5)
no_converge <- character(0)
glm_bin <- function(formula, data) {
  m <- sin_aviso_01(glm(formula, family = binomial, data = data))
  if (!m$converged) {
    warning("La logística no converge: ", deparse1(formula))
    no_converge <<- c(no_converge, deparse1(formula))
  }
  m
}
# Logística (train) con todas las columnas de X
logit <- function(X) glm_bin(divorced ~ ., data = cbind(as.data.frame(X), divorced = y))

# Compara varias logísticas ajustadas con train: nº de parámetros, AIC, BIC y
# diferencia de cada uno con la de referencia (negativa = mejor que ella)
criterios <- function(modelos, ref = names(modelos)[1]) {
  d <- data.frame(opcion     = names(modelos),
                  parametros = sapply(modelos, function(m) attr(logLik(m), "df")),
                  AIC        = sapply(modelos, AIC),
                  BIC        = sapply(modelos, BIC),
                  row.names = NULL)
  d$dif_AIC <- d$AIC - d$AIC[d$opcion == ref]
  d$dif_BIC <- d$BIC - d$BIC[d$opcion == ref]
  d
}
# LRT entre dos logísticas anidadas (p del modelo grande frente al pequeño)
p_lrt <- function(pequeno, grande) anova(pequeno, grande, test = "LRT")$`Pr(>Chi)`[2]

# AUC de una puntuación sobre train (solo como medida de filtro, de una
# variable sola; no se usa para comparar modelos)
roc_de <- function(p) roc(y, p, levels = c(0, 1), direction = "<", quiet = TRUE)
auc_de <- function(p) as.numeric(auc(roc_de(p)))

redondear <- function(d) d %>% mutate(across(where(is.numeric), ~ signif(.x, 4)))

# Media de una variable por intervalos de otra (n grupos del mismo tamaño)
medias_por_tramo <- function(x, yv, n = 20) {
  g <- ntile(x, n)
  data.frame(x = as.vector(tapply(x, g, mean)), y = as.vector(tapply(yv, g, mean)))
}


# 1. Preselección de variables (diagnóstico) ------------------------------------
# Apartado 5.1 de los apuntes y diapositiva de resumen: varianza,
# correlaciones (también no lineales), tablas de contingencia, combinaciones
# lineales y matriz de covarianzas. Parte de esto ya se miró en EDA.R; aquí el
# objetivo es decidir si alguna variable sobra antes de modelizar.

## 1.1 Varianza nula o casi nula
# nearZeroVar marca una variable cuando su valor más frecuente es más de 19
# veces más común que el segundo (freqRatio > 95/5) y además tiene menos de un
# 10 % de valores distintos (percentUnique < 10).
nzv <- nearZeroVar(cod, saveMetrics = TRUE)
nzv[order(-nzv$freqRatio), ]

# Categóricas: % de cada nivel. Un nivel cercano al 100 % haría la variable
# casi constante; niveles muy pequeños se podrían agrupar ("otros").
lapply(base[var_cat], function(x) round(100 * prop.table(table(x)), 1))
# Resultado: ninguna variable con varianza nula ni casi nula; el freqRatio
# más alto es el de contempt (5.5, por su acumulación de ceros). En las
# categóricas el nivel menos frecuente es "Tercer matrimonio" (5.2 %), así
# que no hace falta agrupar niveles.

## 1.2 Correlaciones lineales y monótonas entre numéricas
cor_p <- cor(cod[var_num])                         # Pearson: relación lineal
cor_s <- cor(cod[var_num], method = "spearman")    # Spearman: relación monótona
corrplot(cor_p, method = "circle", type = "upper", tl.col = "black", tl.cex = 0.7,
         title = "Correlación de Pearson entre numéricas", mar = c(0, 0, 2, 0))

# Cada par una sola vez, en formato largo
en_pares <- function(m, nombre) {
  i <- which(upper.tri(m), arr.ind = TRUE)
  setNames(data.frame(rownames(m)[i[, 1]], colnames(m)[i[, 2]], m[i]),
           c("var1", "var2", nombre))
}
pares_num <- en_pares(cor_p, "pearson") %>%
  left_join(en_pares(cor_s, "spearman"), by = c("var1", "var2")) %>%
  arrange(desc(abs(spearman)))
head(pares_num, 8) %>% redondear()

# Variables a eliminar por correlación alta (|r| > 0.9), como en los apuntes
findCorrelation(cor_p, cutoff = 0.9, names = TRUE)
# Resultado: correlaciones bajas. La mayor es ingresos - estrés financiero
# (r = -0.40, Spearman -0.43); las demás no pasan de |r| = 0.24 y casi todas
# son entre variables de dinámica de pareja. Pearson y Spearman casi
# coinciden y findCorrelation no marca ninguna variable.

## 1.3 Relaciones no lineales entre numéricas: coeficiente xi de Chatterjee
# xi(x, y) vale 0 si x e y son independientes y 1 si y es una función de x,
# sea lineal o no (el "nuevo coeficiente de correlación" de clase). No es
# simétrico: se calcula en los dos sentidos y se toma el mayor.
# Referencia: si la relación fuera la de una normal bivariante con correlación
# r, xi valdría 3/pi * asin((1 + r^2) / 2) - 1/2 (Chatterjee, 2021), mucho
# menos que r (con r = 0.43, xi = 0.10). Un xi claramente mayor que ese valor
# indica una relación no lineal. r se obtiene de Spearman,
# r = 2 sin(pi * rho / 6), para que no dependa de la escala de las variables.
xi_si_lineal <- function(rho_s) {
  r <- 2 * sin(pi * rho_s / 6)
  3 / pi * asin((1 + r^2) / 2) - 1 / 2
}
xi_num <- en_cache("xi_num", {
  set.seed(123)   # xicor rompe al azar los empates de x
  m <- matrix(NA, length(var_num), length(var_num), dimnames = list(var_num, var_num))
  for (a in var_num) for (b in var_num) if (a != b) m[a, b] <- xicor(cod[[a]], cod[[b]])
  m
})
pares_num <- pares_num %>%
  mutate(xi_12 = xi_num[cbind(var1, var2)],      # var2 como función de var1
         xi_21 = xi_num[cbind(var2, var1)],      # var1 como función de var2
         xi = pmax(xi_12, xi_21),
         xi_si_lineal = xi_si_lineal(spearman),
         exceso = xi - xi_si_lineal) %>%
  arrange(desc(xi))
head(pares_num, 8) %>% redondear()
summary(pares_num$exceso)

# Los 4 pares con el xi más alto: media de una variable por intervalos de la otra
top_pares <- head(pares_num, 4)
bind_rows(lapply(seq_len(nrow(top_pares)), function(i) {
  a <- top_pares$var1[i]; b <- top_pares$var2[i]
  if (top_pares$xi_21[i] > top_pares$xi_12[i]) { tmp <- a; a <- b; b <- tmp }
  medias_por_tramo(cod[[a]], cod[[b]]) %>% mutate(par = paste(b, "según", a))
})) %>%
  ggplot(aes(x, y)) +
  geom_point(colour = "steelblue") +
  geom_smooth(method = "lm", formula = y ~ x, se = FALSE, colour = "grey40", linewidth = 0.6) +
  facet_wrap(~ par, scales = "free") +
  labs(title = "Pares de numéricas con el xi más alto",
       subtitle = "Media de la segunda variable en 20 intervalos de la primera; la recta es el ajuste lineal",
       x = NULL, y = NULL) +
  theme_minimal()
# Resultado: el xi más alto es el de ingresos - estrés financiero (0.11) y en
# todos los pares xi queda muy cerca de lo esperado si la relación fuera
# lineal (exceso máximo 0.008). En los gráficos las medias siguen la recta.
# No hay relaciones no lineales entre las predictoras.

## 1.4 Categóricas: tablas de contingencia, chi-cuadrado y V de Cramér
# Para cada par: tabla de contingencia, contraste chi-cuadrado de
# independencia y V de Cramér (0 = sin asociación, 1 = asociación perfecta).
# Con 45 000 filas cualquier asociación mínima sale significativa, así que se
# mira sobre todo V. Umbrales de Cohen (tablas 2 x k): 0.1 pequeña, 0.3 media,
# 0.5 grande.
asoc_cat <- bind_rows(lapply(combn(var_cat, 2, simplify = FALSE), function(p) {
  a <- assocstats(table(base[[p[1]]], base[[p[2]]]))
  data.frame(var1 = p[1], var2 = p[2],
             chi2 = a$chisq_tests["Pearson", "X^2"], gl = a$chisq_tests["Pearson", "df"],
             p_valor = a$chisq_tests["Pearson", "P(> X^2)"], V = a$cramer)
})) %>% arrange(desc(V))
asoc_cat %>% redondear()

# Tabla de contingencia del par más asociado (% por fila)
round(100 * prop.table(table(base[[asoc_cat$var1[1]]], base[[asoc_cat$var2[1]]]), 1), 1)

# Ordinales (punto 5 del script de clase): Spearman y Kendall entre ellas.
# Kendall con una muestra de 10 000 filas, porque su cálculo crece con n^2.
cor(cod[var_ord], method = "spearman")
set.seed(123)
cor(cod[sample(nrow(cod), 10000), var_ord], method = "kendall")

# Numérica - categórica: eta^2 = proporción de la varianza de la numérica que
# explican los niveles de la categórica (R^2 de un ANOVA de un factor)
eta2 <- sapply(var_cat, function(cc) sapply(var_num, function(nn)
  summary(lm(cod[[nn]] ~ base[[cc]]))$r.squared))
as.data.frame(as.table(eta2)) %>%
  rename(numerica = Var1, categorica = Var2, eta2 = Freq) %>%
  arrange(desc(eta2)) %>% head(6) %>% redondear()
# Resultado: entre categóricas, V < 0.05 en todos los pares; el más asociado
# es education_level - premarital_counseling (V = 0.04: el asesoramiento pasa
# del 22 % al 28 % al subir los estudios). Entre ordinales, Spearman y Kendall
# son ~0. Entre numéricas y categóricas solo destacan age_at_marriage -
# marriage_number (eta^2 = 0.36) y household_income_usd - education_level
# (0.09).

## 1.5 Mapa de asociación entre las 21 predictoras
# Cada celda con la medida de su tipo de par, todas entre 0 y 1: |Spearman|
# entre numéricas, eta (raíz de eta^2) entre numérica y categórica y V de
# Cramér entre categóricas.
asoc <- matrix(NA, length(predictoras), length(predictoras),
               dimnames = list(predictoras, predictoras))
asoc[var_num, var_num] <- abs(cor_s)
asoc[var_num, var_cat] <- sqrt(eta2)
asoc[var_cat, var_num] <- t(sqrt(eta2))
for (i in seq_len(nrow(asoc_cat)))
  asoc[asoc_cat$var1[i], asoc_cat$var2[i]] <- asoc[asoc_cat$var2[i], asoc_cat$var1[i]] <- asoc_cat$V[i]
diag(asoc) <- NA
as.data.frame(as.table(asoc)) %>%
  ggplot(aes(Var1, Var2, fill = Freq)) +
  geom_tile(colour = "white") +
  geom_text(aes(label = ifelse(is.na(Freq) | Freq < 0.1, "", sprintf("%.2f", Freq))), size = 2.3) +
  scale_fill_gradient(low = "white", high = "steelblue", limits = c(0, 1), na.value = "grey90") +
  labs(title = "Asociación entre predictoras",
       subtitle = "|Spearman| (num-num), eta (num-cat), V de Cramér (cat-cat); valores >= 0.1",
       x = NULL, y = NULL, fill = NULL) +
  theme_minimal() + theme(axis.text.x = element_text(angle = 45, hjust = 1))
# Resultado: el mapa es casi blanco. Las predictoras son prácticamente
# independientes entre sí, salvo los pares vistos en 1.2 y 1.4.

## 1.6 Combinaciones lineales y matriz de covarianzas
# findLinearCombos busca columnas que sean combinación lineal exacta de otras
# (descomposición QR). No necesita la respuesta.
findLinearCombos(as.matrix(cod))

# Matriz de correlaciones (covarianzas de las variables estandarizadas): un
# determinante cercano a 0 o un índice de condición > 30 indicarían
# multicolinealidad.
R <- cor(cod)
c(determinante = det(R), indice_condicion = sqrt(kappa(R, exact = TRUE)))

# GVIF de una logística con todas las predictoras (train), con las categóricas
# como factor. Para comparar variables con distintos grados de libertad se usa
# GVIF^(1/(2 gl)), con umbral sqrt(5) = 2.24.
mod_todas <- glm_bin(divorced ~ ., data = cbind(base[es_tr, predictoras], divorced = y))
car::vif(mod_todas)
# Resultado: no hay combinaciones lineales; determinante 0.26 e índice de
# condición 2.4; GVIF^(1/(2 gl)) <= 1.29 (el máximo, age_at_marriage, por su
# relación con marriage_number). No hay multicolinealidad ni variables
# redundantes.

## 1.7 Relación de cada predictora con la respuesta (train)
### a) Numéricas
# - AUC univariante orientada, max(AUC, 1 - AUC); sentido "+" = más divorcio
#   al aumentar la variable
# - correlación punto-biserial (Pearson con divorced) y Spearman
# - xi(x -> divorced): capta también relaciones no monótonas
# - test de Wilcoxon: ¿distinta distribución en divorciados y no divorciados?
# - linealidad en el logit: LRT de la logística con x lineal frente a un spline
#   natural de 4 grados de libertad (p pequeño = no es lineal en el logit)
rel_num <- en_cache("rel_num", {
  set.seed(123)
  bind_rows(lapply(var_num, function(v) {
    x  <- cod[[v]][es_tr]
    a  <- auc_de(x)   # AUC de x como predictor; < 0.5 si la relación es inversa
    m1 <- glm_bin(y ~ x, data = data.frame(x, y))
    m2 <- glm_bin(y ~ ns(x, df = 4), data = data.frame(x, y))
    data.frame(variable = v, auc = max(a, 1 - a), sentido = ifelse(a >= 0.5, "+", "-"),
               pearson = cor(x, y), spearman = cor(x, y, method = "spearman"),
               xi = xicor(x, y), p_wilcoxon = wilcox.test(x ~ y)$p.value,
               p_no_lineal = anova(m1, m2, test = "LRT")$`Pr(>Chi)`[2])
  }))
}) %>% arrange(desc(auc))
rel_num %>% redondear()

# Logit del % de divorcio por intervalos de cada numérica (20 grupos del
# mismo tamaño). Una relación lineal en el logit se vería como una recta.
bind_rows(lapply(var_num, function(v)
  medias_por_tramo(cod[[v]][es_tr], y) %>% mutate(variable = v))) %>%
  mutate(logit = qlogis(pmin(pmax(y, 0.005), 0.995))) %>%
  ggplot(aes(x, logit)) +
  geom_point(colour = "steelblue", size = 1) +
  geom_smooth(method = "loess", formula = y ~ x, se = FALSE, colour = "grey40", linewidth = 0.6) +
  facet_wrap(~ variable, scales = "free_x", ncol = 4) +
  labs(title = "Logit del % de divorcio por intervalos de cada numérica (train)",
       x = NULL, y = "logit(% divorcio)") +
  theme_minimal()

### b) Categóricas: % de divorcio por nivel, chi-cuadrado y V de Cramér
tablas_resp <- lapply(setNames(var_cat, var_cat), function(v) {
  t <- table(base[[v]][es_tr], y)
  cbind(t, pct_divorcio = round(100 * t[, "1"] / rowSums(t), 1))
})
tablas_resp
rel_cat <- bind_rows(lapply(var_cat, function(v) {
  a <- assocstats(table(base[[v]][es_tr], y))
  data.frame(variable = v, V = a$cramer, p_chi2 = a$chisq_tests["Pearson", "P(> X^2)"])
})) %>% arrange(desc(V))
rel_cat %>% redondear()
# Resultado: las más relacionadas son years_married (AUC 0.70; menos divorcio
# con más años), contempt (0.69), positive_negative_ratio (0.66),
# repair_attempt_success (0.66) y criticism (0.64). Por sí solas,
# age_at_marriage, age_gap_years y n_children apenas se relacionan
# (AUC <= 0.52), y both_employed, cohabited_before y religious_attendance nada
# (V < 0.01, p > 0.35). Entre las categóricas destacan education_level
# (V = 0.19; del 62 % de divorcio sin secundaria al 31 % con posgrado) y
# marriage_number (V = 0.16; 42 / 55 / 72 %). No son lineales en el logit
# years_married, positive_negative_ratio, household_income_usd y
# age_at_marriage (p < 1e-17); en contempt, defensiveness y
# shared_activities_weekly la curvatura es significativa pero pequeña (en el
# gráfico se ven casi rectas).

## 1.8 Edad al casarse y número de matrimonio
# En el EDA la edad tenía una relación en U con el divorcio. Aquí se separa
# por número de matrimonio, porque quien se casa mayor suele ir por el segundo
# o el tercero (eta^2 = 0.35 en 1.4) y esos matrimonios se divorcian más.
cortes_edad <- c(0, 19, 24, 29, 35, 45, Inf)
tramo_edad  <- cut(cod$age_at_marriage[es_tr], cortes_edad)
edad_matr <- bind_rows(
  data.frame(edad = tramo_edad, matrimonio = as.character(base$marriage_number[es_tr]), divorced = y),
  data.frame(edad = tramo_edad, matrimonio = "Todos", divorced = y)) %>%
  group_by(matrimonio, edad) %>%
  summarise(n = n(), pct = 100 * mean(divorced), .groups = "drop")
edad_matr %>% select(-n) %>% pivot_wider(names_from = matrimonio, values_from = pct) %>% redondear()

ggplot(edad_matr, aes(edad, pct, colour = matrimonio, group = matrimonio)) +
  geom_line() + geom_point(aes(size = n)) +
  scale_size_area(max_size = 5) +
  labs(title = "% de divorcio por edad al casarse, según el número de matrimonio",
       subtitle = "El tamaño del punto es el número de casos", x = "Edad al casarse",
       y = "% divorcio", colour = NULL, size = "Casos") +
  theme_minimal()

# Coeficiente de la edad en la logística sin y con el número de matrimonio
d18 <- data.frame(divorced = y, edad = cod$age_at_marriage[es_tr],
                  matrimonio = base$marriage_number[es_tr])
rbind(sin_matrimonio = coef(summary(glm_bin(divorced ~ edad, d18)))["edad", ],
      con_matrimonio = coef(summary(glm_bin(divorced ~ edad + matrimonio, d18)))["edad", ])
# Resultado: dentro de cada número de matrimonio el divorcio baja con la
# edad: en el primero, del 55 % con 19 años o menos al 23 % con más de 45; en
# el segundo, del 69 % al 51 %; en el tercero, del 82 % al 68-72 %. La U del
# conjunto (55 %, 40 % entre 30 y 35, 55 % con más de 45) aparece porque a
# partir de los 30 años pesan cada vez más los segundos y terceros
# matrimonios, que se divorcian más (paradoja de Simpson). El coeficiente de
# la edad pasa de -0.004 sin el número de matrimonio a -0.042 con él: la edad
# sí importa, pero solo se ve teniendo en cuenta el número de matrimonio.


# 2. Transformación de variables ------------------------------------------------
# Diapositiva de transformación: 1) razones de limpieza (unidades comparables),
# 2) coerciones con pérdida de información (discretizar, categorizar,
# recategorizar) y 3) cuestiones técnicas (estandarizar, normalizar, log,
# Box-Cox, codificación), que dependen del modelo que se vaya a usar.

## 2.1 Unidades y escalas
asimetria <- function(x) mean((x - mean(x))^3) / sd(x)^3
data.frame(variable  = var_num,
           min       = sapply(cod[var_num], min),
           max       = sapply(cod[var_num], max),
           media     = sapply(cod[var_num], mean),
           sd        = sapply(cod[var_num], sd),
           distintos = sapply(cod[var_num], function(x) length(unique(x))),
           asimetria = sapply(cod[var_num], asimetria), row.names = NULL) %>% redondear()
# Resultado: ingresos en USD (de 9 000 a 600 000), escalas de 0 a 10 con un
# decimal, recuentos semanales, edades en años enteros y años casados con un
# decimal. Cada magnitud tiene una sola unidad, así que no hay nada que
# homogeneizar. Las más asimétricas son los ingresos (2.0), el ratio (2.0) y
# los años casados (1.6).

## 2.2 Asimetría: logaritmo y Box-Cox
# Box-Cox busca la potencia lambda que deja la variable lo más simétrica
# posible (lambda = 0 equivale al log). Solo para variables estrictamente
# positivas y con lambda estimado en train. Se estima con la variable
# dividida por su media (lambda no cambia al cambiar la escala, y así la
# optimización converge también con los ingresos, que van en cientos de miles).
positivas <- var_num[sapply(cod[var_num], function(x) all(x > 0))]
boxcox <- bind_rows(lapply(positivas, function(v) {
  x  <- cod[[v]]
  pt <- car::powerTransform(x[es_tr] / mean(x[es_tr]))
  s  <- summary(pt)$result
  data.frame(variable = v, lambda = unname(pt$lambda),
             ic_inf = s[1, "Wald Lwr Bnd"], ic_sup = s[1, "Wald Upr Bnd"],
             asim_original = asimetria(x), asim_log = asimetria(log(x)),
             asim_boxcox = asimetria(car::bcPower(x, pt$lambda)))
}))
boxcox %>% redondear()

# ¿Qué versión es lineal en el logit? p del LRT lineal frente a spline
# (p grande = la relación es lineal en el logit)
p_lineal <- function(x) {
  d  <- data.frame(x, y)
  m1 <- glm_bin(y ~ x, d)
  m2 <- glm_bin(y ~ ns(x, df = 4), d)
  anova(m1, m2, test = "LRT")$`Pr(>Chi)`[2]
}
bind_rows(lapply(c("household_income_usd", "positive_negative_ratio", "years_married"), function(v) {
  x <- cod[[v]][es_tr]
  data.frame(variable = v, original = p_lineal(x), log = p_lineal(log(x)),
             boxcox = p_lineal(car::bcPower(x, boxcox$lambda[boxcox$variable == v])))
})) %>% redondear()

# Logit del % de divorcio en escala original y en log
bind_rows(lapply(c("household_income_usd", "positive_negative_ratio"), function(v) {
  x <- cod[[v]][es_tr]
  bind_rows(medias_por_tramo(x, y) %>% mutate(escala = "original"),
            medias_por_tramo(log(x), y) %>% mutate(escala = "log")) %>%
    mutate(variable = v)
})) %>%
  mutate(logit = qlogis(y), escala = factor(escala, c("original", "log"))) %>%
  ggplot(aes(x, logit)) +
  geom_point(colour = "steelblue") +
  geom_smooth(method = "lm", formula = y ~ x, se = FALSE, colour = "grey40", linewidth = 0.6) +
  facet_wrap(variable ~ escala, scales = "free_x") +
  labs(title = "Ingresos y ratio: logit del % de divorcio en escala original y en log",
       subtitle = "La recta es el ajuste lineal", x = NULL, y = "logit(% divorcio)") +
  theme_minimal()
# Resultado: lambda de Box-Cox casi 0 en ingresos (0.01) y ratio (0.03), así
# que basta el log: las deja simétricas y lineales en el logit (p = 0.25 y
# 0.93, frente a p < 1e-30 en la escala original). En years_married
# lambda = 0.20 la deja simétrica, pero ninguna versión es lineal en el logit
# (p < 1e-17 en las tres): su forma se busca en 2.4.

# Base de la logística a partir de aquí: binarias 0/1, ordinales enteras y
# log en ingresos y ratio
X_log <- cod %>% mutate(household_income_usd    = log(household_income_usd),
                        positive_negative_ratio = log(positive_negative_ratio))

## 2.3 Codificación de las categóricas
# Ordinales: un entero por nivel supone que subir un nivel cambia el logit
# siempre lo mismo (1 parámetro); las dummies dejan libre el efecto de cada
# nivel (k - 1 parámetros). Los modelos están anidados: LRT y diferencia de
# AIC y BIC (dummies - entero; negativa = mejor con dummies), con el resto de
# variables en el modelo. Se usan dummies si bajan el AIC.
mod_entero <- logit(X_log[es_tr, ])
tab_ordinales <- bind_rows(lapply(var_ord, function(v) {
  X2 <- X_log[es_tr, ]; X2[[v]] <- factor(X2[[v]])
  mod_dummies <- logit(X2)
  data.frame(variable = v, gl_extra = nlevels(X2[[v]]) - 2,
             p_lrt   = p_lrt(mod_entero, mod_dummies),
             dif_AIC = AIC(mod_dummies) - AIC(mod_entero),
             dif_BIC = BIC(mod_dummies) - BIC(mod_entero))
}))
tab_ordinales %>% redondear()
ord_dummies <- tab_ordinales$variable[tab_ordinales$dif_AIC < 0]
ord_dummies       # ordinales que entran como dummies (vacío = todas como entero)
# A partir de aquí, en la logística (X_log y modelos lineales de 4.4) esas
# ordinales entran como factor (dummies); el resto, como entero. cod_lin es
# cod con ese cambio.
cod_lin <- cod
for (v in ord_dummies) {
  cod_lin[[v]] <- factor(cod[[v]])
  X_log[[v]]   <- factor(X_log[[v]])
}

# One-hot (dummies): una columna 0/1 por nivel. Si el modelo tiene constante
# se quita un nivel (el de referencia); con todos los niveles, las columnas de
# cada variable suman 1 y son combinación lineal de la constante. Dos formas
# de hacerlo: dummy_cols de fastDummies (diapositiva de extracción) y
# dummyVars de caret (apuntes). El paquete dummies de la diapositiva ya no
# está en CRAN.
dum_fd <- fastDummies::dummy_cols(base[var_cat], remove_first_dummy = TRUE,
                                  remove_selected_columns = TRUE)
dum_cv <- predict(dummyVars(~ ., data = base[var_cat], fullRank = TRUE), newdata = base[var_cat])
c(fastDummies = ncol(dum_fd), dummyVars = ncol(dum_cv))
all.equal(unname(as.matrix(dum_fd) * 1), unname(dum_cv * 1))
head(dum_cv, 3)

# Con todos los niveles y la constante, findLinearCombos detecta el problema
dum_todas <- predict(dummyVars(~ ., data = base[var_cat]), newdata = base[var_cat])
colnames(dum_todas)[findLinearCombos(cbind(constante = 1, dum_todas))$remove - 1]
# Resultado: con el AIC entran como dummies marriage_number (AIC -2.6, LRT
# p = 0.03) y religious_attendance (AIC -4.3, p = 0.02): el efecto de cada
# nivel no es del todo regular. En education_level las dummies no mejoran el
# ajuste (p = 0.85, AIC +5.2): el % de divorcio baja de forma regular con los
# estudios y se queda como entero. Con el BIC ninguna entraría (+5.9, +30.7 y
# +12.7). fastDummies y dummyVars dan las mismas 13 columnas; con todos los
# niveles y la constante, findLinearCombos quita una columna de cada variable.

## 2.4 Forma funcional de years_married y age_at_marriage
# Son las dos numéricas con relación claramente no lineal (1.7). Se prueban
# varias representaciones dentro de la logística completa y se comparan con
# AIC y BIC:
#  - lineal; log (años);
#  - bisagra (años): dos rectas que se unen en un corte c, con columnas
#    min(x, c) y max(x - c, 0); cada coeficiente es la pendiente de un tramo;
#  - bisagra plana (años): solo max(x - c, 0), es decir, riesgo constante
#    hasta c años y una pendiente después (1 parámetro).
#    El corte c no se fija a ojo: se prueban los cortes de 2 a 10 años y se
#    elige el de menor AIC (en el EDA el divorcio se mantenía en ~63 % los
#    primeros 5 años y luego caía). Como el corte se estima con los datos,
#    cuenta como un parámetro más al comparar la bisagra con las demás formas
#    (AIC + 2);
#  - cuadrática (edad): x y (x - media)^2;
#  - spline natural con 4 grados de libertad (nudos en cuantiles de train);
#  - tramos: los cortes del EDA y, en la edad, también tramos de 10 años.
# Primero se eligen los años (con la edad como spline) y después la edad (con
# los años ya elegidos). Se elige la forma con menor AIC.

# Cada forma es una función que devuelve las columnas para cualquier x, con
# los parámetros fijados en train
bisagra <- function(x, corte) {
  m <- cbind(pmin(x, corte), pmax(x - corte, 0))
  colnames(m) <- paste0(c("_hasta", "_desde"), corte)
  m
}
media_edad <- mean(cod$age_at_marriage[es_tr])
cuadratica <- function(x) {
  m <- cbind(x, (x - media_edad)^2)
  colnames(m) <- c("", "_cuadrado")
  m
}
spline_tr  <- function(v, df = 4) {
  b <- ns(cod[[v]][es_tr], df = df)
  function(x) { m <- predict(b, x); matrix(m, nrow = nrow(m)) }
}
tramos_de <- function(cortes) function(x) {
  f <- cut(x, cortes)
  model.matrix(~ f)[, -1, drop = FALSE]
}
cortes_years   <- c(0, 2, 5, 10, 15, 20, 30, Inf)
cortes_edad_10 <- c(0, 19, 29, 39, 49, Inf)      # tramos de 10 años

# Columnas de la logística con una forma para los años y otra para la edad
X_con_formas <- function(f_years, f_edad, filas = es_tr) {
  otras <- X_log[filas, setdiff(predictoras, c("years_married", "age_at_marriage"))]
  ya <- f_years(cod$years_married[filas])
  colnames(ya) <- paste0("years_", seq_len(ncol(ya)))
  if (is.null(f_edad)) return(cbind(otras, ya))
  ed <- f_edad(cod$age_at_marriage[filas])
  colnames(ed) <- paste0("edad_", seq_len(ncol(ed)))
  cbind(otras, ya, ed)
}

### a) Corte de la bisagra
# Bisagra completa y plana con cada corte de 2 a 10 años (edad como spline).
cortes_bisagra <- 2:10
tab_cortes <- bind_rows(lapply(cortes_bisagra, function(k) {
  m2 <- logit(X_con_formas(function(x) bisagra(x, k), spline_tr("age_at_marriage")))
  m1 <- logit(X_con_formas(function(x) bisagra(x, k)[, 2, drop = FALSE], spline_tr("age_at_marriage")))
  data.frame(corte = k, AIC_bisagra = AIC(m2), AIC_plana = AIC(m1))
}))
tab_cortes %>% mutate(across(-corte, ~ .x - min(c(tab_cortes$AIC_bisagra, tab_cortes$AIC_plana)))) %>%
  redondear()     # diferencia con el mejor AIC (0 = el mejor)
corte_opt <- tab_cortes$corte[which.min(pmin(tab_cortes$AIC_bisagra, tab_cortes$AIC_plana))]
corte_opt
tab_cortes %>%
  pivot_longer(-corte, names_to = "forma", values_to = "AIC") %>%
  ggplot(aes(corte, AIC, colour = forma)) + geom_line() + geom_point() +
  geom_vline(xintercept = corte_opt, linetype = "dashed") +
  scale_x_continuous(breaks = cortes_bisagra) +
  labs(title = "Bisagra de years_married: AIC según el corte", x = "Corte (años)",
       y = "AIC", colour = NULL) +
  theme_minimal()
# Resultado: el mejor corte es 4 años con la bisagra completa (dos
# pendientes). Diferencia de AIC con el mejor: bisagra con corte 3, 5 y 6,
# +7.6, +3.0 y +7.8; con 2 o de 8 en adelante, más de +19. La bisagra plana
# solo se acerca con corte 5 (+1.5); con corte 4 queda en +9.9.

formas_years <- list(lineal        = function(x) cbind(x),
                     log           = function(x) cbind(log(x)),
                     bisagra       = function(x) bisagra(x, corte_opt),
                     bisagra_plana = function(x) bisagra(x, corte_opt)[, 2, drop = FALSE],
                     spline        = spline_tr("years_married"),
                     tramos        = tramos_de(cortes_years))
formas_edad  <- list(lineal         = function(x) cbind(x),
                     cuadratica     = cuadratica,
                     spline         = spline_tr("age_at_marriage"),
                     tramos_eda     = tramos_de(cortes_edad),
                     tramos_10anios = tramos_de(cortes_edad_10))

### b) Años casados
# AIC_ajustado = AIC + 2 en las bisagras, porque su corte se ha estimado
mod_years <- lapply(formas_years, function(f) logit(X_con_formas(f, formas_edad$spline)))
tab_years <- criterios(mod_years, ref = "lineal") %>%
  mutate(AIC_ajustado = AIC + 2 * grepl("^bisagra", opcion),
         dif_AIC_ajustado = AIC_ajustado - AIC_ajustado[opcion == "lineal"])
tab_years %>% redondear()
forma_years <- tab_years$opcion[which.min(tab_years$AIC_ajustado)]
forma_years

### c) Edad al casarse (y el modelo sin la edad, para ver cuánto aporta)
mod_edad <- c(lapply(formas_edad, function(f) logit(X_con_formas(formas_years[[forma_years]], f))),
              list(sin_edad = logit(X_con_formas(formas_years[[forma_years]], NULL))))
tab_edad <- criterios(mod_edad, ref = "lineal")
tab_edad %>% redondear()
con_edad   <- tab_edad[tab_edad$opcion != "sin_edad", ]
forma_edad <- con_edad$opcion[which.min(con_edad$AIC)]
forma_edad
# ¿Aporta la edad? LRT del modelo sin edad frente al modelo con la forma elegida
p_lrt(mod_edad$sin_edad, mod_edad[[forma_edad]])

### d) Efecto de cada forma en el logit
# Logística con todo train; se dibuja la contribución de los años (o de la
# edad) al logit según la forma, centrada en su media.
efecto <- function(formas, var, prefijo, fija) {
  rejilla <- seq(min(cod[[var]]), max(cod[[var]]), length.out = 200)
  bind_rows(lapply(names(formas), function(nm) {
    X <- if (var == "years_married") X_con_formas(formas[[nm]], fija) else X_con_formas(fija, formas[[nm]])
    m <- logit(X)
    b <- coef(m)[grep(paste0("^", prefijo), names(coef(m)))]
    data.frame(forma = nm, x = rejilla,
               efecto = as.vector(formas[[nm]](rejilla) %*% b) -
                 mean(as.vector(formas[[nm]](cod[[var]][es_tr]) %*% b)))
  }))
}
(efecto(formas_years, "years_married", "years_", formas_edad[[forma_edad]]) %>%
    ggplot(aes(x, efecto, colour = forma)) + geom_line() +
    labs(title = "Años casados", x = "Años", y = "Efecto en el logit", colour = NULL) +
    theme_minimal()) +
  (efecto(formas_edad, "age_at_marriage", "edad_", formas_years[[forma_years]]) %>%
     ggplot(aes(x, efecto, colour = forma)) + geom_line() +
     labs(title = "Edad al casarse", x = "Edad", y = "Efecto en el logit", colour = NULL) +
     theme_minimal())
# Resultado: años casados (AIC respecto a la lineal): bisagra con corte 4
# -75.3 (-73.3 sumando 2 por el corte estimado), spline -72.4, bisagra plana
# -65.4 (-63.4), tramos +92.5 y log +912. Se elige la bisagra: el riesgo sube
# un poco los 4 primeros años y después baja de forma lineal. Edad: spline
# -141.9, cuadrática -107.9, tramos del EDA -76.7, tramos de 10 años +49.2.
# Se elige el spline (4 parámetros), con 34 puntos de AIC menos que la
# cuadrática. Quitar la edad sube el AIC 784 puntos respecto al spline (LRT
# p < 1e-170): aunque sola casi no se relaciona con el divorcio, en el modelo
# aporta mucho (1.8). En los gráficos, para los años todas las formas menos el
# log dan un efecto parecido: casi plano (con una pequeña subida) los primeros
# 4 años y después baja. En la edad, con el resto de variables en el modelo,
# el riesgo baja hasta los 45-50 años; a partir de ahí el spline y la
# cuadrática vuelven a subir y los tramos se quedan planos: hay pocos casos
# con esas edades y esa subida no es fiable.

# Logística de referencia para el resto del script: forma elegida en años y edad
X_ref   <- X_con_formas(formas_years[[forma_years]], formas_edad[[forma_edad]])
mod_ref <- logit(X_ref)

## 2.5 Coerciones: discretizar, categorizar y recategorizar
# La diapositiva las llama coerciones con pérdida de información. Esa
# pérdida se mide con el AIC (y el BIC) de la logística, y con LRT cuando los
# modelos están anidados. Se aplicarían solo si bajan el AIC.

### a) Discretizar todas las numéricas (cortes en los deciles o quintiles de train)
discretizar <- function(x, k) {
  cortes <- unique(quantile(x[es_tr], probs = seq(0, 1, length.out = k + 1)))
  cut(x, cortes, include.lowest = TRUE)
}
X_disc <- function(k) {
  d <- cod
  for (v in var_num) d[[v]] <- discretizar(cod[[v]], k)
  d[es_tr, ]
}
criterios(list("continuas (2.4)" = mod_ref,
               "deciles"         = logit(X_disc(10)),
               "quintiles"       = logit(X_disc(5)))) %>% redondear()

### b) Categorizar: financial_stress en bajo / medio / alto (tercios de la escala)
estres_cat <- cut(cod$financial_stress, c(-Inf, 10/3, 20/3, Inf), labels = c("bajo", "medio", "alto"))
round(100 * prop.table(table(estres_cat[es_tr])), 1)
X_estres <- X_ref
X_estres$financial_stress <- estres_cat[es_tr]
criterios(list(continua = mod_ref, categorizada = logit(X_estres))) %>% redondear()

### c) Recategorizar: juntar niveles de las ordinales
# Cada variable con un parámetro por nivel (dummies) frente a la versión con
# niveles juntados. Los modelos están anidados: LRT y diferencia de AIC y BIC
# (juntados - dummies; negativa = juntar es mejor).
juntar <- list(
  marriage_number      = c("primero", "segundo o más", "segundo o más"),
  education_level      = c("hasta secundaria", "hasta secundaria", "universitarios incompletos",
                           "universitarios", "universitarios"),
  religious_attendance = c("nunca", "alguna vez", "alguna vez", "alguna vez"))
bind_rows(lapply(names(juntar), function(v) {
  X_dum <- X_ref; X_dum[[v]] <- factor(cod[[v]][es_tr])
  X_jun <- X_ref; X_jun[[v]] <- factor(juntar[[v]][cod[[v]][es_tr]])
  m_dum <- logit(X_dum)
  m_jun <- logit(X_jun)
  data.frame(variable = v, niveles = nlevels(X_dum[[v]]), juntados = nlevels(X_jun[[v]]),
             p_lrt = p_lrt(m_jun, m_dum), dif_AIC = AIC(m_jun) - AIC(m_dum),
             dif_BIC = BIC(m_jun) - BIC(m_dum))
})) %>% redondear()
# Resultado: discretizar todas las numéricas sube mucho el AIC (deciles
# +342, quintiles +883; el BIC +1097 y +1163): se pierde información y se
# gastan muchos parámetros. Categorizar el estrés en tres niveles sube el AIC
# 32 puntos. Juntar niveles empeora en marriage_number (+220) y en
# education_level (+93), y también en religious_attendance (+4.4; con el BIC
# sería mejor, -12.6). Las coerciones no se aplican.

## 2.6 Estandarización y normalización
# z = (x - media) / sd: media 0 y sd 1. Para modelos con penalización (LASSO,
# ridge) o que usan distancias o gradientes (SVM, redes neuronales).
# min-max = (x - min) / (max - min): todo entre 0 y 1, como las binarias. Para
# kNN. Los árboles no las necesitan: solo usan el orden de los valores.
# Media, sd, mínimo y máximo de train; se aplican igual a test.
# Las bases de 5 se guardan SIN escalar: en la modelización hay validación
# cruzada, y la media y la sd se tienen que calcular con la parte de
# entrenamiento de cada fold (en caret, preProcess = c("center", "scale")
# dentro de train()). Si se escalaran aquí con todo train, cada fold usaría
# también las filas que valida. Estas funciones se usan solo dentro del
# script: índice de dinámica (3.2), comparación z / min-max y pesos del kNN
# (5.3).
escalar_z <- function(X) {
  X <- as.matrix(X)
  m <- colMeans(X[es_tr, , drop = FALSE])
  s <- apply(X[es_tr, , drop = FALSE], 2, sd)
  list(X = sweep(sweep(X, 2, m), 2, s, "/"), media = m, sd = s)
}
escalar_01 <- function(X) {
  X  <- as.matrix(X)
  mn <- apply(X[es_tr, , drop = FALSE], 2, min)
  mx <- apply(X[es_tr, , drop = FALSE], 2, max)
  list(X = sweep(sweep(X, 2, mn), 2, mx - mn, "/"), min = mn, max = mx)
}
ejemplo <- X_log[c("household_income_usd", "financial_stress", "years_married")]
summary(escalar_z(ejemplo)$X)
summary(escalar_01(ejemplo)$X)


# 3. Extracción: variables nuevas -------------------------------------------------
# Diapositiva de extracción: agregados (sumas de variables), indicadores
# sintéticos (puntuación global de una escala, cocientes) e indicadores
# binarios (1 si se cumple una combinación de valores). No hay fechas que
# descomponer y no se pueden añadir fuentes externas (regla 8 de la
# competición): todo sale de las variables de la base. Se crean para train y
# test.

## 3.1 Agregados
nuevas <- data.frame(
  # "cuatro jinetes" de Gottman: crítica, desprecio, actitud defensiva y evasión (0-40)
  jinetes       = cod$criticism + cod$contempt + cod$defensiveness + cod$stonewalling,
  # interacciones de la semana: conflictos + actividades compartidas
  interacciones = cod$conflict_frequency_weekly + cod$shared_activities_weekly,
  # edad al final del matrimonio observado (al divorciarse o al observarlo)
  edad_final    = cod$age_at_marriage + cod$years_married)

## 3.2 Indicadores sintéticos
### a) Índice global de la relación
# Media de las 8 variables de dinámica estandarizadas (media y sd de train),
# con el signo cambiado en las protectoras (reparación, ratio en log y
# actividades), para que más alto = peor relación. Es la forma clásica de
# puntuar una escala psicométrica.
z_din  <- escalar_z(X_log[dinamica])     # media y sd de train (se guardan en 5.6)
Z_din  <- z_din$X
signo  <- ifelse(dinamica %in% c("repair_attempt_success", "positive_negative_ratio",
                                 "shared_activities_weekly"), -1, 1)
Z_din_or <- sweep(Z_din, 2, signo, "*")
nuevas$indice_conflicto <- rowMeans(Z_din_or)

# Fiabilidad de la escala: alfa de Cronbach (train). Suele pedirse > 0.7.
alfa_8 <- suppressMessages(psych::alpha(as.data.frame(Z_din_or[es_tr, ]), check.keys = FALSE))
alfa_4 <- suppressMessages(psych::alpha(as.data.frame(Z_din_or[es_tr, 1:4]), check.keys = FALSE))
c(alfa_8_variables = alfa_8$total$raw_alpha, r_media_8 = alfa_8$total$average_r,
  alfa_jinetes = alfa_4$total$raw_alpha, r_media_jinetes = alfa_4$total$average_r)

### b) Primera componente principal de las 8 variables (PCA con train)
# Es el índice anterior pero con un peso distinto para cada variable.
pca_din    <- prcomp(Z_din[es_tr, ])
cargas_pc1 <- pca_din$rotation[, 1] * sign(pca_din$rotation["contempt", 1])  # más alto = más desprecio
nuevas$pc1_dinamica <- as.vector(Z_din %*% cargas_pc1)
round(cargas_pc1, 2)
round(100 * pca_din$sdev^2 / sum(pca_din$sdev^2), 1)    # % de varianza de cada componente
cor(nuevas$indice_conflicto, nuevas$pc1_dinamica)

### c) Cocientes ("proporciones en vez de números absolutos", como el
### parámetro de Lund o la capacidad de ahorro de las diapositivas)
nuevas <- nuevas %>% mutate(
  conflictos_por_actividad = cod$conflict_frequency_weekly / (cod$shared_activities_weekly + 1),
  log_ingresos_persona     = log(cod$household_income_usd / (2 + cod$n_children)),
  hijos_por_anio           = cod$n_children / cod$years_married,
  prop_vida_casado         = cod$years_married / (cod$age_at_marriage + cod$years_married))
# Resultado: alfa de Cronbach 0.66 con las 8 variables y 0.48 con los cuatro
# jinetes (correlación media entre ítems 0.20 y 0.19): fiabilidad baja, porque
# las variables están poco correlacionadas entre sí (1.2). La PC1 recoge el
# 29.7 % de la varianza (las demás, ~10 % cada una), con cargas parecidas en
# las 8 (entre 0.31 y 0.41 en valor absoluto) y el signo esperado; su
# correlación con el índice es 0.999.

## 3.3 Indicadores binarios (combinaciones de valores)
cuantil_tr <- function(v, p) quantile(cod[[v]][es_tr], p)
nuevas <- nuevas %>% mutate(
  # hijo antes del matrimonio pero 0 hijos (incoherencia vista en el EDA)
  hijo_previo_sin_hijos    = as.integer(cod$child_before_marriage == 1 & cod$n_children == 0),
  casado_joven             = as.integer(cod$age_at_marriage < 20),
  # proporción 5:1 de interacciones positivas / negativas (Gottman)
  ratio_5                  = as.integer(cod$positive_negative_ratio >= 5),
  primeros_5_anios         = as.integer(cod$years_married <= 5),
  # desprecio alto (cuartil superior) y reparación baja (cuartil inferior)
  desprecio_sin_reparacion = as.integer(cod$contempt > cuantil_tr("contempt", 0.75) &
                                        cod$repair_attempt_success < cuantil_tr("repair_attempt_success", 0.25)))
bin_nuevas <- c("hijo_previo_sin_hijos", "casado_joven", "ratio_5", "primeros_5_anios",
                "desprecio_sin_reparacion")
bind_rows(lapply(bin_nuevas, function(v) {
  x <- nuevas[[v]][es_tr]
  data.frame(variable = v, n = sum(x), pct = 100 * mean(x),
             pct_divorcio_si = 100 * mean(y[x == 1]), pct_divorcio_no = 100 * mean(y[x == 0]))
})) %>% redondear()

# El indicador de hijo previo sin hijos depende de la imputación de
# n_children: entre quienes tuvieron un hijo antes de casarse, % con 0 hijos
# según si n_children estaba observado o se imputó.
hijo_antes <- cod$child_before_marriage == 1
tapply(nuevas$hijo_previo_sin_hijos[hijo_antes],
       ifelse(is.na(base_eda$n_children[hijo_antes]), "imputado", "observado"),
       function(x) round(100 * mean(x), 2))
# Resultado: los indicadores separan bien la tasa de divorcio (desprecio sin
# reparación: 79 % frente a 43 %; primeros 5 años: 64 % frente a 40 %;
# ratio >= 5: 28 % frente a 52 %), pero es información que ya está en las
# variables originales (3.5). El de hijo previo sin hijos (55 % frente a 46 %)
# vale 1 en el 21.3 % de quienes tuvieron un hijo antes con n_children
# imputado y en el 24.8 % con n_children observado: la imputación es
# coherente y no crea ni elimina casos de forma artificial.

## 3.4 Interacciones
# Cada interacción se añade a la logística de referencia (2.4) y se contrasta
# con LRT y con la diferencia de AIC (negativa = la interacción mejora el
# modelo). Entran en la base lineal las que bajan el AIC. Las variables se
# centran antes de multiplicar.
#  - nº de matrimonio x edad: ¿la edad pesa distinto según el matrimonio? (1.8)
#  - estrés financiero x log ingresos
#  - conflictos x reparación: ¿reparar compensa los conflictos? (Gottman)
#  - años casados x índice de conflicto: years_married es la duración hasta el
#    divorcio o hasta la observación. Si el efecto de las demás variables
#    sobre el riesgo de divorcio no cambia con el tiempo (riesgos
#    proporcionales), la logística no necesita interacciones con los años.
centrar <- function(x) x - mean(x[es_tr])
interacciones <- list(
  "matrimonio x edad"       = centrar(cod$marriage_number) * centrar(cod$age_at_marriage),
  "estrés x log ingresos"   = centrar(cod$financial_stress) * centrar(log(cod$household_income_usd)),
  "conflictos x reparación" = centrar(cod$conflict_frequency_weekly) * centrar(cod$repair_attempt_success),
  "años x índice conflicto" = formas_years[[forma_years]](cod$years_married) * nuevas$indice_conflicto)
tab_inter <- bind_rows(lapply(names(interacciones), function(nm) {
  extra <- as.matrix(interacciones[[nm]])[es_tr, , drop = FALSE]
  colnames(extra) <- paste0("int_", seq_len(ncol(extra)))
  m2 <- logit(cbind(X_ref, extra))
  data.frame(interaccion = nm, p_lrt = p_lrt(mod_ref, m2),
             dif_AIC = AIC(m2) - AIC(mod_ref), dif_BIC = BIC(m2) - BIC(mod_ref))
}))
tab_inter %>% redondear()
inter_lineal <- tab_inter$interaccion[tab_inter$dif_AIC < 0]
inter_lineal        # interacciones que entran en la base lineal

# Columnas de las interacciones elegidas (todas las filas) y logística de
# referencia con ellas: es la referencia de 3.5
cols_inter <- if (length(inter_lineal) == 0) NULL else
  do.call(cbind, lapply(inter_lineal, function(nm) {
    m <- as.matrix(interacciones[[nm]])
    colnames(m) <- paste0("int_", gsub("[^a-z]+", "_", iconv(nm, to = "ASCII//TRANSLIT")),
                          if (ncol(m) > 1) paste0("_", seq_len(ncol(m))) else "")
    m
  }))
X_ref_int   <- if (is.null(cols_inter)) X_ref else cbind(X_ref, cols_inter[es_tr, , drop = FALSE])
mod_ref_int <- logit(X_ref_int)
# Resultado: solo matrimonio x edad baja el AIC (-2.3; LRT p = 0.04) y entra
# en la base lineal; con el BIC no entraría (+6.2). Las otras tres suben el
# AIC (+1.8 a +2.0) y no son significativas (p entre 0.36 y 0.74). La falta
# de interacción entre los años y la dinámica de la pareja es compatible con
# riesgos proporcionales.

## 3.5 ¿Aportan las variables nuevas al modelo lineal?
# Cada variable nueva se añade sola a la logística de referencia (2.4, con
# las interacciones de 3.4 si alguna entró):
#  - si es combinación lineal exacta de columnas que ya están (sumas, índice,
#    PC1, edad final), no puede aportar nada: lo detecta findLinearCombos y no
#    se evalúa;
#  - si no, LRT y diferencia de AIC.
# Las que bajan el AIC solas se añaden después una a una (de la que más lo
# baja a la que menos) y se quedan solo si siguen bajándolo con las
# anteriores ya dentro: dos variables nuevas pueden llevar la misma
# información.
# En los árboles la pregunta es otra: un árbol corta una variable cada vez y
# aproxima mal las sumas de varias, así que una suma o un índice sí podría
# ayudarle. Eso solo se puede comprobar entrenando el modelo y evaluándolo
# fuera de muestra, así que se deja para la fase de modelización: las 14
# variables nuevas están en la base completa (5.4).
M_ref <- model.matrix(~ ., X_ref_int)          # matriz numérica (con constante y dummies)
es_combinacion <- sapply(names(nuevas), function(v) {
  M <- cbind(M_ref, nueva = nuevas[[v]][es_tr])
  ncol(M) %in% findLinearCombos(M)$remove
})
eval_nuevas <- bind_rows(lapply(names(nuevas), function(v) {
  if (es_combinacion[[v]])
    return(data.frame(variable = v, combinacion_lineal = TRUE, p_lrt = NA, dif_AIC = NA, dif_BIC = NA))
  m2 <- logit(cbind(X_ref_int, nueva = nuevas[[v]][es_tr]))
  data.frame(variable = v, combinacion_lineal = FALSE, p_lrt = p_lrt(mod_ref_int, m2),
             dif_AIC = AIC(m2) - AIC(mod_ref_int), dif_BIC = BIC(m2) - BIC(mod_ref_int))
}))
eval_nuevas %>% redondear()

# Una a una: se añade cada candidata y se queda si baja el AIC del modelo
# que ya lleva las anteriores
candidatas_nuevas <- eval_nuevas %>% filter(dif_AIC < 0) %>% arrange(dif_AIC) %>% pull(variable)
nuevas_lineal <- character(0)
X_paso <- X_ref_int; aic_paso <- AIC(mod_ref_int)
for (v in candidatas_nuevas) {
  X_prueba <- cbind(X_paso, nuevas[v][es_tr, , drop = FALSE])
  aic_prueba <- AIC(logit(X_prueba))
  if (aic_prueba < aic_paso) {
    nuevas_lineal <- c(nuevas_lineal, v); X_paso <- X_prueba; aic_paso <- aic_prueba
  }
}
nuevas_lineal       # variables nuevas que entran en la base lineal
aic_paso - AIC(mod_ref_int)   # cambio de AIC al añadirlas todas
# Resultado: jinetes, interacciones, indice_conflicto, pc1_dinamica y
# edad_final son combinaciones lineales de columnas que ya están en la
# logística (edad_final porque ahora los años entran con las dos pendientes
# de la bisagra, que suman years_married). Bajan el AIC prop_vida_casado
# (-15.5; p = 3e-5; también baja el BIC, -7.0) y desprecio_sin_reparacion
# (-0.6; p = 0.10); el resto lo suben (+0.4 a +1.8). Añadidas una a una
# entran las dos, con un AIC 16.1 puntos menor.

# ¿Compensa sustituir las variables originales por su combinación?
# Añadirlas no aporta (son combinaciones lineales de columnas que ya están),
# pero sustituir sí es otra opción: poner jinetes en lugar de las 4 variables
# obliga a que las 4 tengan el mismo coeficiente (modelo anidado, con menos
# parámetros). Se compara con la logística de referencia: LRT y diferencia de
# AIC y BIC (positiva = la sustitución empeora el modelo).
jinetes_vars <- c("criticism", "contempt", "defensiveness", "stonewalling")
inter_vars   <- c("conflict_frequency_weekly", "shared_activities_weekly")
sustituir <- function(quitar, nueva) {
  X <- X_ref[, setdiff(names(X_ref), quitar)]
  X[[nueva]] <- nuevas[[nueva]][es_tr]
  logit(X)
}
mod_sust <- list(
  "4 jinetes -> jinetes"                    = sustituir(jinetes_vars, "jinetes"),
  "conflictos + actividades -> interacciones" = sustituir(inter_vars, "interacciones"),
  "8 de dinámica -> indice_conflicto"       = sustituir(dinamica, "indice_conflicto"),
  "8 de dinámica -> pc1_dinamica"           = sustituir(dinamica, "pc1_dinamica"))
tab_sustitucion <- bind_rows(lapply(names(mod_sust), function(nm) {
  m <- mod_sust[[nm]]
  data.frame(sustitucion = nm,
             parametros_menos = attr(logLik(mod_ref), "df") - attr(logLik(m), "df"),
             p_lrt   = p_lrt(m, mod_ref),
             dif_AIC = AIC(m) - AIC(mod_ref),
             dif_BIC = BIC(m) - BIC(mod_ref))
}))
tab_sustitucion %>% redondear()
# Resultado: ninguna sustitución compensa. Cambiar las originales por su
# combinación sube mucho el AIC (jinetes +262, interacciones +343, índice
# +393, PC1 +320; el BIC entre +236 y +334) y el LRT las rechaza (p < 1e-57):
# las originales tienen efectos distintos que un resumen con pesos fijos no
# recoge. Las combinaciones lineales se quedan solo en la base completa.

# 4. Selección de variables ---------------------------------------------------------
# Apuntes y diapositivas: dos métodos adicionales (criterio lógico y reducción
# de la dimensión) y las familias de filtros y embebidos (los wrappers no se
# aplican; ver la cabecera). La decisión se toma con los embebidos, que miran
# todas las variables a la vez; los filtros se usan para comparar.

## 4.1 Criterio lógico (redundancia)
# Variables que dicen lo mismo, como ciudad y código postal en el ejemplo de
# clase. Entre las originales no hay ninguna: las parejas más relacionadas
# (nº de matrimonio y edad; ingresos y estrés financiero) aportan cada una por
# su lado (1.8). Sí son redundantes las variables creadas en 3.1 y 3.2
# frente a sus componentes, por eso no van juntas en la base lineal.
# Ejemplo: hijo antes del matrimonio y número de hijos no son la misma
# información.
table(hijo_antes = base$child_before_marriage, n_hijos = pmin(cod$n_children, 3))

## 4.2 Reducción de la dimensión: PCA, MCA y FAMD
# Métodos factoriales que llevan los datos a un espacio de menos dimensiones:
#  - PCA para las 14 numéricas (estandarizadas; ingresos y ratio en log)
#  - MCA (análisis de correspondencias múltiples) para las 7 categóricas
#  - FAMD para las 21 juntas
# Con train. Si unas pocas dimensiones recogieran casi toda la variabilidad,
# se podría trabajar con ellas en lugar de con las 21 variables.
library(FactoMineR)
library(factoextra)
pca_num  <- PCA(X_log[es_tr, var_num], scale.unit = TRUE, ncp = 14, graph = FALSE)
mca_cat  <- MCA(base[es_tr, var_cat], ncp = 10, graph = FALSE)
famd_all <- FAMD(cbind(X_log[es_tr, var_num], base[es_tr, var_cat]), ncp = 25, graph = FALSE)
round(pca_num$eig, 2)
round(head(mca_cat$eig, 10), 2)
round(head(famd_all$eig, 15), 2)
(fviz_eig(pca_num, ncp = 14, main = "PCA (14 numéricas)") |
    fviz_eig(mca_cat, ncp = 10, main = "MCA (7 categóricas)")) /
  fviz_eig(famd_all, ncp = 15, main = "FAMD (21 variables)")
fviz_pca_var(pca_num, col.var = "contrib", repel = TRUE,
             title = "PCA de las numéricas: variables en las dos primeras dimensiones")

# Resultado: en el PCA de las numéricas la primera componente recoge el
# 17.7 % y hacen falta 11 de 14 para pasar del 80 %; en el MCA (8.1 %, 7.9 %,
# 7.8 %...) y el FAMD (9.3 %, 6.0 %, 5.8 %...) la varianza se reparte casi
# por igual. Las predictoras son casi independientes (sección 1): no hay nada
# que comprimir sin perder información y no se reduce la dimensión; de los
# métodos factoriales solo se usa la PC1 de la dinámica como variable nueva
# (3.2).

## 4.3 Filtros (una medida por variable, sin modelo)
# Medidas de las diapositivas: correlación, chi-cuadrado (V de Cramér),
# nuevo coeficiente xi, entropía (información mutua y su versión normalizada,
# la incertidumbre simétrica), Fisher score, significación (Wilcoxon o
# chi-cuadrado). Las numéricas se discretizan en deciles para las
# medidas que necesitan categorías.
entropia   <- function(p) { p <- p[p > 0]; -sum(p * log2(p)) }
info_mutua <- function(x, yy) {
  t <- table(x, yy) / length(yy)
  entropia(rowSums(t)) + entropia(colSums(t)) - entropia(t)
}
fisher <- function(x, yy)
  (mean(x[yy == 1]) - mean(x[yy == 0]))^2 / (var(x[yy == 1]) + var(x[yy == 0]))

filtros <- en_cache("filtros", {
  set.seed(123)
  bind_rows(lapply(predictoras, function(v) {
    x  <- cod[[v]][es_tr]
    xd <- if (v %in% var_num) discretizar(cod[[v]], 10)[es_tr] else x
    a  <- assocstats(table(xd, y))
    im <- info_mutua(xd, y)
    data.frame(variable = v,
               auc         = max(auc_de(x), 1 - auc_de(x)),
               correlacion = abs(cor(x, y)),
               xi          = xicor(x, y),
               V           = a$cramer,
               info_mutua  = im,
               incert_sim  = 2 * im / (entropia(prop.table(table(xd))) + entropia(prop.table(table(y)))),
               fisher      = fisher(x, y),
               p_valor     = if (v %in% var_num) wilcox.test(x ~ y)$p.value else
                 a$chisq_tests["Pearson", "P(> X^2)"])
  }))
})

medidas <- c("auc", "correlacion", "xi", "V", "info_mutua", "incert_sim", "fisher")
filtros <- filtros %>%
  mutate(rango_medio = rowMeans(sapply(medidas, function(m) rank(-filtros[[m]])))) %>%
  arrange(rango_medio)
filtros %>% redondear()

# Posición de cada variable según cada medida (1 = la más relacionada)
filtros %>%
  select(variable, all_of(medidas)) %>%
  mutate(across(all_of(medidas), ~ rank(-.x))) %>%
  pivot_longer(-variable, names_to = "medida", values_to = "posicion") %>%
  ggplot(aes(medida, factor(variable, levels = rev(filtros$variable)), fill = posicion)) +
  geom_tile(colour = "white") +
  geom_text(aes(label = posicion), size = 2.6) +
  scale_fill_gradient(low = "steelblue", high = "white") +
  labs(title = "Filtros: posición de cada variable según cada medida",
       x = NULL, y = NULL, fill = "Posición") +
  theme_minimal() + theme(axis.text.x = element_text(angle = 30, hjust = 1))

# Ejemplo de los apuntes con FSinR: filtro MDLC con búsqueda secuencial hacia
# delante, en una muestra de 5 000 filas
if (requireNamespace("FSinR", quietly = TRUE)) {
  set.seed(123)
  muestra_fs <- sample(which(es_tr), 5000)
  d_fs <- data.frame(cod[muestra_fs, ], divorced = factor(base$divorced[muestra_fs]))
  mdlc <- en_cache("fsinr_mdlc", tryCatch(
    FSinR::featureSelection(d_fs, "divorced",
                            FSinR::searchAlgorithm("sequentialForwardSelection"),
                            FSinR::filterEvaluator("MDLC")),
    error = function(e) { message("FSinR (MDLC): ", conditionMessage(e)); NULL }))
  if (!is.null(mdlc)) { print(mdlc$bestFeatures); print(mdlc$bestValue) }
}
# Resultado: todas las medidas ordenan las variables casi igual: arriba
# years_married, contempt, positive_negative_ratio, repair_attempt_success y
# criticism; abajo both_employed, cohabited_before y religious_attendance (sin
# relación, p > 0.35). age_at_marriage queda en el puesto 16 de 21: los
# filtros miran cada variable por separado y no ven su efecto una vez se tiene
# en cuenta el número de matrimonio (1.8). El filtro MDLC de FSinR se queda
# con todas las variables menos years_married, la más relacionada con el
# divorcio: no es fiable para seleccionar aquí.

## 4.4 Métodos embebidos
# La selección se hace dentro del ajuste del modelo. Se usan los de clase
# (step con AIC/BIC, LASSO, random forest), CART (script de clase) y tres más:
# elastic net, GAM con selección (mgcv) y boosting (gbm); Boruta, si está
# instalado. En CART, random forest y boosting cada variable se compara con
# su variable sombra (una copia permutada), en varias repeticiones.

### a) step con AIC y BIC (logística de referencia)
# Términos agrupados: la bisagra (o el spline) cuenta como una sola variable.
f_years <- formas_years[[forma_years]]
f_edad  <- formas_edad[[forma_edad]]
terminos <- c(setdiff(predictoras, c("household_income_usd", "positive_negative_ratio",
                                     "years_married", "age_at_marriage")),
              "log(household_income_usd)", "log(positive_negative_ratio)",
              "f_years(years_married)", "f_edad(age_at_marriage)")
var_de_termino <- function(t) intersect(all.vars(str2lang(t)), predictoras)
form_lineal <- reformulate(terminos, response = "divorced")
d_mod <- cbind(cod_lin[es_tr, ], divorced = y)   # ordinales de 2.3 como dummies
mod_completo <- sin_aviso_01(glm(form_lineal, family = binomial, data = d_mod))
mod_completo$converged      # TRUE = el modelo completo de step converge
clave_lin <- paste(forma_years, corte_opt, forma_edad, paste(ord_dummies, collapse = "-"), sep = "_")
step_aic <- en_cache(paste0("step_aic_", clave_lin), attr(terms(
  sin_aviso_01(step(mod_completo, direction = "both", k = 2, trace = 0))), "term.labels"))
step_bic <- en_cache(paste0("step_bic_", clave_lin), attr(terms(
  sin_aviso_01(step(mod_completo, direction = "both", k = log(nrow(d_mod)), trace = 0))), "term.labels"))
list(quitadas_AIC = setdiff(terminos, step_aic), quitadas_BIC = setdiff(terminos, step_bic))
# Resultado: step con AIC quita both_employed y cohabited_before; con BIC
# quita además religious_attendance.

### b) LASSO y elastic net (glmnet)
# Penalizan la suma de |coeficientes| (LASSO, alpha = 1) o una mezcla con la
# suma de cuadrados (elastic net, alpha = 0.5): al aumentar lambda, los
# coeficientes de las variables menos útiles se hacen exactamente 0. glmnet
# estandariza las variables antes de penalizar.
# lambda se elige con cv.glmnet, que hace una validación cruzada interna de
# 10 folds: para cada lambda ajusta con 9 partes y mide el error (desviación)
# en la que queda fuera. Devuelve lambda.min (mínimo error) y lambda.1se (el
# modelo más sencillo con error a menos de un error estándar del mínimo). Se
# usa lambda.1se, que deja a 0 las variables que apenas aportan. Los folds se
# sortean: set.seed para que el resultado sea siempre el mismo.
library(glmnet)
mm      <- model.matrix(form_lineal, d_mod)
var_col <- sapply(terminos[attr(mm, "assign")[-1]], var_de_termino)
mm      <- mm[, -1]
lasso <- en_cache(paste0("cv_lasso_", clave_lin), {
  set.seed(123)
  cv.glmnet(mm, y, family = "binomial", alpha = 1, nfolds = 10)
})
enet  <- en_cache(paste0("cv_enet_", clave_lin), {
  set.seed(123)
  cv.glmnet(mm, y, family = "binomial", alpha = 0.5, nfolds = 10)
})
c(lambda_min_LASSO = lasso$lambda.min, lambda_1se_LASSO = lasso$lambda.1se,
  lambda_1se_enet = enet$lambda.1se)

par(mfrow = c(1, 2))
plot(lasso, main = "LASSO: error de validación cruzada")
plot(lasso$glmnet.fit, xvar = "lambda", main = "LASSO: coeficientes")
abline(v = log(lasso$lambda.1se), lty = 2)
par(mfrow = c(1, 1))

# Variables con algún coeficiente distinto de 0 con lambda.1se
seleccion_glmnet <- function(fit) {
  b <- as.matrix(coef(fit, s = "lambda.1se"))[-1, 1]
  tapply(b != 0, var_col, any)[predictoras]
}
data.frame(LASSO = seleccion_glmnet(lasso), elastic_net = seleccion_glmnet(enet))
round(as.matrix(coef(lasso, s = "lambda.1se")), 4)
# Resultado: LASSO lambda.min = 0.0004 y lambda.1se = 0.0032 (elastic net,
# lambda.1se = 0.0053). Con lambda.1se, LASSO y elastic net dejan a 0
# both_employed y cohabited_before. religious_attendance se queda con
# coeficientes muy pequeños en sus dummies (0.02 y -0.01 en LASSO); el resto
# entra.

### c) GAM con selección (mgcv)
# Cada numérica entra como función suave s(x) y, con select = TRUE, una
# penalización extra puede anular la función entera: selecciona variables
# teniendo en cuenta que la relación puede no ser lineal. Las variables con
# menos de 5 valores distintos entran como lineales.
library(mgcv)
d_gam <- X_log[es_tr, ] %>%
  rename(log_ingresos = household_income_usd, log_ratio = positive_negative_ratio) %>%
  mutate(divorced = y)
n_valores <- sapply(d_gam[setdiff(names(d_gam), "divorced")], function(x) length(unique(x)))
suaves    <- names(n_valores)[n_valores >= 5]
form_gam  <- reformulate(c(sprintf("s(%s, k = %d)", suaves, pmin(10, n_valores[suaves] - 1)),
                           setdiff(names(n_valores), suaves)), response = "divorced")
gam_sel <- bam(form_gam, family = binomial, data = d_gam, select = TRUE,
               method = "fREML", discrete = TRUE)
s_gam <- summary(gam_sel)
round(s_gam$s.table, 3)
round(s_gam$p.table, 4)
round(s_gam$pTerms.table, 4)
plot(gam_sel, pages = 1, scale = 0, shade = TRUE)
# Relevante: término suave con edf >= 0.5 y p < 0.05; término lineal con p < 0.05
nombre_gam <- function(t) sub("^log_ingresos$", "household_income_usd",
                              sub("^log_ratio$", "positive_negative_ratio", t))
sel_gam <- setNames(rep(FALSE, length(predictoras)), predictoras)
st <- s_gam$s.table
sel_gam[nombre_gam(sub("^s\\((.*)\\)$", "\\1", rownames(st)))] <- st[, "edf"] >= 0.5 & st[, "p-value"] < 0.05
# términos lineales: un p-valor por variable (también si entra como factor)
pt <- s_gam$pTerms.table
sel_gam[nombre_gam(rownames(pt))] <- pt[, "p-value"] < 0.05
sel_gam <- sel_gam[predictoras]
# Resultado: solo years_married (edf 5.4) y age_at_marriage (edf 5.0) tienen
# una curvatura clara; age_gap_years, defensiveness y contempt algo (edf 2.3,
# 2.2 y 1.7) y el resto quedan prácticamente lineales (edf ~1), también
# ingresos y ratio en log, lo que confirma la transformación de 2.2. Todas las
# numéricas son significativas; de las que entran como lineales no lo son
# both_employed (p = 1.00) ni cohabited_before (p = 0.92).
# religious_attendance, ahora con dummies, sale significativa por poco
# (p = 0.04).

### Variables sombra (para CART, random forest y boosting)
# En un árbol toda variable obtiene algo de importancia: hace falta una
# referencia de "nada". Para cada variable se crea una sombra: una copia con
# sus valores permutados al azar, que tiene exactamente la misma distribución
# (una binaria tiene una sombra binaria con la misma proporción de unos) pero
# ninguna relación con el divorcio. Cada variable se compara con su propia
# sombra, así que la comparación es justa también para las binarias. Como la
# permutación es aleatoria, se repite n_sombras = 5 veces con permutaciones
# distintas. Una variable es relevante si supera a su sombra en las 5
# repeticiones: una variable sin relación con el divorcio le gana a su sombra
# la mitad de las veces por azar, así que superarla 5 de 5 veces por azar
# tiene probabilidad 0.5^5 = 0.03 (< 0.05). Con "más de la mitad" una
# variable de puro ruido pasaría la mitad de las veces. Es la idea de Boruta
# (apartado g), que también repite y contrasta.
n_sombras <- 5
con_sombras <- function(r) {
  set.seed(1000 + r)
  S <- as.data.frame(lapply(cod[es_tr, predictoras], sample))
  names(S) <- paste0("sombra_", predictoras)
  cbind(cod[es_tr, predictoras], S)
}
# imps: lista con un vector de importancias (con nombres) por repetición
resumir_sombras <- function(imps) {
  imp_de <- function(imp, v) if (v %in% names(imp)) imp[[v]] else 0
  bind_rows(lapply(predictoras, function(v) {
    iv <- sapply(imps, imp_de, v = v)
    is <- sapply(imps, imp_de, v = paste0("sombra_", v))
    data.frame(variable = v, importancia = mean(iv), sombra = mean(is),
               pct_supera = 100 * mean(iv > is))
  })) %>%
    mutate(relevante = pct_supera == 100) %>%
    arrange(desc(importancia))
}

### d) CART (rpart)
# Árbol de clasificación podado con la regla 1-SE. rpart hace por defecto una
# validación cruzada interna de 10 folds (xval = 10) y la guarda en la tabla
# cptable: el error de validación para cada tamaño del árbol. Se elige el
# árbol más pequeño cuyo error está a menos de un error estándar del mínimo.
# variable.importance suma la mejora de cada variable en todos los cortes
# (también como corte sustituto). Un árbol por repetición, con las 21
# variables y sus 21 sombras.
library(rpart)
cart_sombras <- en_cache(paste0("cart_sombras_", n_sombras), lapply(1:n_sombras, function(r) {
  d <- data.frame(con_sombras(r), divorced = factor(y))
  set.seed(123 + r)   # los folds internos de rpart se sortean
  arbol <- rpart(divorced ~ ., data = d, method = "class",
                 control = rpart.control(cp = 0.0005, xval = 10))
  cpt    <- arbol$cptable
  i_min  <- which.min(cpt[, "xerror"])
  cp_1se <- cpt[which(cpt[, "xerror"] <= cpt[i_min, "xerror"] + cpt[i_min, "xstd"])[1], "CP"]
  podado <- prune(arbol, cp = cp_1se)
  list(cp = cp_1se, hojas = sum(podado$frame$var == "<leaf>"),
       importancia = podado$variable.importance, cptable = cpt)
}))
data.frame(repeticion = 1:n_sombras,
           cp    = sapply(cart_sombras, `[[`, "cp"),
           hojas = sapply(cart_sombras, `[[`, "hojas"))
cp_1se <- cart_sombras[[1]]$cp
tab_cart <- resumir_sombras(lapply(cart_sombras, function(a) 100 * a$importancia / sum(a$importancia)))
tab_cart %>% redondear()
# Resultado: árboles podados de 68 a 95 hojas (cp entre 0.0005 y 0.0007); la
# importancia se concentra en years_married (38 %) y contempt (21 %). Superan
# a su sombra en las 5 repeticiones 15 variables. No lo consiguen
# premarital_counseling y age_gap_years (4 de 5), n_children (2 de 5) ni
# both_employed, cohabited_before y religious_attendance (0 de 5; las dos
# primeras no aparecen en ningún corte).

### e) Random forest (randomForest, como en los apuntes)
# 300 árboles, cada uno con una muestra de 10 000 filas, con las 21 variables
# y sus 21 sombras. Dos medidas: MeanDecreaseAccuracy (cuánto empeora el
# acierto al permutar la variable, medido en las filas que cada árbol no usó,
# "out-of-bag") y MeanDecreaseGini (mejora de la impureza en los cortes;
# favorece a las variables con muchos valores distintos). La selección se
# hace con la de permutación; la de Gini se muestra para comparar.
library(randomForest)
rf_sombras <- en_cache(paste0("rf_sombras_", n_sombras), lapply(1:n_sombras, function(r) {
  d <- con_sombras(r)
  set.seed(123 + r)
  importance(randomForest(x = d, y = factor(y), ntree = 300, sampsize = 10000,
                          nodesize = 10, importance = TRUE))
}))
tab_rf <- resumir_sombras(lapply(rf_sombras, function(m) m[, "MeanDecreaseAccuracy"]))
tab_rf %>% redondear()
# Gini (solo para comparar): las sombras continuas reciben mucha más
# importancia que las binarias, aunque ninguna tiene relación con el divorcio
resumir_sombras(lapply(rf_sombras, function(m) m[, "MeanDecreaseGini"])) %>% redondear()
# Resultado: con la importancia por permutación years_married (92) y
# contempt (74) son las primeras. Superan a su sombra en las 5 repeticiones
# 16 variables, también premarital_counseling y child_before_marriage. No lo
# consiguen age_gap_years y religious_attendance (4 de 5) ni n_children,
# both_employed y cohabited_before (3 de 5). Con Gini las sombras continuas
# reciben 70-90 de importancia y las binarias unos 9, sin relación con el
# divorcio en ninguna: Gini favorece a las variables con muchos valores
# distintos, por eso se usa la de permutación.

### f) Boosting (gbm)
# Árboles pequeños (2 niveles de interacción) en secuencia, con tasa de
# aprendizaje 0.05 y la mitad de las filas en cada árbol (bag.fraction = 0.5).
# El número de árboles se elige una vez, con las 21 variables, con la
# validación cruzada interna de gbm (cv.folds = 5): el número con menor error
# de validación (gbm.perf). Después se ajusta un boosting con ese número de
# árboles en cada repetición (21 variables + 21 sombras). Importancia:
# influencia relativa (% de mejora de la pérdida en los cortes de cada
# variable).
library(gbm)
gbm_cv <- en_cache("gbm_cv_originales", {
  set.seed(123)
  gbm(divorced ~ ., data = data.frame(cod[es_tr, ], divorced = y),
      distribution = "bernoulli", n.trees = 1500, interaction.depth = 2,
      shrinkage = 0.05, bag.fraction = 0.5, cv.folds = 5, n.cores = 1)
})
n_arboles <- gbm.perf(gbm_cv, method = "cv")
n_arboles
gbm_sombras <- en_cache(paste0("gbm_sombras_", n_sombras, "_", n_arboles), lapply(1:n_sombras, function(r) {
  set.seed(123 + r)
  m <- gbm(divorced ~ ., data = data.frame(con_sombras(r), divorced = y),
           distribution = "bernoulli", n.trees = n_arboles, interaction.depth = 2,
           shrinkage = 0.05, bag.fraction = 0.5)
  imp <- summary(m, n.trees = n_arboles, plotit = FALSE)
  setNames(imp$rel.inf, as.character(imp$var))
}))
tab_gbm <- resumir_sombras(gbm_sombras)
tab_gbm %>% redondear()
# Resultado: la validación cruzada interna elige 788 árboles. years_married
# (27 %) y contempt (18 %) concentran casi la mitad de la influencia. Superan
# a su sombra en las 5 repeticiones 18 variables, también age_gap_years,
# n_children, premarital_counseling y child_before_marriage. No lo consiguen
# religious_attendance (4 de 5), both_employed (1 de 5) ni cohabited_before
# (0 de 5).

### g) Boruta
# Compara la importancia de cada variable (random forest) con la de copias
# permutadas de todas las variables ("sombras"); confirma las que superan a
# la mejor sombra de forma repetida. Muestra de 10 000 filas de train.
boruta <- NULL
if (requireNamespace("Boruta", quietly = TRUE)) {
  boruta <- en_cache("boruta", tryCatch({
    set.seed(123)
    m <- sample(which(es_tr), 10000)
    Boruta::Boruta(x = cod[m, ], y = factor(base$divorced[m]), maxRuns = 50)
  }, error = function(e) { message("Boruta: ", conditionMessage(e)); NULL }))
}
if (!is.null(boruta)) {
  print(boruta)
  print(Boruta::attStats(boruta))
  plot(boruta, las = 2, cex.axis = 0.6, xlab = "")
}
# Resultado: 49 iteraciones. 15 variables confirmadas; 5 rechazadas
# (age_gap_years, both_employed, cohabited_before, n_children y
# religious_attendance) y child_before_marriage queda como tentativa.



## 4.5 Consenso y decisión
# Una variable cuenta como relevante para cada método según su regla (step:
# no se quita; LASSO / elastic net: coeficiente distinto de 0 con
# lambda.1se; GAM: p < 0.05; CART, random forest y boosting: supera a su
# sombra en las 5 repeticiones; Boruta: confirmada). Son candidatas a quitar
# las que son relevantes para menos de la mitad de los métodos. Después se
# comprueba en la logística, una a una (de menos a más votos), que quitarla
# baja el AIC; si no lo baja, se queda.
relevante_de <- function(tab) setNames(tab$relevante, tab$variable)[predictoras]
consenso <- data.frame(
  variable      = predictoras,
  step_AIC      = predictoras %in% unlist(lapply(step_aic, var_de_termino)),
  step_BIC      = predictoras %in% unlist(lapply(step_bic, var_de_termino)),
  LASSO         = seleccion_glmnet(lasso),
  elastic_net   = seleccion_glmnet(enet),
  GAM           = sel_gam[predictoras],
  CART          = relevante_de(tab_cart),
  random_forest = relevante_de(tab_rf),
  boosting      = relevante_de(tab_gbm),
  row.names = NULL)
if (!is.null(boruta))
  consenso$Boruta <- Boruta::attStats(boruta)[predictoras, "decision"] == "Confirmed"
metodos <- setdiff(names(consenso), "variable")
consenso <- consenso %>%
  mutate(votos = rowSums(across(all_of(metodos)))) %>%
  left_join(filtros %>% select(variable, auc_univariante = auc, rango_filtros = rango_medio),
            by = "variable") %>%
  arrange(votos)
consenso %>% redondear()

consenso %>%
  select(variable, all_of(metodos)) %>%
  pivot_longer(-variable, names_to = "metodo", values_to = "relevante") %>%
  mutate(metodo = factor(metodo, levels = metodos),
         variable = factor(variable, levels = rev(consenso$variable))) %>%
  ggplot(aes(metodo, variable, fill = relevante)) +
  geom_tile(colour = "white") +
  scale_fill_manual(values = c(`TRUE` = "steelblue", `FALSE` = "grey85"),
                    labels = c(`TRUE` = "Relevante", `FALSE` = "No relevante")) +
  labs(title = "Métodos embebidos: variables relevantes", x = NULL, y = NULL, fill = NULL) +
  theme_minimal() + theme(axis.text.x = element_text(angle = 30, hjust = 1))

candidatas <- consenso$variable[consenso$votos < length(metodos) / 2]
candidatas

# Comprobación en la logística de referencia (2.4): se quita cada candidata,
# de menos a más votos, y se mantiene fuera solo si baja el AIC del modelo
# (que ya no lleva las anteriores quitadas). LRT del modelo sin ella frente al
# modelo con ella.
columnas_de <- function(v) {
  if (v == "years_married") grep("^years_", names(X_ref), value = TRUE)
  else if (v == "age_at_marriage") grep("^edad_", names(X_ref), value = TRUE)
  else v
}
eliminadas <- character(0)
comp_candidatas <- NULL
X_quitar <- X_ref; m_actual <- mod_ref
for (v in candidatas) {
  X_sin <- X_quitar[, setdiff(names(X_quitar), columnas_de(v)), drop = FALSE]
  m_sin <- logit(X_sin)
  comp_candidatas <- bind_rows(comp_candidatas, data.frame(
    variable = v, votos = consenso$votos[consenso$variable == v],
    p_lrt = p_lrt(m_sin, m_actual), dif_AIC = AIC(m_sin) - AIC(m_actual),
    dif_BIC = BIC(m_sin) - BIC(m_actual)))
  if (AIC(m_sin) < AIC(m_actual)) {
    eliminadas <- c(eliminadas, v); X_quitar <- X_sin; m_actual <- m_sin
  }
}
comp_candidatas %>% redondear()
eliminadas
# Las mismas variables se quitan de las tres bases: los métodos de árboles
# (CART, random forest, boosting, Boruta) también entran en el consenso, así
# que una variable que no supera a la mitad de los métodos tampoco aporta a
# los árboles. Si se quisiera comprobar que un árbol sí saca algo de ella,
# habría que evaluarlo fuera de muestra (fase de modelización); la variable
# sigue en la base completa.
# Resultado (9 métodos, con Boruta): las candidatas son both_employed y
# cohabited_before (0 votos de 9) y religious_attendance (4 de 9: step AIC,
# LASSO, elastic net y GAM). Quitadas una a una: sin both_employed el AIC baja
# 2.0 (LRT p = 0.99) y sin cohabited_before otros 2.0 (p = 0.93): se quitan.
# Sin religious_attendance el AIC sube 2.4 (p = 0.04; el BIC bajaría 23): se
# queda. age_gap_years y n_children tienen 6 de 9 (las pierden CART, random
# forest y Boruta); premarital_counseling y child_before_marriage, 8 de 9.


# 5. Bases finales ----------------------------------------------------------------
# Todas con conjunto, ID y divorced (NA en test) y las 45 000 filas en el
# mismo orden que 03_datos_outliers.rds. Ninguna está escalada: la
# estandarización se hace en la modelización dentro de cada fold (2.6).
# Lambdas de Box-Cox, nudos del spline, cargas del PCA y demás parámetros se
# calculan con train y están en 04_info_feature.rds.
#  - 04_feature_lineal.rds: para logística, LASSO/ridge, LDA, SVM lineal y
#    redes. Sin las variables quitadas en 4.5. Binarias y dummies 0/1;
#    ordinales como entero (o dummies si lo eligió el AIC en 2.3), log de
#    ingresos y ratio
#    (log_household_income_usd, log_positive_negative_ratio), años casados y
#    edad con la forma elegida en 2.4, y las interacciones (3.4) y variables
#    nuevas (3.5) que bajaron el AIC.
#  - 04_feature_arboles.rds: para CART, random forest y boosting. Sin escalar:
#    predictoras originales sin las quitadas en 4.5 (binarias 0/1, ordinales
#    1..k, numéricas en su escala).
#  - 04_feature_distancias.rds: para kNN, SVM radial y naive Bayes. Las
#    mismas variables, con ingresos y ratio en log y años casados con
#    Box-Cox. Para kNN y SVM hay que estandarizar todas las columnas (también
#    las binarias) con z dentro de cada fold. Los pesos para una distancia
#    ponderada se guardan en 04_info_feature.rds (se prueban en la
#    modelización). Para naive Bayes no hace falta escalar (cada variable se
#    modeliza por separado); log y Box-Cox acercan las numéricas a la normal
#    que supone su versión gaussiana, y binarias y ordinales se pasan a
#    factor para que las trate como categóricas.
#  - 04_feature_completa.rds: todas las columnas sin escalar (originales,
#    transformaciones y las 14 variables nuevas), para probar modelos con otras
#    combinaciones de variables (5.4).
#  - 04_info_feature.rds: parámetros, diccionario de columnas de la base
#    completa y decisiones de cada apartado. Lo mismo, en tablas, en
#    04_info_feature.xlsx (una hoja por tabla) para consultarlo rápido.
claves     <- base[c("conjunto", var_id, var_resp)]
pred_final <- setdiff(predictoras, eliminadas)

## 5.1 Base para modelos lineales
# Variables que quedan tras 4.5, con binarias 0/1, ordinales enteras (o
# dummies, 2.3), log en ingresos y ratio, años y edad con la forma elegida en
# 2.4 y las interacciones (3.4) y variables nuevas (3.5) elegidas. Sin
# escalar (2.6).
terminos_final <- terminos[sapply(terminos, var_de_termino) %in% pred_final]
mm_final <- model.matrix(reformulate(terminos_final), cod_lin)
asign    <- attr(mm_final, "assign")[-1]
mm_final <- mm_final[, -1, drop = FALSE]
nombres_forma <- function(v, forma, k) switch(forma,
  lineal = v, log = paste0("log_", v),
  bisagra = paste0(v, c("_hasta", "_desde"), corte_opt),
  bisagra_plana = paste0(v, "_desde", corte_opt),
  cuadratica = paste0(v, c("", "_cuadrado")),
  paste0(v, "_", forma, seq_len(k)))
colnames(mm_final) <- unlist(lapply(seq_along(terminos_final), function(i) {
  t <- terminos_final[i]; v <- var_de_termino(t)
  if (grepl("^f_years", t)) nombres_forma(v, forma_years, sum(asign == i))
  else if (grepl("^f_edad", t)) nombres_forma(v, forma_edad, sum(asign == i))
  else if (grepl("^log\\(", t)) paste0("log_", v)
  else if (sum(asign == i) > 1) paste0(v, "_", levels(cod_lin[[v]])[-1])   # dummies
  else v
}))
if (!is.null(cols_inter)) mm_final <- cbind(mm_final, cols_inter)
if (length(nuevas_lineal) > 0) mm_final <- cbind(mm_final, as.matrix(nuevas[nuevas_lineal]))
X_lineal <- mm_final
base_lineal <- data.frame(claves, X_lineal, check.names = FALSE)
str(base_lineal)

## 5.2 Base para árboles
# Escala original (los árboles solo usan el orden de los valores), binarias
# 0/1, ordinales enteras y las variables que quedan tras 4.5.
base_arboles <- data.frame(claves, cod[pred_final], check.names = FALSE)
str(base_arboles)

## 5.3 Base para modelos de distancias
# En kNN cada variable pesa en la distancia según su dispersión: hay que
# ponerlas en una escala común. Dos opciones (2.6): z (todas con sd 1) o
# min-max (todas entre 0 y 1). Con min-max las binarias, que solo valen 0 o 1,
# acaban con mucha más dispersión que las numéricas, que tienen casi todos sus
# valores en el centro del rango: pesarían más en la distancia sin motivo.
# Se comprueba con la sd de cada columna después de min-max (train):
# Columnas de partida: ordinales como entero, log en ingresos y ratio y
# Box-Cox en años casados (lambda de train, 2.2). years_married es muy
# asimétrica (1.6): sin transformar, los pocos matrimonios muy largos
# dominarían la distancia; con Box-Cox queda simétrica.
lambda_years <- boxcox$lambda[boxcox$variable == "years_married"]
X_dist <- cod %>% mutate(household_income_usd    = log(household_income_usd),
                         positive_negative_ratio = log(positive_negative_ratio),
                         years_married           = car::bcPower(years_married, lambda_years))
c(lambda_years = lambda_years,
  asimetria_original = asimetria(cod$years_married[es_tr]),
  asimetria_boxcox   = asimetria(X_dist$years_married[es_tr]))
sd_minmax <- apply(escalar_01(X_dist[pred_final])$X[es_tr, , drop = FALSE], 2, sd)
data.frame(variable = names(sd_minmax), sd_minmax = sd_minmax,
           tipo = ifelse(names(sd_minmax) %in% var_bin, "binaria", "numérica u ordinal"),
           row.names = NULL) %>%
  group_by(tipo) %>%
  summarise(n = n(), sd_media = mean(sd_minmax), sd_min = min(sd_minmax), sd_max = max(sd_minmax))
# Por eso en kNN y SVM hay que usar z en todas las columnas (también las
# binarias), dentro de cada fold (preProcess = c("center", "scale"), no
# "range"). La base se guarda sin escalar. El número de vecinos k se elige en
# la fase de modelización.
X_dist_final <- as.matrix(X_dist[pred_final])
# Ingresos y ratio están en log y los años con Box-Cox: se renombran para que
# se vea en la base
renombrar_log <- function(n) ifelse(n %in% c("household_income_usd", "positive_negative_ratio"),
                                    paste0("log_", n),
                                    ifelse(n == "years_married", "bc_years_married", n))
colnames(X_dist_final) <- renombrar_log(colnames(X_dist_final))
base_distancias <- data.frame(claves, X_dist_final, check.names = FALSE)
str(base_distancias)

# Pesos para una distancia ponderada (no se aplican aquí). Con z todas las
# columnas pesan lo mismo en la distancia, sean útiles o no, y una binaria
# poco frecuente da un salto grande cuando vale 1. Una alternativa es dar a
# cada variable un peso según su utilidad: el valor absoluto de su
# coeficiente en una logística con las columnas de esta base en z (train,
# para que los coeficientes sean comparables), normalizado para que los pesos
# sumen 1. Se aplican después de estandarizar. Distancia ponderada:
# d(a, b) = raíz de la suma de peso_j * (a_j - b_j)^2, que equivale a
# multiplicar cada columna por raíz(peso_j). Si mejora el kNN solo se puede
# saber evaluándolo fuera de muestra: se comparará con y sin pesos en la fase
# de modelización.
coef_dist <- coef(logit(escalar_z(X_dist_final)$X[es_tr, , drop = FALSE]))[-1]
pesos_knn <- abs(coef_dist) / sum(abs(coef_dist))
names(pesos_knn) <- colnames(X_dist_final)
round(sort(pesos_knn, decreasing = TRUE), 3)
# Resultado: lambda de Box-Cox 0.20 en years_married: la asimetría pasa de
# 1.65 a 0.00. Con min-max las 2 binarias que quedan tienen sd 0.41 de media y
# las 17 numéricas u ordinales 0.21: las binarias pesarían el doble en la
# distancia. Con z todas tienen sd 1. Base de distancias: 19 columnas. Pesos
# para el kNN (suman 1): los mayores, bc_years_married (0.14),
# marriage_number (0.12), contempt (0.10), age_at_marriage (0.08) y
# education_level (0.08); los menores, age_gap_years (0.02), n_children
# (0.01) y religious_attendance (0.001).


## 5.4 Base completa (todas las variables)
# Para probar modelos con otras variables sin rehacer el script. Sin escalar,
# como las demás (2.6): qué columnas estandarizar depende del modelo y se
# hace dentro de cada fold. Contiene:
#  - las 21 predictoras originales imputadas: binarias 0/1, ordinales 1..k y
#    numéricas en su escala;
#  - las transformaciones de 2.2 y 2.4: log de ingresos y ratio, y las
#    columnas de la forma elegida para años y edad;
#  - las 14 variables nuevas de 3.1 a 3.3.
# Muchas columnas son combinación lineal de otras (sumas, índice, PC1, edad
# final, bisagra frente a years_married): en un modelo lineal no pueden ir
# junto a sus componentes. En los árboles no es un problema.
cols_forma <- function(f, v, forma) {
  m <- f(cod[[v]])
  colnames(m) <- nombres_forma(v, forma, ncol(m))
  m[, colnames(m) != v, drop = FALSE]      # la variable original ya está
}
transformadas <- data.frame(
  log_household_income_usd    = log(cod$household_income_usd),
  log_positive_negative_ratio = log(cod$positive_negative_ratio),
  cols_forma(f_years, "years_married", forma_years),
  cols_forma(f_edad, "age_at_marriage", forma_edad), check.names = FALSE)
base_completa <- data.frame(claves, cod, transformadas, nuevas, check.names = FALSE)
str(base_completa)

# Diccionario de columnas: qué es cada una y en qué base está (todas sin
# escalar)
desc_forma <- function(f, v, forma) {
  k <- ncol(f(cod[[v]][1:10]))
  d <- switch(forma,
    lineal     = v,
    log        = paste0("log(", v, ")"),
    bisagra    = c(paste0("min(", v, ", ", corte_opt, "): tramo de los ", corte_opt, " primeros años"),
                   paste0("max(", v, " - ", corte_opt, ", 0): tramo a partir de los ", corte_opt, " años")),
    bisagra_plana = paste0("max(", v, " - ", corte_opt, ", 0): años a partir de los ", corte_opt,
                           " (antes, riesgo constante)"),
    cuadratica = c(v, paste0("(", v, " - media de train)^2")),
    paste0("forma ", forma, " de ", v, ", columna ", seq_len(k)))
  d <- setNames(d, nombres_forma(v, forma, k))
  d[names(d) != v]
}
descripcion <- c(
  setNames(ifelse(predictoras %in% var_bin, "original, binaria: 1 = Sí, 0 = No",
           ifelse(predictoras %in% var_ord,
                  sapply(predictoras, function(v) if (v %in% var_ord)
                    paste0("original, ordinal: ", paste(seq_along(levels(base[[v]])), "=",
                                                       levels(base[[v]]), collapse = "; ")) else ""),
                  "original, numérica en su escala")), predictoras),
  log_household_income_usd    = "log(household_income_usd)",
  log_positive_negative_ratio = "log(positive_negative_ratio)",
  desc_forma(f_years, "years_married", forma_years),
  desc_forma(f_edad, "age_at_marriage", forma_edad),
  jinetes                  = "criticism + contempt + defensiveness + stonewalling (0-40)",
  interacciones            = "conflict_frequency_weekly + shared_activities_weekly",
  edad_final               = "age_at_marriage + years_married",
  indice_conflicto         = "media de las 8 de dinámica estandarizadas, protectoras con el signo cambiado (más alto = peor relación)",
  pc1_dinamica             = "primera componente del PCA de las 8 de dinámica (más alto = más conflicto)",
  conflictos_por_actividad = "conflict_frequency_weekly / (shared_activities_weekly + 1)",
  log_ingresos_persona     = "log(household_income_usd / (2 + n_children))",
  hijos_por_anio           = "n_children / years_married",
  prop_vida_casado         = "years_married / (age_at_marriage + years_married)",
  hijo_previo_sin_hijos    = "1 si child_before_marriage = Sí y n_children = 0",
  casado_joven             = "1 si age_at_marriage < 20",
  ratio_5                  = "1 si positive_negative_ratio >= 5",
  primeros_5_anios         = "1 si years_married <= 5",
  desprecio_sin_reparacion = "1 si contempt > cuartil 3 y repair_attempt_success < cuartil 1 (cuartiles de train)")
cols_completa <- setdiff(names(base_completa), names(claves))
diccionario <- data.frame(
  columna       = cols_completa,
  grupo         = ifelse(cols_completa %in% predictoras, "original",
                         ifelse(cols_completa %in% names(nuevas), "nueva", "transformación")),
  descripcion   = unname(descripcion[cols_completa]),
  en_lineal     = cols_completa %in% names(base_lineal) |
                  cols_completa %in% ord_dummies[ord_dummies %in% pred_final],   # como dummies
  en_arboles    = cols_completa %in% names(base_arboles),
  en_distancias = cols_completa %in% names(base_distancias),
  row.names = NULL)
stopifnot(!anyNA(diccionario$descripcion))
diccionario


## 5.5 Comprobaciones de las bases
# Sin NA, mismas filas e IDs que la base imputada y, en las predictoras:
# varianza casi nula, combinaciones lineales y correlaciones > 0.9.
comprobar <- function(b) {
  X <- as.matrix(b[setdiff(names(b), names(claves))])
  stopifnot(nrow(b) == nrow(base), identical(b[[var_id]], base[[var_id]]),
            !anyNA(X), all(is.na(b[[var_resp]][!es_tr])))
  list(columnas       = ncol(X),
       varianza_nula  = colnames(X)[nearZeroVar(X)],
       combinaciones  = colnames(X)[findLinearCombos(X)$remove],
       correlacion_09 = findCorrelation(cor(X), cutoff = 0.9, names = TRUE))
}
lapply(list(lineal = base_lineal, arboles = base_arboles, distancias = base_distancias,
            completa = base_completa), comprobar)
# La forma de años casados tiene muchos valores repetidos a propósito: con la
# bisagra, la columna "desde" vale 0 en todos los matrimonios de menos de
# corte_opt años (y la columna "hasta", si existe, vale corte_opt en el resto)
sapply(base_lineal[grep("^years_married", names(base_lineal))], function(x)
  round(100 * max(table(x)) / length(x), 1))

# Progresión de la logística (train), desde las 21 variables sin transformar
# hasta la base lineal final: AIC y BIC (más bajo = mejor)
mod_ref_int_nuevas <- logit(X_paso)      # 2.4 + interacciones + variables nuevas
progresion <- criterios(list(
  "21 variables sin transformar"      = logit(cod[es_tr, ]),
  "log en ingresos y ratio"           = mod_entero,
  "+ forma de años y edad (2.4)"      = mod_ref,
  "+ interacciones y nuevas (3.4-3.5)" = mod_ref_int_nuevas,
  "base lineal final"                 = logit(base_lineal[es_tr, colnames(X_lineal)])))
progresion %>% redondear()
# Comprobación: logísticas que no han convergido en todo el script
# (character(0) = todas convergen)
no_converge
# Resultado: sin NA y con las mismas filas. Base lineal 29 columnas (19
# variables, con años como bisagra de 2 columnas, edad como spline de 4,
# dummies en marriage_number y religious_attendance, la interacción
# matrimonio x edad, prop_vida_casado y desprecio_sin_reparacion), árboles 19
# y distancias 19. nearZeroVar marca las dos columnas de la bisagra porque
# repiten mucho un valor (years_married_hasta4 vale 4 en el 84 % de los
# matrimonios y years_married_desde4 vale 0 en el 17 %), pero es su
# construcción. En las tres bases, ninguna combinación lineal ni correlación
# > 0.9. En la base completa (43 columnas) salen las redundancias esperadas:
# combinaciones lineales (jinetes, interacciones, edad final, índice, PC1 y
# la bisagra con years_married), correlaciones > 0.9 entre variables y sus
# versiones transformadas o resumidas, y nearZeroVar marca además
# hijos_por_anio (muchos ceros) e hijo_previo_sin_hijos (pocos unos): al
# usarla hay que elegir qué columnas entran en cada modelo.
# Progresión del AIC de la logística: log en ingresos y ratio -88; forma de
# años y edad -311; interacción y variables nuevas -329; base lineal final
# (sin both_employed ni cohabited_before) -333 (BIC -266). Todas las
# logísticas convergen.

## 5.6 Guardar
saveRDS(base_lineal,     file.path("datos", "04_feature_lineal.rds"))
saveRDS(base_arboles,    file.path("datos", "04_feature_arboles.rds"))
saveRDS(base_distancias, file.path("datos", "04_feature_distancias.rds"))
saveRDS(base_completa,   file.path("datos", "04_feature_completa.rds"))

info_feature <- list(
  fecha      = Sys.time(),
  criterio   = "AIC (y LRT) de la logística en train; validación cruzada solo la interna de cv.glmnet, rpart y gbm; variables sombra en CART, random forest y boosting",
  variables  = list(lineal     = colnames(X_lineal),
                    arboles    = setdiff(names(base_arboles), names(claves)),
                    distancias = setdiff(names(base_distancias), names(claves)),
                    completa   = cols_completa),
  diccionario = diccionario,
  eliminadas  = eliminadas,
  comprobacion_candidatas = comp_candidatas,
  formas     = list(years_married = forma_years, age_at_marriage = forma_edad,
                    corte_bisagra = corte_opt, tabla_cortes = tab_cortes,
                    media_edad = media_edad,
                    tabla_years = tab_years, tabla_edad = tab_edad),
  ordinales_dummies = ord_dummies,
  interacciones_lineal = inter_lineal,
  nuevas_lineal      = nuevas_lineal,
  parametros = list(lambda_years_distancias = lambda_years,
                    pesos_knn    = pesos_knn,
                    dinamica_z   = list(media = z_din$media, sd = z_din$sd,
                                        signo_indice = setNames(signo, dinamica)),
                    pca_dinamica = cargas_pc1,
                    boxcox       = boxcox,
                    lambda_1se   = c(LASSO = lasso$lambda.1se, elastic_net = enet$lambda.1se),
                    cp_cart      = cp_1se,
                    arboles_gbm  = n_arboles),
  ordinales        = tab_ordinales,
  nuevas_variables = eval_nuevas,
  interacciones    = tab_inter,
  sustitucion      = tab_sustitucion,
  sombras          = list(CART = tab_cart, random_forest = tab_rf, boosting = tab_gbm),
  filtros          = filtros,
  consenso         = consenso,
  progresion       = progresion,
  sesion           = sessionInfo())
saveRDS(info_feature, file.path("datos", "04_info_feature.rds"))

# Las mismas tablas en Excel, una hoja por tabla
variables_por_base <- bind_rows(lapply(names(info_feature$variables), function(b)
  data.frame(base = b, columna = info_feature$variables[[b]])))
parametros <- bind_rows(
  data.frame(base = "completa (indice_conflicto, pc1_dinamica)", columna = names(z_din$media),
             escala = "z de las 8 de dinámica (ratio en log)", centro = z_din$media, divisor = z_din$sd),
  data.frame(base = "completa (indice_conflicto, pc1_dinamica)", columna = names(cargas_pc1),
             escala = "carga de la PC1 (variables en z)", centro = NA, divisor = NA) %>%
    mutate(divisor = unname(cargas_pc1)),
  data.frame(base = "lineal y completa", columna = c("years_married (bisagra)", "age_at_marriage (cuadrado)"),
             escala = c("corte en años", "media de train"), centro = c(corte_opt, media_edad), divisor = NA),
  data.frame(base = "distancias", columna = "bc_years_married", escala = "lambda de Box-Cox",
             centro = lambda_years, divisor = NA),
  data.frame(base = "distancias (pesos kNN, no aplicados)", columna = names(pesos_knn),
             escala = "peso = |coef. logística| normalizado", centro = NA, divisor = unname(pesos_knn)),
  row.names = NULL)
lista_o_ninguna <- function(x) if (length(x) > 0) paste(x, collapse = ", ") else "ninguna"
decisiones <- data.frame(
  decision = c("criterio de decisión", "ordinales como dummies (lineal)",
               "corte de la bisagra (años)", "forma de years_married", "forma de age_at_marriage",
               "variables quitadas (las tres bases)", "interacciones (lineal)",
               "variables nuevas (lineal)", "escala (todas las bases)",
               "transformación (distancias y naive Bayes)"),
  valor = c(info_feature$criterio, lista_o_ninguna(ord_dummies), corte_opt,
            forma_years, forma_edad, lista_o_ninguna(eliminadas), lista_o_ninguna(inter_lineal),
            lista_o_ninguna(nuevas_lineal),
            "sin escalar; z dentro de cada fold en la modelización (en distancias, también las binarias)",
            "log en ingresos y ratio; Box-Cox en años casados"))
writexl::write_xlsx(list(
  diccionario        = diccionario,
  variables_por_base = variables_por_base,
  decisiones         = decisiones,
  parametros         = parametros,
  progresion         = progresion,
  ordinales          = tab_ordinales,
  formas_years       = tab_years,
  formas_edad        = tab_edad,
  variables_nuevas   = eval_nuevas,
  interacciones      = tab_inter,
  sustitucion        = tab_sustitucion,
  cortes_bisagra     = tab_cortes,
  sombras_cart       = tab_cart,
  sombras_rf         = tab_rf,
  sombras_gbm        = tab_gbm,
  filtros            = filtros,
  consenso           = consenso), file.path("datos", "04_info_feature.xlsx"))
