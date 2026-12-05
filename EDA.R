# 0. Librerías y lectura ------------------------------------------------------
library(dplyr)
library(tidyr)
library(ggplot2)
# Se usan también naniar, car y skimr (install.packages(...) si faltan)

train <- read.csv("datos/train.csv", fileEncoding = "UTF-8")
test  <- read.csv("datos/test.csv",  fileEncoding = "UTF-8")

datos_conjunto <- bind_rows(train = train, test = test, .id = "conjunto")

# Variable respuesta: la que está en train pero no en test.
# Si sale vacío o hay más de una, fijarla a mano: var_resp <- "nombre"
var_resp <- setdiff(names(train), names(test))
var_resp
stopifnot(length(var_resp) == 1)

# Posibles identificadores (enteros o texto con un valor distinto por fila).
# No son predictores: se excluyen del análisis.
var_id <- names(train)[sapply(train, function(x)
  (is.integer(x) || is.character(x)) && n_distinct(x) == nrow(train))]
var_id <- setdiff(var_id, var_resp)
var_id

# 1. Estructura general -------------------------------------------------------
dim(train); dim(test)
str(train)

# 2. Vacíos "" en las categóricas ---------------------------------------------
# read.csv convierte las celdas vacías en NA solo en columnas numéricas;
# en las de texto se quedan como "". Las revisamos ANTES de recodificar.
var_texto <- setdiff(names(train)[sapply(train, is.character)], c(var_resp, var_id))
es_vacio  <- function(x) !is.na(x) & trimws(x) == ""

## 2.1 Cuántos vacíos hay en train y en test (% por variable)
vacios <- datos_conjunto %>%
  group_by(conjunto) %>%
  summarise(across(all_of(var_texto), ~ round(100 * mean(es_vacio(.x)), 2))) %>%
  pivot_longer(-conjunto, names_to = "variable", values_to = "pct_vacio") %>%
  pivot_wider(names_from = conjunto, values_from = pct_vacio) %>%
  filter(train > 0 | test > 0) %>%
  arrange(desc(train))
vacios

## ¿El vacío se relaciona con la respuesta? (solo train)
# Si la proporción de clases cambia mucho entre vacío / no vacío, el vacío
# es informativo y conviene conservarlo como categoría.
for (v in vacios$variable) {
  cat("\n====", v, "====\n")
  print(round(prop.table(table(vacio = es_vacio(train[[v]]), train[[var_resp]]), 1), 3))
}

## ¿Los vacíos van juntos en las mismas filas? (registros incompletos)
n_vacios_fila <- rowSums(sapply(train[vacios$variable], es_vacio))
table(n_vacios_fila)

## 2.2 Recodificación: "" -> NA y texto -> factor
# Decisión: los vacíos se tratan como NA, no como categoría propia.
# Motivo (ver 2.1): ~6 % en cada variable, igual en train y test, y la tasa de
# divorcio es la misma con y sin dato: el NA no se asocia a la respuesta, no es
# informativo. Que además sea MCAR se comprueba en 4.2.
# Se aplica al conjunto para que train y test se traten igual.
# La respuesta y los IDs no se tocan.
datos_conjunto <- datos_conjunto %>%
  mutate(across(all_of(var_texto), ~ factor(na_if(trimws(.x), ""))))

# Orden lógico de las ordinales (por defecto R las ordena alfabéticamente)
ordenes <- list(
  marriage_number      = c("Primer matrimonio", "Segundo matrimonio", "Tercer matrimonio"),
  education_level      = c("Menos que secundaria", "Secundaria",
                           "Estudios universitarios incompletos", "Grado universitario", "Posgrado"),
  religious_attendance = c("Nunca", "Raramente", "Mensualmente", "Semanalmente")
)
for (v in names(ordenes)) {
  # si algún nivel no está en la lista, factor() lo convertiría en NA sin avisar
  stopifnot(all(as.character(na.omit(datos_conjunto[[v]])) %in% ordenes[[v]]))
  datos_conjunto[[v]] <- factor(datos_conjunto[[v]], levels = ordenes[[v]])
}

# Objetos de trabajo ya recodificados
predictoras <- setdiff(names(datos_conjunto), c("conjunto", var_resp, var_id))
var_num <- predictoras[sapply(datos_conjunto[predictoras], is.numeric)]
var_cat <- predictoras[sapply(datos_conjunto[predictoras], is.factor)]

tr <- datos_conjunto %>% filter(conjunto == "train")
te <- datos_conjunto %>% filter(conjunto == "test")

# 3. Ficha de variables -------------------------------------------------------
# clase      : tipo con el que R guarda la variable (¿tiene sentido?)
# n_valores  : valores distintos sin contar NA (1 = constante; pocos en una
#              numérica = posible categórica; muchos en una categórica = agrupar)
# pct_NA     : % de NA (numéricas y categóricas: los "" ya son NA)
# Se calcula sobre el conjunto porque solo describe estructura.
tabla_vars <- data.frame(
  variable    = predictoras,
  clase       = sapply(datos_conjunto[predictoras], function(x) class(x)[1]),
  n_valores   = sapply(datos_conjunto[predictoras], n_distinct, na.rm = TRUE),
  pct_NA      = round(100 * colMeans(is.na(datos_conjunto[predictoras])), 2),
  row.names   = NULL
)
tabla_vars

# Numéricas con pocos valores distintos: ¿en realidad son categóricas?
sospechosas_factor <- tabla_vars %>%
  filter(clase %in% c("integer", "numeric"), n_valores <= 10)
sospechosas_factor
# n_children tiene solo 7 valores (0-6), pero es un conteo: se deja numérica.

# 4. Calidad de los datos -----------------------------------------------------
## 4.1 NA por variable y conjunto (¿test tiene más faltantes que train?)
na_por_var <- datos_conjunto %>%
  group_by(conjunto) %>%
  summarise(across(all_of(predictoras), ~ round(100 * mean(is.na(.x)), 2))) %>%
  pivot_longer(-conjunto, names_to = "variable", values_to = "pct_NA") %>%
  pivot_wider(names_from = conjunto, values_from = pct_NA) %>%
  arrange(desc(train))
na_por_var %>% filter(train > 0 | test > 0)

## ¿Faltar el dato se relaciona con la respuesta? (decide si crear falta_X)
# Solo numéricas: las categóricas ya se miraron en 2.1
for (v in intersect(na_por_var$variable[na_por_var$train > 0], var_num)) {
  cat("\n====", v, "====\n")
  print(round(prop.table(table(falta = is.na(tr[[v]]), tr[[var_resp]]), 1), 3))
}

## 4.2 Mecanismo de los faltantes: ¿son MCAR? ---------------------------------
# MCAR = que falte un dato no depende de nada: ni de otras variables ni de su
# propio valor. Si se cumple, imputar no introduce sesgo y cualquier método vale.
#  - Numéricas: test de Little. Compara las medias de cada patrón de NA
#    suponiendo normalidad multivariante, así que no admite categóricas.
#  - Categóricas: no hay un test equivalente --> se comprueba con gráficos y
#    con lógica (apartados b-f), que además sirven de apoyo para las numéricas.
# Se usan las predictoras de train + test (se imputarán juntas). La relación
# del NA con la respuesta ya se vio en 2.1 y 4.1.
X_na   <- datos_conjunto[predictoras]
var_na <- predictoras[colSums(is.na(X_na)) > 0]
M_na   <- is.na(X_na[var_na])           # matriz de indicadores (TRUE = falta)
p_na   <- mean(M_na)                    # % global de NA en esas variables

cramer_v <- function(x, y) {            # también se usa en la sección 8
  t <- table(x, y)
  chi <- suppressWarnings(chisq.test(t, correct = FALSE))$statistic
  as.numeric(sqrt(chi / (sum(t) * (min(dim(t)) - 1))))
}

### a) Numéricas: test de Little (H0: MCAR)
naniar::mcar_test(X_na[var_num])
# Resultado: estadístico 6236, gl = 6299, p = 0.71 (585 patrones). No se
# rechaza MCAR. Con n = 45000 el test es muy potente, así que es un indicio
# fuerte. (Solo con train: p = 0.68.)

### b) Lógica: ¿cuántos NA tiene cada variable?
table(n_NA = colSums(M_na))
setdiff(predictoras, var_na)            # variables sin ningún NA
# Resultado: las 18 variables con NA tienen exactamente 2700 (6,00 % de 45000),
# y marriage_number, child_before_marriage y years_married ninguno. En una
# encuesta real cada pregunta tendría su propio % (las delicadas, como los
# ingresos, más). Un 6 % exacto en todas indica que los NA se generaron
# borrando al azar un 6 % de cada columna: MCAR por construcción.

# Mapa de NA (gráfico de clase) sobre una muestra: si fueran MAR/MNAR se
# verían bloques o franjas; aquí los NA salen dispersos.
set.seed(123)
naniar::vis_miss(X_na[sample(nrow(X_na), 1000), ])

### c) ¿El NA de una variable se relaciona con el NA de otra?
# Si cada variable pierde su 6 % de forma independiente, el nº de NA por fila
# sigue una Binomial(18, 0.06). Se compara lo observado con lo esperado.
n_na_fila <- rowSums(M_na)
data.frame(n_na = 0:max(n_na_fila)) %>%
  mutate(Observado = as.numeric(table(factor(n_na_fila, levels = n_na))),
         Esperado  = nrow(M_na) * dbinom(n_na, ncol(M_na), p_na)) %>%
  pivot_longer(-n_na, names_to = "tipo", values_to = "filas") %>%
  ggplot(aes(x = factor(n_na), y = filas, fill = tipo)) +
  geom_col(position = "dodge") +
  scale_fill_manual(values = c(Esperado = "grey70", Observado = "steelblue")) +
  labs(title = "Nº de NA por fila: observado vs independencia (binomial)",
       x = "Nº de NA en la fila", y = "Filas", fill = NULL) +
  theme_minimal()

cor_na <- cor(M_na * 1); diag(cor_na) <- NA
round(max(abs(cor_na), na.rm = TRUE), 3)   # correlación máxima entre indicadores
# Resultado: observado y esperado coinciden (p. ej. 14861 vs 14775 filas
# completas, 16761 vs 16975 con 1 NA) y la correlación entre indicadores de NA
# es como mucho 0.013: los NA de cada variable son independientes entre sí.

### d) ¿El % de NA cambia según la categoría? (categóricas como posible causa)
# Para cada categórica y nivel: % de NA de cada una de las otras variables.
# Con MCAR todos los puntos rondan el 6 % (línea roja). En un nivel con n
# filas el ruido esperado es ± 2·sqrt(0.06·0.94/n): ± 1 punto con n = 2400.
pct_na_nivel <- bind_rows(lapply(var_cat, function(v)
  bind_rows(lapply(setdiff(var_na, v), function(w)
    data.frame(categorica = v, nivel = X_na[[v]], falta = M_na[, w]) %>%
      filter(!is.na(nivel)) %>%
      group_by(categorica, nivel) %>%
      summarise(pct_na = 100 * mean(falta), n = n(), .groups = "drop") %>%
      mutate(variable = w)))))

ggplot(pct_na_nivel, aes(x = nivel, y = pct_na)) +
  geom_jitter(width = 0.15, alpha = 0.6, colour = "steelblue") +
  geom_hline(yintercept = 100 * p_na, linetype = "dashed", colour = "red") +
  facet_wrap(~ categorica, scales = "free_x") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  labs(title = "% de NA de cada variable según el nivel de cada categórica",
       x = NULL, y = "% NA")

# Apoyo numérico: chi-cuadrado (NA de la variable vs niveles de la categórica)
# con Bonferroni por los 121 contrastes, y V de Cramér como tamaño del efecto
tests_na_cat <- expand.grid(variable = var_na, categorica = var_cat,
                            stringsAsFactors = FALSE) %>%
  filter(variable != categorica) %>%
  rowwise() %>%
  mutate(p = chisq.test(table(M_na[, variable], X_na[[categorica]]))$p.value,
         V = cramer_v(M_na[, variable], X_na[[categorica]])) %>%
  ungroup() %>%
  mutate(p_bonf = p.adjust(p, "bonferroni")) %>%
  arrange(p)
head(tests_na_cat, 5)
round(max(tests_na_cat$V), 3)
# Resultado: solo 1 de 121 contrastes es significativo tras Bonferroni
# (NA de education_level según marriage_number: 6,2 % en el primero vs 5,1 %
# en el segundo, V = 0.019). Es una diferencia de 1 punto, sin explicación
# lógica, y como mucho sería MAR respecto a una variable completa que MICE
# usa al imputar, así que no sesga la imputación. El resto, V < 0.02.

### e) ¿Los valores de las numéricas cambian cuando falta otra variable?
# Para cada variable con NA (también las categóricas) se compara la media de
# cada numérica entre filas con NA y sin NA, en desviaciones típicas
# (diferencia estandarizada, DE). |DE| < 0.1 = diferencia despreciable.
de_na <- bind_rows(lapply(var_na, function(w)
  bind_rows(lapply(setdiff(var_num, w), function(v) {
    x <- X_na[[v]]; m <- M_na[, w]
    data.frame(variable = w, numerica = v,
               de = (mean(x[m], na.rm = TRUE) - mean(x[!m], na.rm = TRUE)) /
                 sd(x, na.rm = TRUE))
  }))))

ggplot(de_na, aes(x = de, y = variable)) +
  annotate("rect", xmin = -0.1, xmax = 0.1, ymin = -Inf, ymax = Inf, alpha = 0.15) +
  geom_vline(xintercept = 0, colour = "grey40") +
  geom_point(alpha = 0.6, colour = "steelblue") +
  labs(title = "Numéricas: diferencia de medias (en DE) entre filas con y sin NA",
       subtitle = "Franja gris: |DE| < 0.1 (despreciable)",
       x = "Diferencia estandarizada", y = "Variable con NA") +
  coord_cartesian(xlim = c(-0.15, 0.15)) +
  theme_minimal()
round(max(abs(de_na$de)), 3)
# Resultado: todas |DE| <= 0.05 (muy por debajo de 0.1). Tener un NA en cualquier variable (numérica o
# categórica) no cambia los valores de las demás.

### f) MNAR: ¿falta el dato por su propio valor? (no se puede contrastar)
# El valor no observado no se conoce, así que se razona con variables
# relacionadas (si fuera MNAR, se notaría en ellas):
#  - Ingresos: si los hogares ricos los ocultaran, las filas sin ingresos
#    tendrían menos estrés financiero (ρ = -0.43 con ingresos) y más estudios.
tapply(X_na$financial_stress, M_na[, "household_income_usd"], mean, na.rm = TRUE)
round(100 * prop.table(table(falta = M_na[, "household_income_usd"],
                             X_na$education_level), 1), 1)
#  - n_children: si se dejara en blanco al no tener hijos, cambiaría el % con
#    hijo antes del matrimonio.
round(100 * prop.table(table(falta = M_na[, "n_children"],
                             X_na$child_before_marriage), 1), 1)
#  - age_at_marriage: muy ligada al número de matrimonio (η² = 0.36).
round(100 * prop.table(table(falta = M_na[, "age_at_marriage"],
                             X_na$marriage_number), 1), 1)
# Resultado: estrés 5.22 (NA) vs 5.18 (observado); mismo reparto de estudios;
# hijo antes 19.3 % vs 18.9 %; primer matrimonio 74.1 % vs 75.0 %. Ningún
# indicio de MNAR.

# Conclusión 4.2: los NA son MCAR. Little no lo rechaza en las numéricas y,
# en las categóricas, el % de NA no depende de ninguna variable (c-e) ni hay
# señales de MNAR (f). Además, el 6 % exacto por columna apunta a NA generados
# al azar. Por tanto, imputar es válido y el método se elige por precisión y
# conservación de la distribución (Preprocesado.R).

## 4.3 Gráfico de faltantes (NA en numéricas y categóricas)
tabla_vars %>%
  filter(pct_NA > 0) %>%
  ggplot(aes(x = reorder(variable, pct_NA), y = pct_NA,
             fill = if_else(clase == "factor", "Categórica", "Numérica"))) +
  geom_col() + coord_flip() +
  labs(x = NULL, y = "% faltante", fill = NULL,
       title = "Datos faltantes por variable") +
  theme_minimal()

## 4.4 Duplicados (sin contar el ID)
sum(duplicated(tr[predictoras]))
sum(duplicated(te[predictoras]))

## 4.5 Rangos y formato según el diccionario --------------------------------
# metadata_diccionario_variables.xlsx: rango esperado de cada numérica
rangos <- data.frame(
  variable = c("age_at_marriage", "age_gap_years", "years_married",
               "household_income_usd", "financial_stress", "criticism", "contempt",
               "defensiveness", "stonewalling", "repair_attempt_success",
               "positive_negative_ratio", "n_children",
               "conflict_frequency_weekly", "shared_activities_weekly"),
  min = c(16, 0, 0, 0, rep(0, 6), 0, 0, 0, 0),
  max = c(Inf, Inf, Inf, Inf, rep(10, 6), Inf, Inf, Inf, Inf),
  min_estricto = c(FALSE, FALSE, TRUE, FALSE, rep(FALSE, 6), TRUE, FALSE, FALSE, FALSE))
rangos$fuera_de_rango <- sapply(seq_len(nrow(rangos)), function(i) {
  x <- datos_conjunto[[rangos$variable[i]]]
  bajo <- if (rangos$min_estricto[i]) x <= rangos$min[i] else x < rangos$min[i]
  sum(bajo | x > rangos$max[i], na.rm = TRUE)
})
rangos

# Variables que deben ser enteras: nº de valores con decimales
enteras <- c("age_at_marriage", "age_gap_years", "household_income_usd",
             "n_children", "conflict_frequency_weekly", "shared_activities_weekly")
sapply(datos_conjunto[enteras], function(x) sum(x %% 1 != 0, na.rm = TRUE))

# ID: formato MARRIAGE_ + 8 dígitos y sin IDs repetidos entre train y test
all(grepl("^MARRIAGE_[0-9]{8}$", datos_conjunto[[var_id]]))
length(intersect(tr[[var_id]], te[[var_id]]))
# Resultado: ningún valor fuera de rango, ninguna entera con decimales, todos
# los ID con el formato correcto y ninguno compartido entre train y test.

# 5. Variable respuesta (solo train) ------------------------------------------
y <- tr[[var_resp]]
resp_cat <- !(is.numeric(y) && n_distinct(y) > 10)

if (!resp_cat) {
  print(summary(y))
  ggplot(tr, aes(x = .data[[var_resp]])) +
    geom_histogram(bins = 30, fill = "steelblue", colour = "white") +
    labs(title = paste("Distribución de", var_resp)) + theme_minimal()
} else {
  tr[[var_resp]] <- as.factor(y)
  print(table(tr[[var_resp]], useNA = "ifany"))
  print(round(100 * prop.table(table(tr[[var_resp]])), 2))  # ¿desbalanceo?
  ggplot(tr, aes(x = .data[[var_resp]])) +
    geom_bar(fill = "steelblue") +
    labs(title = paste("Distribución de", var_resp)) + theme_minimal()
}

# 6. Univariante: numéricas ---------------------------------------------------
# Descriptivas con train (guían transformaciones y tratamiento de outliers).
asimetria <- function(x) { x <- na.omit(x); mean((x - mean(x))^3) / sd(x)^3 }
pct_outliers <- function(x) {
  q <- quantile(x, c(.25, .75), na.rm = TRUE); r <- 1.5 * diff(q)
  round(100 * mean(x < q[1] - r | x > q[2] + r, na.rm = TRUE), 2)
}

desc_num <- tr %>%
  summarise(across(all_of(var_num), list(
    media = ~ mean(.x, na.rm = TRUE), sd = ~ sd(.x, na.rm = TRUE),
    min = ~ min(.x, na.rm = TRUE), mediana = ~ median(.x, na.rm = TRUE),
    max = ~ max(.x, na.rm = TRUE), asim = asimetria, pct_out = pct_outliers
  ), .names = "{.col}__{.fn}")) %>%
  pivot_longer(everything(), names_to = c("variable", ".value"), names_sep = "__") %>%
  mutate(across(where(is.numeric), ~ round(.x, 3)))
desc_num
# |asim| > 1: muy asimétrica, candidata a transformación (log, sqrt...)

# pct_out usa la regla 1,5·IQR, pensada para variables continuas y simétricas.
# En conteos (n_children: los "outliers" son 4-6 hijos) y en variables asimétricas
# el % se infla; en estas últimas se recalcula en escala log:
sapply(tr[c("household_income_usd", "positive_negative_ratio", "years_married")],
       function(x) pct_outliers(log(x)))
#Resultado: el % baja de 5,01 a 0,80 (income), de 5,10 a 0,77 (ratio) y de 4,31 a 1,29 (years_married).

# Varianza nula (constantes en train)
desc_num %>% filter(sd == 0 | is.na(sd))

# Densidades train vs test (comprobación de coherencia)
datos_conjunto %>%
  select(conjunto, all_of(var_num)) %>%
  pivot_longer(-conjunto) %>%
  ggplot(aes(x = value, fill = conjunto)) +
  geom_density(alpha = 0.4, na.rm = TRUE) +
  facet_wrap(~ name, scales = "free") +
  labs(title = "Numéricas: train vs test", x = NULL) + theme_minimal()

tr %>%
  select(all_of(var_num)) %>%
  pivot_longer(everything()) %>%
  ggplot(aes(y = value)) + geom_boxplot(na.rm = TRUE) +
  facet_wrap(~ name, scales = "free") +
  labs(title = "Boxplots (outliers) - train", y = NULL) + theme_minimal()


# 7. Univariante: categóricas -------------------------------------------------
# % de cada nivel en train y test (NA incluido para ver su peso)
for (v in var_cat) {
  cat("\n====", v, "====\n")
  print(round(100 * prop.table(table(datos_conjunto[[v]], datos_conjunto$conjunto,
                                     useNA = "ifany"), 2), 2))
}

# Niveles raros (< 1 % en train): candidatos a agruparse
niveles_raros <- lapply(var_cat, function(v) {
  p <- prop.table(table(droplevels(tr[[v]]))); names(p)[p < 0.01]
})
names(niveles_raros) <- var_cat
Filter(length, niveles_raros)

# Chi-cuadrado train vs test por categórica (p grande = misma distribución)
chi_tt <- sapply(var_cat, function(v)
  chisq.test(table(datos_conjunto[[v]], datos_conjunto$conjunto))$p.value)
round(sort(p.adjust(chi_tt, "bonferroni")), 3)
#Resultado: sin ajustar todas p > 0,13; con Bonferroni, ninguna diferencia:
# las distribuciones son iguales.

# 8. Bivariante con la respuesta (solo train) --------------------------------
# Ranking de asociación de cada predictora con la respuesta (tamaño del efecto):
#  - numéricas:   AUC univariante (0,56 pequeño, 0,64 medio, 0,71 grande)
#  - categóricas: V de Cramér     (0,10 pequeño, 0,30 medio, 0,50 grande)
trd <- droplevels(tr)

cramer_v <- function(x, y) {
  t <- table(x, y)
  chi <- suppressWarnings(chisq.test(t, correct = FALSE))$statistic
  as.numeric(sqrt(chi / (sum(t) * (min(dim(t)) - 1))))
}

# AUC univariante: P(valor de un divorciado > valor de un no divorciado).
# 0,5 = no discrimina; < 0,5 = a más valor, menos divorcio. Ignora los NA.
auc_uni <- function(x, y) {
  ok <- !is.na(x); r <- rank(x[ok]); y <- y[ok]
  n1 <- sum(y == 1); n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
y01 <- as.numeric(as.character(tr[[var_resp]]))   # respuesta 0/1 numérica


# Categóricas: V de Cramér con la respuesta
asociacion <- data.frame(
  variable = var_cat,
  v_cramer = round(sapply(var_cat, function(v) cramer_v(trd[[v]], trd[[var_resp]])), 3),
  row.names = NULL) %>%
  arrange(desc(v_cramer))
asociacion

#numericas
auc_num <- data.frame(variable = var_num,
                      auc = sapply(var_num, function(v) auc_uni(tr[[v]], y01)),
                      row.names = NULL) %>%
  mutate(fuerza = abs(auc - 0.5),
         direccion = if_else(auc > 0.5, "más valor -> más divorcio", "más valor -> menos divorcio"),
         auc = round(auc, 3)) %>%
  arrange(desc(fuerza))
auc_num

if (resp_cat) {
  # print(): dentro de un if solo se dibuja automáticamente el último gráfico
  print(trd %>% select(all_of(c(var_resp, var_num))) %>%
    pivot_longer(-all_of(var_resp)) %>%
    ggplot(aes(x = .data[[var_resp]], y = value, fill = .data[[var_resp]])) +
    geom_boxplot(na.rm = TRUE, show.legend = FALSE) +
    facet_wrap(~ name, scales = "free_y") +
    labs(title = paste("Numéricas según", var_resp), x = NULL, y = NULL) +
    theme_minimal())
  
  # Incluye NA como una barra más: se ve si faltar el dato cambia la respuesta
  if (length(var_cat) > 0) {
    trd %>% select(all_of(c(var_resp, var_cat))) %>%
      pivot_longer(-all_of(var_resp)) %>%
      ggplot(aes(x = value, fill = .data[[var_resp]])) +
      geom_bar(position = "fill") +
      facet_wrap(~ name, scales = "free_x") +
      theme_minimal() +
      theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
      labs(title = paste("Proporción de", var_resp, "por categoría"),
           x = NULL, y = "Proporción")
  }
} else {
  trd %>% select(all_of(c(var_resp, var_num))) %>%
    pivot_longer(-all_of(var_resp)) %>%
    ggplot(aes(x = value, y = .data[[var_resp]])) +
    geom_point(alpha = 0.3, na.rm = TRUE) +
    geom_smooth(se = FALSE, na.rm = TRUE) +
    facet_wrap(~ name, scales = "free_x") + theme_minimal()
}

library(splines)
# auc_lin   : AUC tomando la variable tal cual (relación monótona)
# auc_tramos: AUC usando la tasa de divorcio de su decil (capta formas en U)
# p_no_lineal: test de razón de verosimilitudes, logística lineal vs spline
no_lineal <- bind_rows(lapply(var_num, function(v) {
  d <- data.frame(x = tr[[v]], y = y01) %>% filter(!is.na(x))
  tramo <- cut(d$x, unique(quantile(d$x, seq(0, 1, 0.1))), include.lowest = TRUE)
  auc_lin    <- max(auc_uni(d$x, d$y), 1 - auc_uni(d$x, d$y))
  auc_tramos <- auc_uni(ave(d$y, tramo), d$y)
  p_lrt <- anova(glm(y ~ x, binomial, d), glm(y ~ ns(x, 4), binomial, d),
                 test = "LRT")$`Pr(>Chi)`[2]
  data.frame(variable = v, auc_lin = round(auc_lin, 3), auc_tramos = round(auc_tramos, 3),
             ganancia = round(auc_tramos - auc_lin, 3), p_no_lineal = signif(p_lrt, 2))
})) %>% arrange(desc(ganancia))
no_lineal

# Gráfico: tasa de divorcio por deciles de cada numérica
tr %>% select(all_of(var_num), all_of(var_resp)) %>%
  pivot_longer(-all_of(var_resp)) %>% filter(!is.na(value)) %>%
  group_by(name) %>% mutate(tramo = ntile(value, 10)) %>%
  group_by(name, tramo) %>%
  summarise(x = median(value), tasa = mean(.data[[var_resp]] == "1"), .groups = "drop") %>%
  ggplot(aes(x, tasa)) + geom_point() + geom_line() +
  facet_wrap(~ name, scales = "free_x") +
  labs(title = "Tasa de divorcio por deciles", x = NULL, y = "% divorcio") + theme_minimal()

# 9. Correlación entre numéricas (solo train) --------------------------------
# Pares muy correlacionados = información redundante (multicolinealidad)
if (length(var_num) > 1) {
  M <- cor(tr[var_num], use = "pairwise.complete.obs", method = "spearman")
  
  print(as.data.frame(as.table(M)) %>%
          ggplot(aes(Var1, Var2, fill = Freq)) + geom_tile() +
          scale_fill_gradient2(limits = c(-1, 1)) +
          theme_minimal() +
          theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
          labs(title = "Correlaciones (Spearman)", x = NULL, y = NULL, fill = "rho"))
  
  pares_cor <- as.data.frame(as.table(M)) %>%
    filter(as.character(Var1) < as.character(Var2), abs(Freq) > 0.8) %>%
    arrange(desc(abs(Freq)))
  pares_cor
}

# Multicolinealidad: VIF -----------------------------------------------
library(car)

modelo_vif <- glm(
  as.formula(paste(var_resp, "~", paste(predictoras, collapse = " + "))),  data = tr,
  family = binomial
)

vif(modelo_vif) # Con factores da GVIF: comparar GVIF^(1/(2·Df)) con sqrt(5)
# Ojo: glm() usa solo las filas completas (~33 % de train). No hay multicolinealidad.

# Interpretación orientativa:
# VIF ≈ 1       -> sin multicolinealidad
# VIF 1-5       -> multicolinealidad baja/moderada
# VIF 5-10      -> multicolinealidad importante
# VIF > 10      -> multicolinealidad muy alta


# 9.2 Relación entre predictoras de distinto tipo (solo train) ---------------
# Útil para imputar: MICE predice cada variable a partir de las demás.
# Numérica vs categórica: η² (proporción de la varianza explicada por el factor)
eta2 <- function(x, g) {
  ok <- !is.na(x) & !is.na(g); x <- x[ok]; g <- g[ok]
  sum(tapply(x, g, function(z) length(z) * (mean(z) - mean(x))^2)) /
    sum((x - mean(x))^2)
}
tab_eta <- expand.grid(numerica = var_num, categorica = var_cat,
                       stringsAsFactors = FALSE) %>%
  rowwise() %>%
  mutate(eta2 = round(eta2(tr[[numerica]], tr[[categorica]]), 3)) %>%
  ungroup() %>%
  arrange(desc(eta2))
head(tab_eta, 6)

#Para MICE: las dos relaciones fuertes sí ayudan. Si age_at_marriage tiene NA, marriage_number es un buen predictor para imputarla, y lo mismo pasa entre ingresos y educación. Para el resto de variables, las categóricas casi no aportan, así que la imputación por MICE quedará cerca de la media o la moda condicional.
#Comparación de métodos: como la estructura es débil, es probable que MICE y una imputación simple (mediana o moda, con o sin indicador de NA) den un AUC parecido. Vale la pena compararlos en validación cruzada antes de dar por hecho que MICE es mejor.


# Categórica vs categórica: V de Cramér
pares_cat <- combn(var_cat, 2)
tab_vcat <- data.frame(var1 = pares_cat[1, ], var2 = pares_cat[2, ],
                       v = round(apply(pares_cat, 2, function(p)
                         cramer_v(tr[[p[1]]], tr[[p[2]]])), 3)) %>%
  arrange(desc(v))
head(tab_vcat, 6)
# Resultado: marriage_number explica el 36 % de la varianza de age_at_marriage
# y education_level el 9 % de household_income_usd; el resto de pares, casi
# nada. Varias sociodemográficas parecen generadas de forma independiente.

# 9.3 Dinámica de pareja: ¿un factor común? (solo train) ----------------------
# Las 8 variables del bloque "Dinámica de pareja" del diccionario
dinamica <- c("criticism", "contempt", "defensiveness", "stonewalling",
              "repair_attempt_success", "positive_negative_ratio",
              "conflict_frequency_weekly", "shared_activities_weekly")
d_din <- tr %>%
  select(all_of(dinamica), all_of(var_resp)) %>%
  na.omit() %>%
  mutate(positive_negative_ratio = log(positive_negative_ratio))  # muy asimétrica
pca_din <- prcomp(d_din[dinamica], scale. = TRUE)
summary(pca_din)$importance[, 1:3]
round(pca_din$rotation[, 1], 2)        # cargas de la PC1
auc_pc1 <- auc_uni(pca_din$x[, 1], as.numeric(as.character(d_din[[var_resp]])))
round(max(auc_pc1, 1 - auc_pc1), 3)    # AUC de la PC1 con la respuesta
# Resultado: la PC1 recoge ~30 % de la varianza (conflicto vs buena relación)
# y discrimina más que cualquier variable sola (AUC 0.77).

# 10. Train vs Test: ¿misma distribución? ------------------------------------
# Test de Kolmogorov-Smirnov por numérica: p pequeño = distribuciones distintas
ks_tt <- sapply(var_num, function(v)
  suppressWarnings(ks.test(tr[[v]], te[[v]])$p.value))
round(sort(p.adjust(ks_tt, "bonferroni")), 3)

ks_D <- sapply(var_num, function(v)
  suppressWarnings(ks.test(tr[[v]], te[[v]])$statistic))
round(sort(ks_D, decreasing = TRUE), 3)
#$D$ es pequeño (por ejemplo, menor que 0.05), la diferencia es irrelevante en la práctica aunque el p-valor sea bajo.
# Resultado: ningún p < 0.05 tras Bonferroni y D ≤ 0.017: misma distribución.

# 11. Faltantes por fila (TODAS las variables) --------------------------------
# En la 2.1 solo se cuentan los "" de las categóricas. Con todas las variables,
# ¿cuántas filas están completas? Esto decide entre eliminar filas o imputar.
falta_fila <- rowSums(is.na(tr[predictoras]))
table(falta_fila)
round(100 * mean(falta_fila == 0), 1)   # % de filas completas
# Solo ~33 % de filas completas --> eliminar filas con NA no es viable: imputar.
skimr::skim(datos_conjunto)   # install.packages("skimr") si no está instalado

# 12. Coherencia entre variables ----------------------------------------------
# Edad actual implícita = edad al casarse + años casados
edad_actual <- tr$age_at_marriage + tr$years_married
summary(edad_actual)
sum(edad_actual > 90, na.rm = TRUE)          # ¿valores poco creíbles?

# Menores de edad al casarse
sum(tr$age_at_marriage < 18, na.rm = TRUE)

# Hijo antes del matrimonio pero 0 hijos: ¿n_children cuenta solo los
# hijos del matrimonio, o es una incoherencia?
table(hijo_antes = tr$child_before_marriage, n_children = tr$n_children)

# a) n_children no se relaciona con la duración ni con la edad (ρ ≈ 0,00 en ambas)
cor(tr$n_children, tr[c("years_married", "age_at_marriage")],
    use = "complete.obs", method = "spearman")
# casos imposibles?: >= 4 hijos, <= 2 años casados y sin hijo previo
sum(tr$n_children >= 4 & tr$years_married <= 2 & tr$child_before_marriage == "No", na.rm = TRUE)

# b) ¿dos sueldos = más ingresos del hogar?
tr %>% group_by(both_employed) %>%
  summarise(mediana_ingresos = median(household_income_usd, na.rm = TRUE))

# c) posgrado y casado con <= 21 años
tr %>% group_by(education_level) %>%
  summarise(pct_edad_le21 = round(100 * mean(age_at_marriage <= 21, na.rm = TRUE), 1))


# 13. Valores en los límites de las escalas 0-10 ------------------------------
# Acumulación en 0 o 10 = posible efecto techo/suelo (o valores recortados)
escalas <- c("financial_stress", "criticism", "contempt", "defensiveness",
             "stonewalling", "repair_attempt_success")
tr %>%
  summarise(across(all_of(escalas),
                   list(pct_0   = ~ round(100 * mean(.x == 0,  na.rm = TRUE), 2),
                        pct_0.1 = ~ round(100 * mean(round(.x, 1) == 0.1, na.rm = TRUE), 2),
                        pct_9.9 = ~ round(100 * mean(round(.x, 1) == 9.9, na.rm = TRUE), 2),
                        pct_10  = ~ round(100 * mean(.x == 10, na.rm = TRUE), 2)),
                   .names = "{.col}__{.fn}")) %>%
  pivot_longer(everything(), names_to = c("variable", ".value"), names_sep = "__")
#Añade debajo los topes de las asimétricas:
topes <- c("household_income_usd", "positive_negative_ratio", "years_married")
sapply(tr[topes], function(x) c(n_en_min = sum(x == min(x, na.rm = TRUE), na.rm = TRUE),
                                n_en_max = sum(x == max(x, na.rm = TRUE), na.rm = TRUE)))
# 14. Categóricas: % de divorcio por nivel ------------------------------------
# (El ranking por AUC de las numéricas está en la sección 8)

# Categóricas: % de divorcio por nivel (más fácil de interpretar que la V)
for (v in var_cat) {
  cat("\n====", v, "====\n")
  print(round(100 * prop.table(table(tr[[v]], tr[[var_resp]]), 1), 1))
}

# 15. Transformaciones de las muy asimétricas ---------------------------------
# household_income_usd, positive_negative_ratio y years_married: asim > 1.5
tr %>%
  select(household_income_usd, positive_negative_ratio, years_married) %>%
  summarise(across(everything(), list(log  = ~ asimetria(log(.x)),
                                      sqrt = ~ asimetria(sqrt(.x)))))
# Elegir la transformación que deje la asimetría más cerca de 0
# years_married: ni log (-0,48) ni sqrt (0,62) la centran --> Box-Cox
lam <- car::powerTransform(tr$years_married)$lambda
lam; asimetria(car::bcPower(tr$years_married, lam))

# Conclusiones ----------------------------------------------------------------
  # Sin duplicados; rangos, enteros e ID coherentes con el diccionario (4.5)
  # Los "" de 5 categóricas se recodifican como NA (no son informativos)
  # ~6 % de NA (exactamente 2700) en 18 de las 21 predictoras, igual en train y test.
  #   Son MCAR (4.2): Little no lo rechaza en las numéricas (p = 0.71) y en las
  #   categóricas el % de NA no depende de ninguna variable (gráficos y lógica)
  # Solo ~33 % de filas completas: hay que imputar, no eliminar filas
  # Train y test tienen la misma distribución
  # Efecto medio: years_married, contempt, positive_negative_ratio,
  #   repair_attempt_success y criticism; el resto de dinámica, financial_stress
  #   e ingresos, efecto pequeño. age_at_marriage aporta de forma no lineal (en U)
  # Categóricas con efecto pequeño: educación, nº de matrimonio y asesoramiento
  #   prematrimonial. Sin aporte: age_gap_years, n_children, child_before_marriage,
  #   both_employed, cohabited_before y religious_attendance
  # Sin multicolinealidad (|ρ| < 0.8, GVIF bajo). Relaciones útiles para imputar:
  #   ingresos-estrés (ρ = -0.43), matrimonio-edad (η² = 0.36), educación-ingresos (η² = 0.09)
  # Las 8 de dinámica comparten un factor: PC1 (~30 %) con AUC 0.77
  # Muy asimétricas: log en ingresos y ratio; Box-Cox en years_married
  # Topes en ingresos y ratio; acumulación en 0 / 10 en contempt y repair_attempt_success
  # Incoherencias: child_before_marriage = "Sí" con n_children = 0

# 16. Guardar base para el siguiente script --------------------------------
# datos_conjunto contiene los cambios del EDA: "" -> NA, texto -> factor y
# orden de las ordinales. La respuesta sigue siendo 0/1 (NA en test).
dir.create("datos", showWarnings = FALSE)
saveRDS(datos_conjunto, file.path("datos", "01_datos_eda.rds"))

# Copia solo para consultar en Excel (NO se usa para leer en R)
write.csv(datos_conjunto, file.path("datos", "01_datos_eda.csv"),
          row.names = FALSE, na = "", fileEncoding = "UTF-8")
