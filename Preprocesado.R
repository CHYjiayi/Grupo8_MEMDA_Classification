# Preprocesado (I): tratamiento de valores faltantes ----------------------------
# Se prueban 26 métodos de imputación y se elige con dos criterios:
#  1. auditoría de la distribución (criterio de clase: la distribución de lo
#     imputado debe parecerse a la de los datos observados);
#  2. relaciones entre variables.
# Los cálculos se guardan en resultados_preprocesado/cache.

# 0. Configuración ---------------------------------------------------------------
n_nucleos     <- 3
valores_k     <- c(3, 5, 11, 25, 51)  # vecinos de kNN
tam_bloque    <- 2000                 # kNN por bloques de filas
maxit_cribado <- 5
maxit_final   <- 10
m_robustez    <- 5
m_max         <- 10
mf_ntree      <- 100
mf_maxiter    <- 10
semilla <- function(b) 2026 + b

carpeta_res   <- "resultados_preprocesado"
carpeta_cache <- file.path(carpeta_res, "cache")
dir.create(carpeta_cache, recursive = TRUE, showWarnings = FALSE)
archivo_log   <- normalizePath(file.path(carpeta_res, "registro.txt"), mustWork = FALSE)

# Además se usan scales, ranger, glmnet y naniar
library(dplyr)
library(tidyr)
library(ggplot2)
library(VIM)
library(mice)
library(missForest)
library(future.apply)

plan(multisession, workers = n_nucleos)
paquetes_nucleo <- c("dplyr", "VIM", "mice", "missForest")

registro <- function(...) {
  linea <- paste0(format(Sys.time(), "%d/%m %H:%M:%S"), "  ", paste0(...))
  message(linea)
  cat(linea, "\n", file = archivo_log, append = TRUE)
}

guardar <- function(g, nombre, ancho = 10, alto = 6) {
  ggsave(file.path(carpeta_res, paste0(nombre, ".png")), g, width = ancho, height = alto, dpi = 110)
  print(g)
  invisible(g)
}

t_inicio <- Sys.time()
registro("Inicio (", n_nucleos, " núcleos)")


# 1. Datos ---------------------------------------------------------------------
datos_conjunto <- readRDS(file.path("datos", "01_datos_eda.rds"))

var_resp <- "divorced"
var_id   <- "ID"
predictoras <- setdiff(names(datos_conjunto), c("conjunto", var_resp, var_id))

# Train y test se imputan juntos y sin la respuesta (test no la tiene y usarla
# filtraría información)
X     <- datos_conjunto[predictoras]
es_tr <- datos_conjunto$conjunto == "train"
y     <- datos_conjunto[[var_resp]][es_tr]

var_num <- predictoras[sapply(X, is.numeric)]
var_cat <- predictoras[sapply(X, is.factor)]
var_na  <- predictoras[colSums(is.na(X)) > 0]
num_na  <- intersect(var_num, var_na)
cat_na  <- intersect(var_cat, var_na)
bin_na  <- cat_na[sapply(X[cat_na], nlevels) == 2]
ord_na  <- cat_na[sapply(X[cat_na], nlevels) >  2]
ordinales <- c("marriage_number", "education_level", "religious_attendance")
var_log   <- c("household_income_usd", "positive_negative_ratio")   # muy asimétricas
list(numericas = num_na, binarias = bin_na, ordinales = ord_na)

# Resolución (paso) y rango de cada numérica: lo imputado debe respetarlos
paso_de <- function(x) {
  x <- x[!is.na(x)]
  for (p in c(1000, 100, 10, 1, 0.1, 0.01, 0.001))
    if (all(abs(x / p - round(x / p)) < 1e-6)) return(p)
  NA
}
paso  <- sapply(X[var_num], paso_de)
rango <- lapply(X[var_num], range, na.rm = TRUE)

# Redondea y acota lo imputado, deja los observados como estaban y mantiene
# tipos y niveles
ajustar <- function(Xi, entrada) {
  Xi <- as.data.frame(Xi)[predictoras]
  for (v in var_num) {
    na <- is.na(entrada[[v]])
    x  <- as.numeric(Xi[[v]])
    x[na] <- pmin(pmax(round(x[na] / paso[[v]]) * paso[[v]], rango[[v]][1]), rango[[v]][2])
    x[!na] <- entrada[[v]][!na]
    Xi[[v]] <- if (is.integer(X[[v]])) as.integer(round(x)) else x
  }
  for (v in var_cat) {
    x <- as.character(Xi[[v]])
    x[!is.na(entrada[[v]])] <- as.character(entrada[[v]][!is.na(entrada[[v]])])
    Xi[[v]] <- factor(x, levels = levels(X[[v]]))
  }
  Xi
}


# 2. Diagnóstico de los faltantes ------------------------------------------------
registro("2. Diagnóstico")

## 2.1 % de NA por variable y por fila
tabla_na <- data.frame(variable = predictoras, n_na = colSums(is.na(X)),
                       pct_na = round(100 * colMeans(is.na(X)), 2), row.names = NULL) %>%
  arrange(desc(pct_na))
tabla_na
guardar(ggplot(tabla_na, aes(reorder(variable, pct_na), pct_na)) +
          geom_col(fill = "steelblue") + coord_flip() +
          labs(title = "% de faltantes por variable (train + test)", x = NULL, y = "% NA") +
          theme_minimal(), "01_pct_na")

table(na_por_fila = rowSums(is.na(X)))
round(100 * mean(complete.cases(X)), 1)
# Resultado: 2 700 NA (6 %) en cada una de las 18 variables; solo el 33 % de
# las filas está completo, así que no se pueden eliminar filas.

## 2.2 Patrón de los faltantes
png(file.path(carpeta_res, "02_patron_na.png"), width = 1400, height = 800)
aggr(X[var_na], col = c("navyblue", "yellow"), numbers = FALSE, sortVars = TRUE,
     labels = var_na, cex.axis = 0.7, gap = 2, combined = FALSE,
     ylab = c("Proporción de NA", "Patrón"))
dev.off()

## 2.3 Mecanismo: test de Little (numéricas) y % de divorcio con y sin NA
naniar::mcar_test(X[num_na])

bind_rows(lapply(var_na, function(v) {
  na <- is.na(X[[v]][es_tr])
  data.frame(variable = v, pct_div_NA = 100 * mean(y[na]), pct_div_obs = 100 * mean(y[!na]),
             p_chi2 = suppressWarnings(chisq.test(table(na, y))$p.value))
})) %>% mutate(across(where(is.numeric), ~ round(.x, 3)))
# Resultado: Little p = 0.58 (no se rechaza MCAR) y el % de divorcio no cambia
# con el NA en ninguna variable (p > 0.05). Se puede imputar sin la respuesta.


# 3. Criterios de evaluación ------------------------------------------------------
# Se compara lo imputado (las 2 700 celdas que eran NA en cada variable) con lo
# observado (na.omit). No se compara la variable completa: contiene a los
# observados (no son muestras independientes) y los imputados son solo un 6 %.

## 3.1 Criterio 1: distribución
# Numéricas: test de Kolmogorov-Smirnov (D = máxima distancia entre las
# funciones de distribución acumuladas) y sd_rel = sd imputados / sd observados.
# Categóricas: distancia de variación total, VT = 1/2 suma |p_obs - p_imp|, y
# chi-cuadrado. conserva = p > 0.05 (KS o chi-cuadrado).
# Complemento (no entra en la regla): test t de Welch de igualdad de medias.
auditar <- function(Xi, base = X, vars = var_na) {
  bind_rows(lapply(vars, function(v) {
    na  <- is.na(base[[v]])
    obs <- base[[v]][!na]
    imp <- Xi[[v]][na]
    if (is.numeric(obs)) {
      ks  <- suppressWarnings(ks.test(as.numeric(imp), as.numeric(obs)))
      p_t <- tryCatch(t.test(as.numeric(imp), as.numeric(obs))$p.value, error = function(e) NA)
      data.frame(variable = v, tipo = "num", distancia = unname(ks$statistic),
                 p_valor = ks$p.value, sd_rel = sd(imp) / sd(obs),
                 media_obs = mean(obs), media_imp = mean(imp), p_t = p_t)
    } else {
      niv   <- levels(obs)
      t_obs <- table(factor(obs, niv))
      t_imp <- table(factor(as.character(imp), niv))
      tab   <- rbind(t_obs, t_imp)
      tab   <- tab[, colSums(tab) > 0, drop = FALSE]
      data.frame(variable = v, tipo = "cat",
                 distancia = 0.5 * sum(abs(prop.table(t_obs) - prop.table(t_imp))),
                 p_valor = suppressWarnings(chisq.test(tab)$p.value), sd_rel = NA,
                 media_obs = NA, media_imp = NA, p_t = NA)
    }
  })) %>% mutate(conserva = p_valor > 0.05)
}

# summary() de una variable: observados, solo imputados y variable completa
# (en las categóricas, % de cada nivel)
antes_despues <- function(Xi, v) {
  na <- is.na(X[[v]])
  if (is.numeric(X[[v]])) {
    round(rbind(observados = summary(X[[v]][!na]), imputados = summary(Xi[[v]][na]),
                completa = summary(Xi[[v]])), 3)
  } else {
    round(100 * rbind(observados = prop.table(table(X[[v]][!na])),
                      imputados = prop.table(table(factor(Xi[[v]][na], levels(X[[v]])))),
                      completa = prop.table(table(Xi[[v]]))), 1)
  }
}

## 3.2 Criterio 2: relaciones
# En las filas imputadas, correlación de Spearman con otra variable dividida
# por la correlación observada (ratio = 1: relación conservada).
pares <- data.frame(
  imputada = c("household_income_usd", "financial_stress", "age_at_marriage",
               "household_income_usd", "education_level"),
  otra     = c("financial_stress", "household_income_usd", "marriage_number",
               "education_level", "household_income_usd"))
pares$tipo <- ifelse(pares$imputada %in% var_num, "num", "cat")
codigo <- function(x) as.numeric(if (is.factor(x)) as.integer(x) else x)
pares$cor_obs <- mapply(function(a, b) cor(codigo(X[[a]]), codigo(X[[b]]),
                                           method = "spearman", use = "complete.obs"),
                        pares$imputada, pares$otra)
pares

relaciones <- function(Xi) {
  pares %>% mutate(cor_imp = mapply(function(a, b) {
    filas <- is.na(X[[a]])
    xa <- codigo(Xi[[a]][filas]); xb <- codigo(Xi[[b]][filas])
    if (sd(xa) == 0 || sd(xb) == 0) 0 else cor(xa, xb, method = "spearman")
  }, imputada, otra), ratio = cor_imp / cor_obs)
}


# 4. Métodos ---------------------------------------------------------------------

## 4.1 Univariantes: mediana / moda (referencia), media y valor observado al azar
moda <- function(x) names(which.max(table(x)))
imputar_univariante <- function(datos, tipo, semilla_b) {
  set.seed(semilla_b)
  out <- datos
  for (v in var_na) {
    na <- is.na(datos[[v]]); obs <- datos[[v]][!na]
    if (tipo == "aleatorio") {
      out[[v]][na] <- sample(obs, sum(na), replace = TRUE)
    } else if (is.numeric(obs)) {
      out[[v]][na] <- if (tipo == "media") mean(obs) else median(obs)
    } else {
      out[[v]][na] <- moda(obs)
    }
  }
  ajustar(out, datos)
}

## 4.2 kNN (VIM, distancia de Gower): mediana o moda de los k vecinos
# Por bloques de 2 000 filas, porque el coste crece con n^2.
imputar_knn <- function(datos, k) {
  set.seed(123)
  bloque <- sample(rep(seq_len(ceiling(nrow(datos) / tam_bloque)), length.out = nrow(datos)))
  out <- datos
  for (b in unique(bloque)) {
    d <- datos[bloque == b, ]
    d[var_cat] <- lapply(d[var_cat], as.character)
    imp <- as.data.frame(kNN(d, variable = var_na, k = k, numFun = median, imp_var = FALSE))
    for (v in var_cat) imp[[v]] <- factor(imp[[v]], levels = levels(X[[v]]))
    out[bloque == b, ] <- imp[predictoras]
  }
  ajustar(out, datos)
}

## 4.3 MICE
# Un método por tipo de variable:
#  - numéricas: pmm, norm, norm.predict, norm.boot, lasso.norm, cart, rf;
#    "+ log": ingresos y ratio se imputan en escala log;
#  - binarias: logreg (binomial), logreg.boot, lasso.logreg, cart, rf;
#  - ordinales: polr (ordinal), polyreg (multinomial), lda, cart, rf;
#    "+ log": las categóricas usan log(ingresos) y log(ratio) como predictoras.
# norm, norm.predict, norm.boot y lasso.norm se acotan al rango observado.
met_continuos <- c("norm", "norm.predict", "norm.boot", "lasso.norm")

metodo_mice <- function(num = "pmm", bin = "logreg", ord = "polr") {
  meth <- setNames(rep("", length(predictoras)), predictoras)
  meth[num_na] <- num; meth[bin_na] <- bin; meth[ord_na] <- ord
  meth
}

imputar_mice <- function(datos, cfg, semilla_b, maxit) {
  d <- datos
  d[ordinales] <- lapply(d[ordinales], function(x) factor(x, levels = levels(x), ordered = TRUE))
  meth <- cfg$meth[names(d)]
  meth[colSums(is.na(d)) == 0] <- ""
  if (isTRUE(cfg$log_num)) for (v in var_log) d[[v]] <- log(d[[v]])
  pred <- make.predictorMatrix(d)
  if (isTRUE(cfg$log_cat) && !isTRUE(cfg$log_num)) {
    nuevas <- c("log_income", "log_ratio")
    d$log_income <- log(d$household_income_usd)
    d$log_ratio  <- log(d$positive_negative_ratio)
    pred <- make.predictorMatrix(d)
    pred[, nuevas] <- 0
    pred[cat_na, nuevas] <- 1                 # las categóricas usan las log
    pred[cat_na, var_log] <- 0                # en lugar de las originales
    pred[nuevas, ] <- 0
    meth <- c(meth, log_income = "~I(log(household_income_usd))",
              log_ratio = "~I(log(positive_negative_ratio))")
  }
  post <- setNames(rep("", length(meth)), names(meth))
  for (v in names(meth)[meth %in% met_continuos]) {
    r <- range(d[[v]], na.rm = TRUE)
    post[v] <- sprintf("imp[[j]][, i] <- squeeze(imp[[j]][, i], c(%.10g, %.10g))", r[1], r[2])
  }
  imp <- mice(d, m = 1, maxit = maxit, method = meth, predictorMatrix = pred, post = post,
              seed = semilla_b, printFlag = FALSE)
  out <- complete(imp, 1)[predictoras]
  if (isTRUE(cfg$log_num)) for (v in var_log) out[[v]] <- exp(out[[v]])
  out[ordinales] <- lapply(out[ordinales], factor, ordered = FALSE)
  v_cad <- intersect(var_na, dimnames(imp$chainMean)[[1]])
  list(datos = ajustar(out, datos),
       cadenas = list(media = imp$chainMean[v_cad, , 1, drop = FALSE],
                      varianza = imp$chainVar[v_cad, , 1, drop = FALSE]),
       eventos = imp$loggedEvents)
}

## 4.4 missForest (con su error OOB por variable)
imputar_missforest <- function(datos, semilla_b) {
  d <- datos
  for (v in var_num) d[[v]] <- as.numeric(d[[v]])
  set.seed(semilla_b)
  mf <- missForest(d, ntree = mf_ntree, maxiter = mf_maxiter, variablewise = TRUE)
  oob <- setNames(mf$OOBerror, names(d))[var_na]
  oob[num_na] <- sqrt(oob[num_na]) / sapply(datos[num_na], sd, na.rm = TRUE)   # MSE -> NRMSE
  list(datos = ajustar(mf$ximp, datos), oob = oob)
}

## 4.5 Lista de métodos
# Dos barridos: se cambia el método de las numéricas con las categóricas fijas
# en logreg/polr, y el de las categóricas con las numéricas fijas en pmm.
corridas <- list()
corridas[["Mediana / moda"]] <- list(tipo = "univ", univ = "mediana")
corridas[["Media"]]          <- list(tipo = "univ", univ = "media")
corridas[["Aleatorio"]]      <- list(tipo = "univ", univ = "aleatorio")
for (k in valores_k) corridas[[paste0("kNN k=", k)]] <- list(tipo = "knn", k = k)
for (mn in c("pmm", "norm", "norm.predict", "norm.boot", "lasso.norm", "cart", "rf"))
  corridas[[paste("MICE", mn)]] <- list(tipo = "mice", meth = metodo_mice(num = mn))
corridas[["MICE pmm + log"]]  <- list(tipo = "mice", meth = metodo_mice(num = "pmm"),  log_num = TRUE)
corridas[["MICE norm + log"]] <- list(tipo = "mice", meth = metodo_mice(num = "norm"), log_num = TRUE)
pares_cat <- list(c("logreg", "polyreg"), c("logreg.boot", "polr"), c("lasso.logreg", "polr"),
                  c("logreg", "lda"), c("cart", "cart"), c("rf", "rf"))
for (p in pares_cat)
  corridas[[paste0("MICE ", p[1], "/", p[2])]] <- list(tipo = "mice", meth = metodo_mice(bin = p[1], ord = p[2]))
corridas[["MICE logreg/polr + log"]]    <- list(tipo = "mice", meth = metodo_mice(), log_cat = TRUE)
corridas[["MICE logreg/polyreg + log"]] <- list(tipo = "mice", meth = metodo_mice(ord = "polyreg"),
                                                log_cat = TRUE)
corridas[["missForest"]] <- list(tipo = "mf")
length(corridas)

metodos <- bind_rows(
  data.frame(ambito = "num",
             metodo = c("Mediana / moda", "Media", "Aleatorio", paste0("kNN k=", valores_k),
                        "MICE pmm", "MICE norm", "MICE norm.predict", "MICE norm.boot",
                        "MICE lasso.norm", "MICE cart", "MICE rf", "MICE pmm + log",
                        "MICE norm + log", "missForest")),
  data.frame(ambito = "cat",
             metodo = c("Mediana / moda", "Aleatorio", paste0("kNN k=", valores_k),
                        "MICE logreg/polr", paste0("MICE ", sapply(pares_cat, paste, collapse = "/")),
                        "MICE logreg/polr + log", "MICE logreg/polyreg + log", "missForest"))) %>%
  mutate(corrida = ifelse(metodo == "MICE logreg/polr", "MICE pmm", metodo),
         familia = case_when(grepl("^MICE", metodo) ~ "MICE", grepl("^kNN", metodo) ~ "kNN",
                             metodo == "missForest" ~ "missForest", TRUE ~ "univariante"))
stopifnot(all(metodos$corrida %in% names(corridas)))
table(metodos$ambito)

## 4.6 Ejecución en paralelo (cada resultado se guarda en la caché)
ejecutar_corrida <- function(nombre, datos, b, maxit) {
  cfg <- corridas[[nombre]]
  switch(cfg$tipo,
         univ = list(datos = imputar_univariante(datos, cfg$univ, semilla(b))),
         knn  = list(datos = imputar_knn(datos, cfg$k)),
         mice = imputar_mice(datos, cfg, semilla(b), maxit),
         mf   = imputar_missforest(datos, semilla(b)))
}
archivo_tarea <- function(t) file.path(carpeta_cache, paste0(
  gsub("[^A-Za-z0-9]+", "_", t$corrida), "__original__b", t$b, "__it", t$maxit, ".rds"))

ejecutar_tareas <- function(tareas, fase) {
  pendientes <- Filter(function(t) !file.exists(archivo_tarea(t)), tareas)
  coste <- vapply(pendientes, function(t) switch(corridas[[t$corrida]]$tipo,
                                                 mf = 4, knn = 2, mice = 3, univ = 0) * t$maxit,
                  numeric(1))
  pendientes <- pendientes[order(-coste)]
  registro(fase, ": ", length(tareas), " tareas (", length(pendientes), " pendientes)")
  if (length(pendientes) > 0) {
    invisible(future_lapply(pendientes, function(t) {
      t0 <- Sys.time()
      datos <- if (is.null(t$entrada)) X else t$entrada
      res <- tryCatch(ejecutar_corrida(t$corrida, datos, t$b, t$maxit),
                      error = function(e) { registro("  ERROR en ", t$corrida, " (base ", t$b, "): ",
                                                     conditionMessage(e))
                                            NULL })
      if (!is.null(res)) {
        saveRDS(res, archivo_tarea(t))
        registro("  terminada: ", t$corrida, " (base ", t$b, ") en ",
                 round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), " min")
      }
      NULL
    }, future.seed = TRUE, future.scheduling = Inf, future.packages = paquetes_nucleo))
  }
  lapply(tareas, function(t) if (file.exists(archivo_tarea(t))) readRDS(archivo_tarea(t)) else NULL)
}
tarea <- function(corrida, b = 1, maxit = maxit_cribado, entrada = NULL)
  list(corrida = corrida, b = b, maxit = maxit, entrada = entrada)


# 5. Cribado con una base (m = 1) --------------------------------------------------
# m = 1 basta para comparar métodos: cada base es un sorteo del mismo modelo de
# imputación y los criterios se calculan sobre una base, así que más bases no
# cambian su valor esperado, solo reducen el ruido. m importa al combinar bases
# (reglas de Rubin), y se estudia en la sección 8 con el método elegido. En la
# sección 7 se comprueba con los datos.
registro("5. Cribado")
res_cribado <- ejecutar_tareas(lapply(names(corridas), tarea), "Cribado")
salida <- setNames(res_cribado, names(corridas))
fallidas <- names(corridas)[sapply(salida, is.null)]
if (length(fallidas) > 0) registro("Corridas que han fallado (se excluyen): ", paste(fallidas, collapse = ", "))
metodos <- metodos %>% filter(!corrida %in% fallidas)


# 6. Resultados del cribado y decisión ---------------------------------------------
registro("6. Resultados del cribado")

## 6.1 Criterios por variable y método
aud_por_corrida <- lapply(salida[unique(metodos$corrida)], function(r) auditar(r$datos))
rel_por_corrida <- lapply(salida[unique(metodos$corrida)], function(r) relaciones(r$datos))

por_variable <- bind_rows(lapply(seq_len(nrow(metodos)), function(i) {
  m <- metodos[i, ]
  aud_por_corrida[[m$corrida]] %>% filter(tipo == m$ambito) %>%
    mutate(metodo = m$metodo, familia = m$familia, ambito = m$ambito)
}))

relaciones_metodo <- bind_rows(lapply(seq_len(nrow(metodos)), function(i) {
  m <- metodos[i, ]
  rel_por_corrida[[m$corrida]] %>% filter(tipo == m$ambito) %>% mutate(metodo = m$metodo, ambito = m$ambito)
}))

## 6.2 Resumen por método
# pct_conserva: % de variables que conservan la distribución (KS o chi-cuadrado);
# pct_media_igual: % de numéricas en las que el test t no rechaza la misma media;
# desv_relaciones: media de |ratio - 1|.
resumen <- por_variable %>%
  group_by(ambito, metodo, familia) %>%
  summarise(pct_conserva = 100 * mean(conserva), distancia = mean(distancia),
            sd_rel = mean(sd_rel), pct_media_igual = 100 * mean(p_t > 0.05),
            .groups = "drop") %>%
  left_join(relaciones_metodo %>% group_by(ambito, metodo) %>%
              summarise(desv_relaciones = mean(abs(ratio - 1)), .groups = "drop"),
            by = c("ambito", "metodo"))

# Error OOB de missForest (NRMSE en numéricas, % mal clasificados en categóricas)
if (!is.null(salida[["missForest"]]))
  print(round(salida[["missForest"]]$oob, 3))

## 6.3 Regla de decisión (numéricas y categóricas por separado)
#  1) se descartan los que no conservan la distribución en al menos la mitad de
#     las variables;
#  2) se descartan los que cambian las relaciones más de un 20 % de media;
#  3) entre los que quedan, el de menor distancia (D o VT).
decidir <- function(r) {
  r <- r %>% mutate(pasa_distribucion = pct_conserva >= 50,
                    pasa_relaciones = desv_relaciones <= 0.2,
                    candidato = pasa_distribucion & pasa_relaciones)
  cand <- r %>% filter(candidato)
  elegido <- if (nrow(cand) == 0) r$metodo[which.min(r$distancia)] else
    cand$metodo[which.min(cand$distancia)]
  r %>% mutate(elegido = metodo == elegido) %>%
    arrange(desc(candidato), distancia)
}
decision <- bind_rows(lapply(c("num", "cat"), function(a) decidir(resumen %>% filter(ambito == a))))
decision %>% mutate(across(where(is.numeric), ~ round(.x, 3))) %>% print(n = Inf, width = Inf)
elegido_num <- decision$metodo[decision$ambito == "num" & decision$elegido]
elegido_cat <- decision$metodo[decision$ambito == "cat" & decision$elegido]
registro("Elegidos: numéricas = ", elegido_num, "; categóricas = ", elegido_cat)

# Métodos elegidos, por variable: distribución y test t
por_variable %>%
  filter(metodo == ifelse(ambito == "num", elegido_num, elegido_cat)) %>%
  select(variable, metodo, distancia, p_valor, sd_rel, media_obs, media_imp, p_t) %>%
  mutate(across(where(is.numeric), ~ signif(.x, 3)))
# Resultado:
#  Numéricas: pasan los dos filtros pmm + log, pmm, cart y rf (conservan la
#  distribución en el 77-92 % de las variables, D ~0.02, y cambian las
#  relaciones menos de un 9 %). Se elige pmm + log, el de menor distancia
#  (D = 0.017), aunque pmm (0.018) y cart (0.019) quedan casi igual. norm,
#  norm.boot, lasso.norm y norm + log no conservan la distribución (0-31 % de
#  las variables). Los que imputan un valor central (mediana, media, kNN,
#  missForest, norm.predict) no la conservan en ninguna variable: reducen la
#  variabilidad (sd_rel 0-0.68) y deforman las relaciones. El aleatorio
#  conserva la distribución pero rompe las relaciones (0.95).
#  Categóricas: los modelos lineales (logreg, polr, polyreg, lda, lasso, con y
#  sin log) y cart conservan la distribución en las 5 variables (VT
#  0.008-0.011). logreg.boot/polr se queda fuera por las relaciones (0.23). Se
#  elige logreg/polr (VT = 0.008); polyreg da casi lo mismo (0.009) y polr es
#  el modelo más simple. Moda, kNN, missForest y rf no conservan la
#  distribución en ninguna variable.
#  Test t: los 4 candidatos numéricos no rechazan la igualdad de medias en
#  ninguna variable, pero missForest y norm.predict tampoco en el 77 %: el test
#  t solo mira la media y no detecta que estos métodos encogen la distribución.
#  Por eso es un complemento y la decisión se toma con KS.
#  Elegidos por variable: pmm + log conserva la distribución en 12 de las 13
#  numéricas (solo se rechaza en defensiveness, D = 0.030, p = 0.021), con
#  sd_rel 0.98-1.02 y la misma media (p_t 0.24-0.92). logreg/polr la conserva
#  en las 5 categóricas (VT 0.001-0.021).

## 6.4 Auditoría: antes (na.omit) frente a después, por variable y método
# "completa": la variable completa imputada; "imputados": solo lo imputado.
grafico_variable <- function(v, despues_es, lista_metodos, bases, titulo = v) {
  na    <- is.na(X[[v]])
  antes <- as.vector(na.omit(X[[v]]))
  a_valor <- function(x) if (is.factor(X[[v]])) as.character(x) else as.numeric(x)
  df <- bind_rows(lapply(lista_metodos, function(m) {
    Xi <- bases[[m]]
    despues <- if (despues_es == "completa") Xi[[v]] else Xi[[v]][na]
    bind_rows(data.frame(metodo = m, momento = "Antes (observados)", valor = a_valor(antes)),
              data.frame(metodo = m, momento = "Después de imputar", valor = a_valor(despues)))
  })) %>% mutate(metodo = factor(metodo, levels = lista_metodos))
  aud <- bind_rows(lapply(lista_metodos, function(m)
    auditar(bases[[m]], vars = v) %>% mutate(metodo = m)))
  etiquetas <- setNames(paste0(aud$metodo, "\n", ifelse(is.numeric(X[[v]]), "D", "VT"), " = ",
                               sprintf("%.3f", aud$distancia), ifelse(aud$conserva, "", " *")),
                        aud$metodo)
  if (is.factor(X[[v]]) || n_distinct(antes) <= 20) {
    if (is.factor(X[[v]])) df$valor <- factor(df$valor, levels = levels(X[[v]])) else
      df$valor <- factor(df$valor, levels = sort(unique(df$valor)))
    tab <- df %>% count(metodo, momento, valor, .drop = FALSE) %>%
      group_by(metodo, momento) %>% mutate(prop = n / sum(n)) %>% ungroup()
    g <- ggplot(tab, aes(valor, prop, fill = momento)) +
      geom_col(position = position_dodge(width = 0.8), width = 0.75) +
      scale_fill_manual(values = c("grey65", "steelblue"))
  } else {
    r <- range(df$valor)
    ancho <- if (diff(r) / paso[[v]] <= 100) paso[[v]] else diff(r) / 40
    g <- ggplot(df, aes(valor, y = after_stat(density * width), colour = momento)) +
      geom_freqpoly(binwidth = ancho, center = r[1], linewidth = 0.6) +
      scale_colour_manual(values = c("grey40", "steelblue"))
  }
  g + facet_wrap(~ metodo, ncol = 5, scales = "free_y", labeller = as_labeller(etiquetas)) +
    scale_y_continuous(labels = scales::percent) +
    labs(title = titulo, subtitle = paste0("Gris = antes (na.omit)  |  Azul = después: ",
                                           if (despues_es == "completa") "variable completa"
                                           else "solo los valores imputados",
                                           "  |  * = p < 0.05"),
         x = NULL, y = "Frecuencia relativa", fill = NULL, colour = NULL) +
    theme_minimal(base_size = 9) +
    theme(legend.position = "bottom", axis.text.x = element_text(angle = 30, hjust = 1))
}
bases_cribado <- lapply(setNames(metodos$corrida, metodos$metodo), function(cr) salida[[cr]]$datos)
for (modo in c("completa", "imputados")) {
  pdf(file.path(carpeta_res, paste0("03_auditoria_", modo, ".pdf")), width = 15, height = 11)
  for (v in var_na) {
    amb <- if (v %in% num_na) "num" else "cat"
    print(grafico_variable(v, modo, metodos$metodo[metodos$ambito == amb], bases_cribado))
  }
  dev.off()
}

## 6.5 Mapa de distancias (* = p < 0.05)
guardar(ggplot(por_variable, aes(factor(metodo, levels = unique(metodos$metodo)), variable,
                                 fill = distancia)) +
          geom_tile(colour = "white") +
          geom_text(aes(label = paste0(sprintf("%.2f", distancia), ifelse(conserva, "", "*"))), size = 2.4) +
          scale_fill_gradient(low = "white", high = "firebrick") +
          facet_wrap(~ ambito, ncol = 1, scales = "free",
                     labeller = as_labeller(c(num = "Numéricas: D de KS", cat = "Categóricas: VT"))) +
          labs(title = "Auditoría: distancia entre lo imputado y lo observado",
               subtitle = "* = p < 0.05 (no conserva la distribución)", x = NULL, y = NULL, fill = NULL) +
          theme_minimal(base_size = 9) + theme(axis.text.x = element_text(angle = 40, hjust = 1)),
        "04_mapa_distancias", ancho = 14, alto = 10)

## 6.6 Relaciones por método
guardar(ggplot(relaciones_metodo, aes(ratio, factor(metodo, levels = rev(unique(metodos$metodo))),
                                      colour = paste(imputada, "~", otra))) +
          annotate("rect", xmin = 0.8, xmax = 1.2, ymin = -Inf, ymax = Inf, alpha = 0.1) +
          geom_vline(xintercept = 1, linetype = "dashed") + geom_point(size = 2) +
          facet_wrap(~ ambito, scales = "free_y") +
          labs(title = "Relaciones: correlación en las filas imputadas / correlación observada",
               subtitle = "1 = relación conservada; franja = ±20 %", x = "Ratio", y = NULL,
               colour = "Par (imputada ~ otra)") +
          theme_minimal(base_size = 9) + theme(legend.position = "bottom"),
        "05_relaciones", ancho = 12, alto = 7)

## 6.7 Distribución frente a relaciones
guardar(ggplot(decision, aes(desv_relaciones, distancia, colour = candidato)) +
          geom_vline(xintercept = 0.2, linetype = "dashed", colour = "grey50") +
          geom_point(size = 2.5) +
          geom_text(aes(label = metodo), size = 2.3, vjust = -0.8, check_overlap = TRUE,
                    show.legend = FALSE) +
          geom_point(data = decision %>% filter(elegido), shape = 21, size = 5, colour = "black") +
          facet_wrap(~ ambito, scales = "free") +
          scale_colour_manual(values = c(`TRUE` = "steelblue", `FALSE` = "grey60"),
                              labels = c(`TRUE` = "pasa 1) y 2)", `FALSE` = "descartado")) +
          labs(title = "Distancia de la distribución frente a cambio en las relaciones",
               subtitle = "Abajo a la izquierda = mejor. Línea = 0.2. Círculo = método elegido",
               x = "Cambio en las relaciones (media de |ratio - 1|)", y = "Distancia (D o VT)",
               colour = NULL) +
          theme_minimal(), "06_distancia_vs_relaciones", ancho = 12, alto = 6)


# 7. Robustez: ¿basta m = 1 para elegir? -------------------------------------------
# Los 3 mejores métodos de MICE de cada tipo se repiten con 5 bases y se compara
# la variación de la distancia entre bases con la diferencia entre métodos.
registro("7. Robustez")
top3 <- decision %>% filter(familia == "MICE") %>% group_by(ambito) %>% slice_head(n = 3) %>%
  ungroup() %>% select(ambito, metodo) %>% left_join(metodos, by = c("ambito", "metodo"))
top3
corr_rob <- unique(top3$corrida)
tareas_rob <- unlist(lapply(corr_rob, function(cr) lapply(2:m_robustez, function(b) tarea(cr, b))),
                     recursive = FALSE)
res_rob <- ejecutar_tareas(tareas_rob, "Robustez")

robustez <- bind_rows(lapply(seq_len(nrow(top3)), function(i) {
  m <- top3[i, ]
  bind_rows(lapply(1:m_robustez, function(b) {
    res <- if (b == 1) salida[[m$corrida]] else
      res_rob[[which(sapply(tareas_rob, function(t) t$corrida == m$corrida && t$b == b))]]
    if (is.null(res)) return(NULL)
    aud <- auditar(res$datos) %>% filter(tipo == m$ambito)
    data.frame(ambito = m$ambito, metodo = m$metodo, base = b,
               distancia = mean(aud$distancia), pct_conserva = 100 * mean(aud$conserva))
  }))
})) %>% as_tibble()
robustez %>% mutate(across(where(is.numeric), ~ round(.x, 4))) %>% print(n = Inf)

robustez %>% group_by(ambito, metodo) %>%
  summarise(dist_media = mean(distancia), sd_dist_bases = sd(distancia),
            pct_conserva_medio = mean(pct_conserva), .groups = "drop") %>%
  group_by(ambito) %>%
  mutate(rango_dist_metodos = diff(range(dist_media))) %>%
  mutate(across(where(is.numeric), ~ round(.x, 4))) %>% print(width = Inf)

robustez %>% group_by(ambito, base) %>% summarise(mejor = metodo[which.min(distancia)], .groups = "drop") %>%
  count(ambito, mejor)
guardar(ggplot(robustez, aes(distancia, metodo, colour = factor(base))) +
          geom_point(size = 2.5, alpha = 0.8) + facet_wrap(~ ambito, scales = "free") +
          labs(title = "Robustez: distancia de los 3 mejores métodos de MICE en 5 bases",
               subtitle = "Cada punto es una base (semilla distinta)", x = "Distancia (D o VT)",
               y = NULL, colour = "Base") + theme_minimal(), "07_robustez", ancho = 11, alto = 5)
# Resultado: entre los 3 mejores de cada tipo, la distancia media cambia
# 0.0002-0.0003 de un método a otro, mientras que de una base a otra varía con
# sd 0.001-0.0035 (entre 3 y 17 veces más), y el mejor cambia según la base:
# están empatados. Los métodos descartados, en cambio, tienen distancias de
# 0.04 a 0.51 frente a ~0.02, muy por encima de esa variación. Con m = 1 se
# separan bien los métodos buenos de los malos; entre los finalistas cualquiera
# sería válido y se mantienen pmm + log y logreg/polr.
# El % de variables que conservan la distribución también cambia con la base
# (60-100 %), porque el p-valor de KS fluctúa alrededor de 0.05; por eso se usa
# solo como filtro y no para elegir entre los finalistas.


# 8. MICE final: m = 5 frente a m = 10 y una base frente a la media de bases -------
registro("8. MICE final")
fila_num <- metodos %>% filter(ambito == "num", metodo == elegido_num)
fila_cat <- metodos %>% filter(ambito == "cat", metodo == elegido_cat)
es_mice_num <- fila_num$familia == "MICE"
es_mice_cat <- fila_cat$familia == "MICE"

meth_final <- metodo_mice()
meth_final[] <- ""
if (es_mice_num) meth_final[num_na] <- corridas[[fila_num$corrida]]$meth[num_na]
if (es_mice_cat) meth_final[cat_na] <- corridas[[fila_cat$corrida]]$meth[cat_na]
corridas[["MICE final"]] <- list(tipo = "mice", meth = meth_final,
                                 log_num = es_mice_num && isTRUE(corridas[[fila_num$corrida]]$log_num),
                                 log_cat = es_mice_cat && isTRUE(corridas[[fila_cat$corrida]]$log_cat))
meth_final[var_na]

# Si el elegido de un tipo no es de MICE, esas variables se imputan antes con él
partida <- X
if (!es_mice_num) partida[num_na] <- salida[[fila_num$corrida]]$datos[num_na]
if (!es_mice_cat) partida[cat_na] <- salida[[fila_cat$corrida]]$datos[cat_na]

hay_mice <- es_mice_num || es_mice_cat
if (hay_mice) {
  tareas_fin <- lapply(1:m_max, function(b) tarea("MICE final", b, maxit_final, partida))
  res_fin   <- ejecutar_tareas(tareas_fin, "MICE final")
  bases_fin <- lapply(res_fin, `[[`, "datos")
  stopifnot(!any(sapply(bases_fin, is.null)))
  var_mice <- c(if (es_mice_num) num_na, if (es_mice_cat) cat_na)

  ## 8.1 Convergencia (una línea por base)
  cadenas <- bind_rows(lapply(1:m_max, function(b) {
    cad <- res_fin[[b]]$cadenas
    bind_rows(lapply(dimnames(cad$media)[[1]], function(v)
      data.frame(variable = v, iteracion = seq_len(dim(cad$media)[2]), base = b,
                 media = cad$media[v, , 1], sd = sqrt(cad$varianza[v, , 1]))))
  }))
  cadenas <- cadenas %>% filter(variable %in% var_mice)
  pdf(file.path(carpeta_res, "08_convergencia.pdf"), width = 14, height = 10)
  for (medida in c("media", "sd"))
    print(ggplot(cadenas, aes(iteracion, .data[[medida]], colour = factor(base))) +
            geom_line() + facet_wrap(~ variable, scales = "free_y", ncol = 5) +
            labs(title = paste("Convergencia del MICE final:", medida, "de lo imputado por iteración"),
                 x = "Iteración", y = medida, colour = "Base") + theme_minimal(base_size = 9))
  dev.off()

  ## 8.2 Distribución en cada base
  aud_bases <- bind_rows(lapply(1:m_max, function(b) auditar(bases_fin[[b]]) %>%
                                  filter(variable %in% var_mice) %>% mutate(base = b)))
  aud_bases %>% group_by(base, tipo) %>%
    summarise(distancia = mean(distancia), pct_conserva = 100 * mean(conserva), .groups = "drop") %>%
    mutate(across(where(is.numeric), ~ round(.x, 3))) %>% print(n = Inf)

  ## 8.3 Variabilidad entre bases en las celdas imputadas
  # Numéricas: sd entre bases / sd de la variable. Categóricas: % de celdas en
  # las que no todas las bases coinciden.
  variabilidad <- bind_rows(lapply(var_mice, function(v) {
    na <- is.na(X[[v]])
    M  <- sapply(bases_fin, function(d) if (is.numeric(d[[v]])) as.numeric(d[[v]][na]) else as.character(d[[v]][na]))
    if (is.numeric(X[[v]]))
      data.frame(variable = v, variabilidad = mean(apply(M, 1, sd)) / sd(X[[v]], na.rm = TRUE))
    else data.frame(variable = v, variabilidad = mean(apply(M, 1, function(f) length(unique(f)) > 1)))
  })) %>% mutate(variabilidad = round(variabilidad, 3))
  print(variabilidad)

  ## 8.4 Una base frente a la media de 5 y de 10 bases (voto en las categóricas)
  combinar <- function(lista) {
    out <- lista[[1]]
    for (v in var_mice) {
      if (is.numeric(X[[v]])) out[[v]] <- Reduce(`+`, lapply(lista, function(d) as.numeric(d[[v]]))) / length(lista)
      else {
        M <- sapply(lista, function(d) as.character(d[[v]]))
        out[[v]] <- apply(M, 1, function(f) names(which.max(table(f))))
      }
    }
    ajustar(out, X)
  }
  estrategias <- list("1 base (m = 1)"    = bases_fin[[1]],
                      "media de 5 bases"  = combinar(bases_fin[1:5]),
                      "media de 10 bases" = combinar(bases_fin))
  comp_m <- bind_rows(lapply(names(estrategias), function(e)
    auditar(estrategias[[e]]) %>% filter(variable %in% var_mice) %>%
      group_by(tipo) %>%
      summarise(distancia = mean(distancia), pct_conserva = 100 * mean(conserva),
                sd_rel = mean(sd_rel), .groups = "drop") %>%
      mutate(estrategia = e)))
  comp_m %>% select(estrategia, everything()) %>% mutate(across(where(is.numeric), ~ round(.x, 3))) %>%
    print(width = Inf)
  pdf(file.path(carpeta_res, "09_una_base_vs_media.pdf"), width = 15, height = 6)
  for (v in var_mice) print(grafico_variable(v, "imputados", names(estrategias), estrategias,
                                             titulo = paste(v, ": una base frente a la media de bases")))
  dev.off()

  ## 8.5 Eficiencia de Rubin: EF = 1 / (1 + gamma / m), gamma ~ fracción de NA
  gamma <- mean(colMeans(is.na(X[var_na])))
  eficiencia <- data.frame(m = c(1, 5, 10), EF = round(1 / (1 + gamma / c(1, 5, 10)), 4))
  print(eficiencia)

  ## 8.6 Decisión: menor m con EF >= 0.98; base final = una base (la 1)
  m_final <- min(eficiencia$m[eficiencia$m %in% c(5, 10) & eficiencia$EF >= 0.98])
  X_final <- bases_fin[[1]]
  bases_finales <- bases_fin[1:m_final]
} else {
  m_final <- 1
  X_final <- partida
  bases_finales <- list(X_final)
}
registro("Base final: numéricas = ", elegido_num, "; categóricas = ", elegido_cat, "; m = ", m_final)
# Resultado:
#  - Cada base conserva la distribución: en las categóricas, las 5 variables en
#    las 10 bases (VT 0.007-0.011); en las numéricas, D 0.018-0.024 en todas
#    las bases, aunque el % de variables que pasan KS va del 54 al 92 %.
#  - El valor imputado cambia mucho de una base a otra: en las numéricas la sd
#    entre bases es el 77-96 % de la sd de la variable, y en las categóricas
#    las bases no coinciden en el 93-100 % de las celdas. Las demás variables
#    explican poco de cada una (correlaciones bajas, EDA), así que cada base es
#    un sorteo con mucha incertidumbre.
#  - Por eso promediar bases deforma la distribución: con la media de 5 bases
#    D pasa de 0.019 a 0.178 (sd_rel 0.56) y con 10 a 0.218 (sd_rel 0.48); en
#    las categóricas VT pasa de 0.009 a 0.129 y 0.146 (el voto lleva a la
#    moda). No se conserva en ninguna variable: se comporta como imputar la
#    media.
#  - Eficiencia: 0.943 (m = 1), 0.988 (m = 5) y 0.994 (m = 10).
#  Base final: una sola base (la base 1, 02_datos_imputados.rds). Además se
#  guardan m = 5 bases en 02_mice_bases.rds (5 frente a 10: la eficiencia solo
#  sube un 0.6 %), por si se quiere entrenar un modelo en cada base.


# 9. Comprobaciones de la base final -------------------------------------------------
registro("9. Comprobaciones")
respeta <- sapply(var_num, function(v) {
  x <- X_final[[v]]
  all(x >= rango[[v]][1] & x <= rango[[v]][2] & abs(x / paso[[v]] - round(x / paso[[v]])) < 1e-6)
})
stopifnot(
  nrow(X_final) == nrow(X), !anyNA(X_final),
  all(respeta),
  all(sapply(var_cat, function(v) identical(levels(X_final[[v]]), levels(X[[v]])))),
  all(sapply(predictoras, function(v) identical(class(X_final[[v]]), class(X[[v]])))),
  all(sapply(predictoras, function(v) {
    obs <- !is.na(X[[v]])
    if (is.numeric(X[[v]])) all(X_final[[v]][obs] == X[[v]][obs])
    else identical(as.character(X_final[[v]][obs]), as.character(X[[v]][obs]))
  })))

# Auditoría: KS / chi-cuadrado, test t y relaciones
auditar(X_final) %>% mutate(across(where(is.numeric), ~ signif(.x, 3)))
relaciones(X_final) %>% mutate(across(where(is.numeric), ~ round(.x, 3)))

# summary() antes / después de cada variable (categóricas: % de cada nivel)
lapply(setNames(var_na, var_na), function(v) antes_despues(X_final, v))

pdf(file.path(carpeta_res, "10_base_final_antes_despues.pdf"), width = 10, height = 5)
for (v in var_na) print(grafico_variable(v, "completa", "Base final", list(`Base final` = X_final)))
dev.off()

# Hijo antes del matrimonio con 0 hijos: % con n_children imputado y observado
incoherente <- X_final$child_before_marriage == "Sí" & X_final$n_children == 0
round(100 * tapply(incoherente, ifelse(is.na(X$n_children), "imputado", "observado"), mean), 2)
# Resultado: la base final pasa todas las comprobaciones y conserva las
# relaciones (ratios 0.98-1.06). El test rechaza la distribución en
# defensiveness (D = 0.032) y repair_attempt_success (D = 0.038), pero en el
# gráfico antes / después las dos curvas no se distinguen: con ~42 000
# observados el test detecta diferencias muy pequeñas. La incoherencia de hijo
# previo con 0 hijos se mantiene igual en lo imputado (4.11 %) que en lo
# observado (4.70 %).
# Test t: no rechaza la igualdad de medias en ninguna numérica (p 0.12-0.99),
# tampoco en defensiveness ni en repair_attempt_success.
# summary(): en lo imputado los cuartiles coinciden con los observados o se
# mueven un paso (repair_attempt_success: Q1 4.1 frente a 4.0), las medias
# difieren menos de un 2 % y las proporciones de las categóricas menos de 2
# puntos. La variable completa es casi igual a la observada (medias < 0.2 %,
# proporciones <= 0.1 puntos). Los extremos imputados a veces quedan dentro
# del rango observado (conflict_frequency_weekly: máximo 9 frente a 12)
# porque pmm copia valores de donantes y los extremos son raros.


# 10. Guardar ------------------------------------------------------------------------
registro("10. Guardar")
claves <- datos_conjunto[c("conjunto", var_id, var_resp)]

saveRDS(bind_cols(claves, X_final), file.path("datos", "02_datos_imputados.rds"))
saveRDS(lapply(bases_finales, function(Xi) bind_cols(claves, Xi)), file.path("datos", "02_mice_bases.rds"))

# Folds de la validación cruzada (los usa FeatureEngineering.R)
set.seed(123)
folds <- sample(rep(1:5, length.out = sum(es_tr)))
saveRDS(data.frame(ID = datos_conjunto[[var_id]][es_tr], fold = folds), file.path("datos", "02_folds.rds"))

saveRDS(list(
  fecha = Sys.time(), var_resp = var_resp, var_id = var_id, predictoras = predictoras,
  var_num = var_num, var_cat = var_cat, var_na = var_na,
  niveles = lapply(X[var_cat], levels),
  n_na_original = colSums(is.na(X)),
  imputacion = list(numericas = elegido_num, categoricas = elegido_cat,
                    metodos_mice = if (hay_mice) corridas[["MICE final"]] else NULL,
                    m = m_final, maxit = maxit_final, base_final = 1,
                    semillas = semilla(seq_len(m_final))),
  cribado = list(por_variable = por_variable, relaciones = relaciones_metodo, decision = decision),
  robustez = robustez,
  m = if (hay_mice) list(comparacion = comp_m, eficiencia = eficiencia) else NULL,
  sesion = sessionInfo()), file.path("datos", "02_info_preprocesado.rds"))

registro("Fin: ", round(as.numeric(difftime(Sys.time(), t_inicio, units = "hours")), 2), " horas")
plan(sequential)


# 11. Conclusiones ---------------------------------------------------------------------
# - 6 % de NA en 18 de las 21 predictoras, MCAR y sin relación con el divorcio.
# - Los métodos que imputan un valor central (mediana, media, kNN, missForest,
#   norm.predict) deforman la distribución y las relaciones, aunque a veces
#   mantengan la media (el test t no lo detecta, KS sí). Los que sortean un
#   valor plausible según las demás variables (pmm, cart, rf; modelos lineales
#   en las categóricas) conservan las dos cosas.
# - Los mejores métodos de MICE están empatados (diferencias menores que la
#   variación entre bases); los descartados quedan claramente lejos.
# - Imputación final: MICE con pmm + log en las numéricas y logreg / polr en
#   las categóricas, m = 5 y una base. Conserva la distribución, las medias y
#   las relaciones de los datos observados.
