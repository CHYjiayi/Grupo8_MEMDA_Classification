#outliers

base <- readRDS(file.path("datos", "02_datos_imputados.rds"))
es_tr <- base$conjunto == "train"

#--------------------------
# Copia transformada SOLO para detectar outliers
#lam <- car::powerTransform(base$years_married[es_tr])$lambda   # λ con train
#X_det <- base[var_num] %>%
#  mutate(household_income_usd    = log(household_income_usd),
#         positive_negative_ratio = log(positive_negative_ratio),
#         years_married           = car::bcPower(years_married, lam)) %>%
#  scale()   # estandarizar: Mahalanobis y LOF usan distancias

# ... Mahalanobis y LOF sobre X_det; las decisiones se aplican a 'base' ...
#--------------------------

library(tidyr)
library(dplyr)
#base_new <- base %>%
#    mutate(
#        ageRange_atMarriage = cut(age_at_marriage,
#                                  breaks = c(0,19,29,39,49,100),
#                                  labels = c("<20", "20-29", "30-39", "40-49",">=50"))
#    )
#class(base$ageRange_atMarriage) # un factor de 5 niveles
#DESPUES DE DE VER LA DISTRIBUCIÓN DE BARPLOT QUE HA SALIDO, PARECE QUE ESTARIA MEJOR HACERLO DE SIGUIEN FORMA:
#base_new <- base_new %>%
#    mutate(
#        marriage_number = ifelse(marriage_number == "Primer matrimonio", "primer", "mas de uno"),
#        ageRange_atMarriage2 = cut(ageRange_atMarriage,
#                                  breaks = c(0,19,24,29,34,39),
#                                  labels = c("<20", "20-24", "25-29", "30-34", "35-39", ">=40"))
#    )

base_new <- base
predictoras <- setdiff(names(base_new), c("conjunto", "ID", "divorced"))
var_num <- predictoras[sapply(base_new[predictoras], is.numeric)]
var_cat <- predictoras[sapply(base_new[predictoras], is.factor)]
#var_num <- var_num[var_num!="age_at_marriage"]

lam <- car::powerTransform(base$years_married[es_tr])$lambda   # λ con train
base_new[var_num] <- base_new[var_num] %>%
    mutate(household_income_usd    = log(household_income_usd),
           positive_negative_ratio = log(positive_negative_ratio),
           years_married           = car::bcPower(years_married, lam))   # Box-Cox power transformation
# luego hay que estandarizar: Mahalanobis y LOF usan distancias



# detectar
library(dlookr)
diagnose_numeric(base_new)
diagnose_category(base_new)

library(EnvStats)

#UNIVARIANT----------
## IQR-----MIRALO SI ES POSIBLE AÑADIR A UN DATAFRAME
IQROutlier <- function(variable, rmnas = TRUE) {
    IQ <- iqr(variable, na.rm = rmnas)
    intInf <- quantile(variable, probs = c(0.25, 0.75))[[1]] - 1.5*IQ
    intSup <- quantile(variable, probs = c(0.25, 0.75))[[2]] + 1.5*IQ
    posicions <- which(variable >= intSup | variable <= intInf)
    if (length(posicions) > 0) {
        cat("Existeixen outliers en les posicions:") # paste0(posicions, collapse = ", "))
    } else {
        cat("No existeixen outliers.")
    }
    a <- length(posicions)
    return(a)
    #return(posicions)
}

for (i in var_num){
    cat(i, IQROutlier(base_new[,i]), "\n")
} 

##plot variables numericas-----
par(mfrow = c(2,3))
for (i in c(var_num)){
    boxplot(base_new[,i],
            main = paste0("boxplot de ", i),
            col = "skyblue")
}

##plot variables categoricas-----
par(mfrow = c(2,2))
for (v in var_cat) {
    tab <- prop.table(table(base_new[[v]]))
    bp <- barplot(tab,
                  main = paste("Proporción de", v),
                  ylab = "Proporción",
                  col = "skyblue")
    text(bp, tab, labels = round(tab, 3), pos = 3)
}

##Z-score solo para varibles numericas------------
base_new_escalado <- base_new %>%
    mutate(across(
        .cols = where(is.numeric),
        .fns  = ~ scale(.)[,1]
    ))


library(ggplot2)
library(patchwork)
lista_plots <- list()
for (var in var_num) {
    valorEscalado <- base_new_escalado[[var]]
    p <- ggplot(data.frame(valor = valorEscalado), aes(x = valor)) +
        geom_histogram(binwidth = 0.5, fill = "skyblue", color = "black") +
        geom_vline(xintercept = c(3, -3), linetype = "dashed", color = "red", linewidth = 1) +
        theme_minimal() +
        ggtitle(paste("Hist_std de", var))
    lista_plots[[var]] <- p
}
# Combina todos los gráficos en una
wrap_plots(lista_plots, ncol = 3)

dev.off()
# Multivariante ---------
#df_num escogida por la base_new_escalado
df_num <- base_new_escalado[, var_num]
library(corrplot)
corrplot(cor(df_num), 
         addCoef.col = "black",
         number.cex = 0.7)
df_num_score <- df_num

## Mahalanobis ------
distancia_mahalanobis <- mahalanobis(df_num, colMeans(df_num), cov(df_num))
df_num_score$dMahalanobis <- distancia_mahalanobis
#determinar el umbral con la distribución Chi-cuadrado
# p = número de variables numéricas; alfa = 0.001 o 0.01 (criterio estricto)
p <- ncol(df_num)
umbral_chi <- qchisq(p = 0.999, df = p)

# etiquetar outliers
df_num_score$outliers_Mah <- df_num_score$dMahalanobis > umbral_chi
table(df_num_score$outliers_Mah)

plot(density(df_num_score$dMahalanobis))
abline(v =umbral_chi, col="red") #linea roja hacia derecha ->outliers 


## Isolation Forest----
library(solitude)
# entrenamiento
iso_model <- isolationForest$new(sample_size = nrow(df_num))
iso_model$fit(df_num)

# obtener puntuación rara
predicciones <- iso_model$predict(df_num)
head(predicciones,3)
df_num_score$score_iso <- predicciones$anomaly_score

# etiquetar outliers (score > 0.6 o 0.65 indica anomalía)
hist(df_num_score$score_iso, freq = FALSE,ylim = c(0,2)) #--> se ve que los valores >0.61 con densidad <0.5% 
quantile(df_num_score$score_iso, probs = c(0,0.50,0.70,0.85,0.90,0.95,0.975,0.99))
df_num_score$outlier_iso <- df_num_score$score_iso > 0.625
table(df_num_score$outlier_iso)

dev.off()
ggplot(data = predicciones, aes(x = average_depth)) +
    geom_histogram(color = "gray40") +
    geom_vline(
        xintercept = quantile(predicciones$average_depth, seq(0, 1, 0.1)),
        color      = "red",
        linetype   = "dashed") +
    labs(
        title = "Distribución de las distancias medias del Isolation Forest",
        subtitle = "Cuantiles marcados en rojo"  ) +
    theme_bw() +
    theme(plot.title = element_text(size = 11))

(cuantiles <- quantile(x = predicciones$average_depth, probs = seq(0, 1, 0.001))) #->el salto grande en real pasa en 0.1% 
#La gran mayoría de la población (>93%) presenta una profundidad media 
#(average_depth) muy alta, concentrada entre 15.5 y 16 cortes, lo que confirma 
#un comportamiento homogéneo y normal.
#La cola hacia la izquierda muestra las observaciones anómalas que se aislaron 
#rápidamente, alcanzando profundidades mínimas de hasta 10.11

#Utilizando un umbral de corte estricto (score_iso > 0.61) se permite filtrar
#las anomalías más extremas de la muestra.    --> CUANDO SOY MAS CONSERVADORA, POCOS OUTLIERS

## LOF (basando en densidad)
#Mide la desviación de la densidad de un punto respecto a sus $k$ vecinos más 
#cercanos. 
library(dbscan)
#el score LOF (definir k vecinos)
df_num_score$score_lof <- lof(df_num, k = 10)
#valores significativamente mayores a 1 (ej:1.5/2/...) son outliers
df_num_score$outlier_lof <- df_num_score$score_lof > 1.5
table(df_num_score$outlier_lof)

#PCA-----
# Aplicar PCA sobre las 13 variables numericas
pca_res <- prcomp(df_num, scale. = FALSE) # FALSE:porque ya están estandarizadas

# Seleccionar las componentes principales que acumulen ~80% de varianza
summary(pca_res)
df_pca <- as.data.frame(pca_res$x[, 1:9]) #primeras 9 componentes
df1 <- df_pca
# dist.Mahalanobis sobre las componentes principales retenidas
centroide <- colMeans(df_pca)
covarianza <- cov(df_pca)

df1$dist_mahalanobis <- mahalanobis(df_pca, center = centroide, cov = covarianza)
df1$outlier_mahalanobis <- df1$dist_mahalanobis > qchisq(0.999, df = ncol(df_pca))
table(df1$outlier_mahalanobis)
#104 outliers

#los metodos no parametricos, como LOF y isolation forest(no hace falta PCA previa)
#son buenos cuando tenemos una alta dimensionalidad


# identificar observaciones mas criticas: ---
# Identificar registros detectados como outliers por más de un método
df_num_score$outlier_mah_pca <- df1$outlier_mahalanobis
df <- df_num_score %>%
    mutate(
        num_alertas =  as.numeric(outliers_Mah)+as.numeric(outlier_iso)+as.numeric(outlier_lof),
        es_outlier_severo = (num_alertas >= 2),
        num_alertas_pca =  as.numeric(outlier_iso) + as.numeric(outlier_lof)+ 
            as.numeric(outlier_mah_pca),
        es_outlier_severo_pca = (num_alertas_pca >= 2)
        
    )

table(df$es_outlier_severo)
table(df$es_outlier_severo_pca)
which(df$es_outlier_severo==TRUE)
which(df$es_outlier_severo_pca==TRUE)

 


## LOF (basando en densidad) comprobando distintos valores de k ----
#Mide la desviación de la densidad de un punto respecto a sus k vecinos más 
#cercanos. 
#escalado robusto aplicando MAD, ya que LOF depende de la escala y la sd se infla con los propios outliers
X_lof <- apply(as.matrix(base_new[var_num]), 2, function(x) {
    s <- mad(x); if (s == 0) s <- sd(x)
    (x - median(x)) / s
})

ks <- c(20, 30, 40, 50) #como que la base es enorme con 45000 observaciones, 
#entonces se prueban varios k grandes y 
#se toma el LOF máximo entre ellos
lof_k <- sapply(ks, function(k) lof(X_lof, minPts = k + 1))
round(cor(lof_k, method = "spearman"), 3)  # estabilidad entre k--> aproxima a 1, 
#valores altos, entonces el resultado 
#no depende de la elección de k
df_num_score$score_lof <- apply(lof_k, 1, max)

#normalmente, aplicando LOF, se considera que valores significativamente mayores a 1 (ej:1.5/2/...) son outliers
quantile(df_num_score$score_lof, c(0.5, 0.9, 0.99, 0.999))
plot(sort(df_num_score$score_lof, decreasing = TRUE)[1:2000], type = "l",
     xlab = "Rango", ylab = "score_lof")      # buscar el codo para decidir el punto corte
umbral_lof <- 1.4
df_num_score$outlier_lof <- df_num_score$score_lof > umbral_lof
table(df_num_score$outlier_lof)



#version2
# Multivariante ---------
#install.packages("isotree")
library(isotree)
library(gower)
library(dbscan)
library(robustbase)
library(corrplot)
#df_num escogida por la base_new_escalado
df_num <- base_new_escalado[, var_num]
corrplot(cor(df_num), 
         addCoef.col = "black",
         number.cex = 0.7)
df_num_score <- data.frame(ID = base$ID, conjunto = base$conjunto)


## Mahalanobis ------
# Umbral chi-cuadrado estricto: con n = 45.000, un corte 0.975 marcaría
# ~1.125 casos solo por azar; con 0.999, unos 45
distancia_mahalanobis <- mahalanobis(df_num, colMeans(df_num), cov(df_num))
df_num_score$dMahalanobis <- distancia_mahalanobis
#determinar el umbral con la distribución Chi-cuadrado
# p = número de variables numéricas; alfa = 0.001 o 0.01
p <- ncol(df_num); n <- nrow(df_num)
umbral_chi <- qchisq(p = 0.999, df = p)
n * (1 - 0.999) # falsos positivos esperados por azar
# etiquetar outliers
df_num_score$outliers_Mah <- df_num_score$dMahalanobis > umbral_chi
table(df_num_score$outliers_Mah)

plot(density(df_num_score$dMahalanobis))
abline(v =umbral_chi, col="red") #linea roja hacia derecha ->outliers 

## Mahalanobis robust (MCD) ----
# La media y la covarianza se estiman con el 75 % de los datos más
# compacto, así los outliers no las contaminan (evita el enmascaramiento: considerando los outliers como normales)
X <- as.matrix(df_num)        # 14 numéricas escaladas (base completa)
p <- ncol(X)
n <- nrow(X)

# Estimación robusta: núcleo del 75 % más compacto + reponderación
mcd <- covMcd(X, alpha = 0.75)
if (!is.null(mcd$singularity)) print(mcd$singularity)   # aviso de "exact fit"

# Distancias al cuadrado: robusta (la clásica ya se ha calculada, solo para comparar)
df_num_score$dMCD <- mahalanobis(X, mcd$center, mcd$cov)

# Puntos de corte
# ->chi-cuadrado estricto (con 45000 grande, p=0.999 marcaría ~45 casos por azar)
umbral_chi <- qchisq(0.999, df = p)

# -> corte "fuerte" (Bonferroni): extremo incluso teniendo en cuenta que se
# hacen n comparaciones. Sirve para elegir los casos a revisar uno a uno.
umbral_fuerte <- qchisq(1 - 0.05 / n, df = p)

#tabla que muestra: cuántos casos marca cada corte
cortes <- c(qchisq(c(0.975, 0.99, 0.999), p), umbral_fuerte)
tabla_cortes <- data.frame(
    corte         = c("chi2_0.975", "chi2_0.99", "chi2_0.999", "Bonferroni"),
    valor         = round(cortes, 2),
    esperado_azar = c(round(n * c(0.025, 0.01, 0.001)), 0.05),
    clasica       = sapply(cortes, function(u) sum(df_num_score$dMahalanobis > u)),
    MCD           = sapply(cortes, function(u) sum(df_num_score$dMCD > u)))

kable(tabla_cortes, caption = "Casos marcados según el punto de corte") %>%
    kable_styling(bootstrap_options = c("striped", "condensed"), full_width = FALSE)


# Diagnóstico
par(mfrow = c(1, 2))
# QQ-plot: el núcleo sigue la chi2 -> MCD bien estimado; la curvatura
# gradual de la cola indica colas pesadas, no un grupo separado de outliers
qqplot(qchisq(ppoints(n), p), df_num_score$dMCD, pch = ".",
       xlab = paste0("Cuantiles chi-cuadrado(", p, ")"),
       ylab = "Distancia MCD al cuadrado", main = "QQ-plot MCD")
abline(0, 1, col = "red")
abline(h = c(umbral_chi, umbral_fuerte), lty = 2, col = c("blue", "darkgreen"))
# Distancia-distancia: puntos sobre la diagonal -> poca contaminación y
# poco enmascaramiento (clásica y robusta coinciden)
plot(sqrt(df_num_score$dMahalanobis), sqrt(df_num_score$dMCD), pch = ".",
     xlab = "Distancia clásica", ylab = "Distancia robusta (MCD)",
     main = "Distancia-distancia")
abline(h = sqrt(umbral_chi), v = sqrt(umbral_chi), lty = 2, col = "red")
abline(0, 1, col = "blue")
par(mfrow = c(1, 1))
# ¿Qué variables generan la cola pesada? (exceso de curtosis; 0 = normal)
round(sort(sapply(df_num, function(x) mean(x^4) - 3), decreasing = TRUE), 2)

df_num_score$outlier_MCD <- df_num_score$dMCD > umbral_chi          
df_num_score$outlier_MCD_fuerte <- df_num_score$dMCD > umbral_fuerte       
table(df_num_score$outlier_MCD)
table(df_num_score$outlier_MCD_fuerte)


## Isolation Forest----
#usamos en cada árbol una submuestra pequeña, si con la muestra entera los outliers 
#quedan rodeados de puntos normales y se aíslan peor
#usa el paquete isotree que permite las categoricas directamente
X_if <- data.frame(df_num, base[var_cat])

scores_iso <- sapply(1:5, function(s) {     # varias semillas para comprobar estabilidad
    iso_model <- isolation.forest(X_if, ntrees = 500, sample_size = 256, ndim = 1,
                                  categ_split_type = "subset", seed = s)
    predict(iso_model, X_if, type = "score")
})
round(cor(scores_iso, method = "spearman"), 3)   # cerca de 1 = estable  -> comprabado a estabilidad
df_num_score$score_iso <- rowMeans(scores_iso)

hist(df_num_score$score_iso, freq = FALSE, breaks = 100)
quantile(df_num_score$score_iso, probs = c(0,0.50,0.70,0.85,0.90,0.95,0.975,0.99,0.999))

#buscamos el "codo" donde la cola se separa
plot(sort(df_num_score$score_iso, decreasing = TRUE)[1:2000], type = "l",
     xlab = "Rango", ylab = "score_iso")

# se fija el nuevo umbral para metodo iso
umbral_iso <- 0.58
df_num_score$outlier_iso <- df_num_score$score_iso > umbral_iso
table(df_num_score$outlier_iso)

## LOF con distancia de Gower (combina numéricas + categóricas) ----
# Gower divide cada numérica por su rango: se winsoriza al 0,5 %/99,5 %
# para que unos pocos extremos no aplasten la escala del resto
winsor <- function(x) { q <- quantile(x, c(0.005, 0.995)); pmin(pmax(x, q[1]), q[2]) }
X_gow <- data.frame(lapply(base_new[var_num], winsor), base[var_cat])

ks <- c(20, 30, 40, 50); k_max <- max(ks)

#los vecinos más cercanos sin construir la matriz 45.000 x 45.000
gw <- gower_topn(X_gow, X_gow, n = k_max + 1, nthread = parallel::detectCores() - 1)
id   <- t(gw$index)[, -1]      # quitamos la primera columna: el propio individuo
dist <- t(gw$distance)[, -1]

lof_desde_knn <- function(id, dist, k) {
    id <- id[, 1:k]; dist <- dist[, 1:k]
    k_dist <- dist[, k]
    reach  <- pmax(dist, matrix(k_dist[id], nrow = nrow(id)))   # distancia de alcanzabilidad
    lrd    <- 1 / pmax(rowMeans(reach), 1e-10)                  # densidad local
    rowMeans(matrix(lrd[id], nrow = nrow(id))) / lrd            # LOF
}
lof_k <- sapply(ks, function(k) lof_desde_knn(id, dist, k))
round(cor(lof_k, method = "spearman"), 3)          # estabilidad entre k (sale ~1)
df_num_score$score_lof <- apply(lof_k, 1, max)

quantile(df_num_score$score_lof, c(0.5, 0.8,0.9,0.95, 0.99, 0.999))
plot(sort(df_num_score$score_lof, decreasing = TRUE)[1:2000], type = "l",
     xlab = "Rango", ylab = "score_lof")           # buscar el codo
umbral_lof <- 1.37                                 
df_num_score$outlier_lof <- df_num_score$score_lof > umbral_lof
table(df_num_score$outlier_lof)

#consenso----
# Identificar registros detectados como outliers por más de un método
df <- df_num_score %>%
    mutate(
        num_alertas =  as.numeric(outlier_MCD)+as.numeric(outlier_iso)+as.numeric(outlier_lof),
        es_outlier_severo = (num_alertas >= 2)
    )

table(df$num_alertas)
table(df$es_outlier_severo)
table(df$conjunto, df$es_outlier_severo) #reparto train y test

# Solapamiento entre métodos----
m <- as.matrix(df[, c("outliers_Mah", "outlier_MCD", "outlier_iso", "outlier_lof")]) * 1
crossprod(m)
colnames(m) <- c("Mah_clasica", "MCD", "IF", "LOF")

kable(solap, caption = "Solapamiento entre métodos (nº de casos)") %>%
    kable_styling(bootstrap_options = c("striped", "condensed"), full_width = FALSE)
#diagonal = casos marcados por cada método
#fuera de la diagonal = casos marcados por los 2 a la vez

# Combinaciones exactas de MCD, IF y LOF (quién marca a quién)
as.data.frame(table(MCD = df$outlier_MCD, IsoF = df$outlier_iso, LOF = df$outlier_lof)) %>%
    filter(Freq > 0) %>% arrange(desc(Freq))

#ID de los outliers severos
ids_severos <- df$ID[df$es_outlier_severo]
length(ids_severos)

# Revisión: por qué es raro cada caso severo
# Numéricas: z robustos más extremos; categóricas: sus valores
z_rob <- apply(as.matrix(base_new[var_num]), 2, function(x) {
    s <- mad(x); if (s == 0) s <- sd(x)
    (x - median(x)) / s
})
explicar <- function(i, top = 3) {
    z <- z_rob[i, ]; o <- order(abs(z), decreasing = TRUE)[1:top]
    v <- colnames(z_rob)[o]
    orig <- vapply(v, function(vv) base[[vv]][i], numeric(1))
    paste0(v, " = ", signif(orig, 4), " (z=", round(z[o], 1), ")", collapse = "; ")
}

idx_sev <- which(df$es_outlier_severo)
revision <- tibble::tibble(ID = df$ID[idx_sev],
                           conjunto = df$conjunto[idx_sev],
                           num_alertas = df$num_alertas[idx_sev],
                           MCD_fuerte= ifelse(df$outlier_MCD_fuerte[idx_sev], "Sí", "No"),
                           max_abs_z= round(apply(abs(z_rob[idx_sev, , drop = FALSE]), 1, max), 1),
                           variables_extremas = vapply(idx_sev, explicar, character(1)),
                           base[idx_sev, var_cat]) %>%
    arrange(desc(num_alertas), desc(MCD_fuerte), desc(max_abs_z))
revision

# Tabla de revisión: interactiva (buscar, ordenar, filtrar, paginar)
datatable(revision, rownames = FALSE, filter = "top",
          caption = "Outliers severos (marcados por al menos 2 de los 3 métodos)",
          options = list(pageLength = 15, scrollX = TRUE)) %>%
    formatStyle("num_alertas",
                backgroundColor = styleEqual(c(2, 3), c("#FFF3CD", "#F8D7DA"))) %>%
    formatStyle("MCD_fuerte", fontWeight = styleEqual("Sí", "bold"))

a <-tibble(subset(x = base, ID %in% df$ID[idx_sev]))
a

#cosas que ha visto en los 35 individuos como outliers:
#1. 3r matrimonio a edades tempranas:
tapply(base$age_at_marriage, base$marriage_number, quantile, c(0, 0.01, 0.05))
#caso 34 (MARRIAGE_27345745),edad a 3r matrimonio = 26: se ve que hay varios caso que las personas en 3r matrimonio a edades temprenas (<=26)

saveRDS(base, file.path("datos", "03_datos_outliers.rds"))

#para leer la base de datos:
#datos <- readRDS(file.path("datos", "03_datos_outliers.rds"))
