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
#DESPUES DE DE VER LA DISTRIBUCIÓN DE BARPLOT QUE HA SALIDO, PARECE QUE ESTARIA 
#MEJOR HACERLO DE SIGUIEN FORMA:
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
#library(dlookr)
#diagnose_numeric(base_new)
#diagnose_category(base_new)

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
        .cols = all_of(var_num),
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
## FAMD----
#famd escala las numericas a varianza 1 -> no hace falta estandarizar las numericas en este caso
dades_famd <- base_new[, c(var_num, var_cat)]
# numero máximo de dimensiones = numero numéricas + (numero total de categorías - numero categóricas)
n_dim_max <- length(var_num) +
    sum(sapply(dades_famd[var_cat], nlevels)) - length(var_cat)
n_dim_max
library(FactoMineR)
famd <- FAMD(dades_famd, ncp = n_dim_max, graph = FALSE)

famd$eig #necesita 23 componentes para llegar al 90%
ncomp <- which(famd$eig[, "cumulative percentage of variance"] >= 90)[1]
ncomp

#library(factoextra) #podemos ver el scree plot como lo que hemos visto en Analisi multivariant
#fviz_screeplot(famd, ncp = n_dim_max, addlabels = TRUE)

#plot de contribuciones de las variables a las primeras 2 dimenciones: (como año pasado
library(factoextra)
fviz_contrib(famd, choice = "var", axes = 1)
fviz_contrib(famd, choice = "var", axes = 2)
   #8 variables con contribucion alta en dim1 y 2 en dim2 (marraige_number y age_at_marraige)

# se guarda coordenadas de las obs. en las 23 primeras dimensiones
dades <- as.data.frame(famd$ind$coord[, 1:ncomp])

### mahalanobia (sobre las coord FAMD)----
distancia_mahalanobis <- mahalanobis(dades, colMeans(dades), cov(dades))
#densidad de distancias
plot(density(distancia_mahalanobis))

quantile(distancia_mahalanobis, probs = c(0.995,0.996,0.997,0.998, 0.998))
cutoff <- quantile(distancia_mahalanobis, prob = 0.997) #mirando el grafico
abline(v = cutoff, col = "red")
sum(distancia_mahalanobis > cutoff)
#miramos donde cae el valor cutoff en distribuacion de distancia de mahalanobis
par(mfrow = c(1, 1))
hist(distancia_mahalanobis, breaks = 100)
abline(v = cutoff, col = "red")

umbral <- cutoff
dades$dist_mah    <- distancia_mahalanobis
dades$outlier_mah <- distancia_mahalanobis > umbral
table(dades$outlier_mah)
#podemos ver los atipicos en las primeras 3 dimensiones 
#dades$color       <- ifelse(dades$outlier_mah, "red", "black")
#scatterplot3d(dades$Dim.1, dades$Dim.2, dades$Dim.3, color = dades$color,
#              pch = 20, cex.symbols = 0.4,
#              xlab = "Dim.1", ylab = "Dim.2", zlab = "Dim.3")

quienes_mah <- which(dades$outlier_mah)
#base$ID[quienes_mah] #ID de los atípicos


### LOF ----
## Compara la densidad de un punto con la densidad de sus vecinos.
## Se usan las coordenadas FAMD (sin reescalar): cada dimensión
## pesa según la inercia que explica.

X <- as.matrix(dades[, 1:ncomp])
#install.packages("remotes")
#remotes::install_github("ltorgo/DMwR2")

#library(Rlof)
#library(DMwR2)
library(dbscan)
#hace pequeña comprobacion entre 3 funciones para metodo LOF, resultado sale mismo, entonces aplicamos dbscan::lof() que va mejor para base grande 
#set.seed(123)
#idx_m <- sample(nrow(X), 3000)
#Xm <- X[idx_m, ]
#lof_rlof  <- Rlof::lof(Xm, k = 30)                 # código de clase
#lof_dmwr  <- DMwR2::lofactor(Xm, k = 30)           # código de clase
#lof_dbscan <- dbscan::lof(Xm, minPts = 30 + 1)     # en dbscan, minPts = k + 1
#round(cor(cbind(Rlof = lof_rlof, DMwR2 = lof_dmwr, dbscan = lof_dbscan),
#          method = "spearman"), 3)
##

#ks <- c(5, 10, 20, 30, 40, 50)
ks <- c(20, 30, 40, 50)
lof_k <- sapply(ks, function(k) dbscan::lof(X, minPts = k + 1))
colnames(lof_k) <- paste0("k", ks)

#plot density del LOF para cada k
par(mfrow = c(2, 3))
for (j in 1:length(ks)) {
    plot(density(lof_k[, j]), main = paste("LOF, k =", ks[j]))
    abline(v = 1.5, col = "red", lty = 2)
}
par(mfrow = c(1, 1))

##se mantiene el ranking del lof al cambiar k?
round(cor(lof_k, method = "spearman"), 3) #

## son los mismos individuos los 0.5 % más altos con cada k?
#top_k <- apply(lof_k, 2, function(s) s > quantile(s, 0.995))
#crossprod(top_k * 1)            # diagonal = casos por k; fuera = comunes -> vemos que la diferencia entre comunes entre k=20-50 es mas pequeña que diferencia entre k=5-50
#entonces no son mismos ind. en cada k, el ranking parece diferente (cor de k=20-50 mayor que los 2 pequeños) 
#con los plot density, se ve que k=5 o 10 hace una cola larga hacia derecha y los demás son más centrado al izquierda al 1
#--> elegimos LOF como maxlof(k=20-50)
#para que R ejecute más rapido, en la salida no mostrara el proceso de ks = 5 o 10
lof.scores <- apply(lof_k[, c("k20", "k30", "k40", "k50")], 1, max)

par(mfrow = c(1, 1))
plot(density(lof.scores))
quantile(lof.scores, c(0.5, 0.7, 0.8, 0.9, 0.99, 0.995, 0.999))

## ordenamos puntuaciones de mayor a menor, para facilitar la seleccion del corte
plot(sort(lof.scores, decreasing = TRUE)[1:2500], type = "l",
     xlab = "Rango", ylab = "LOF")
umbral_lof <- 1.3    #aproxima 99.5%           
abline(h = umbral_lof, col = "red", lty = 2)

dades$lof         <- lof.scores
dades$outlier_lof <- lof.scores > umbral_lof
table(dades$outlier_lof)

quienes_lof <- which(dades$outlier_lof)
#base$ID[quienes_lof]


## Isolation Forest----
#usamos en cada árbol una submuestra pequeña, si con la muestra entera los outliers 
#quedan rodeados de puntos normales y se aíslan peor
dades_isoF <- base[,c(var_num, var_cat)]
library(solitude)
library(ggplot2)
isoforest <- isolationForest$new(
    sample_size = 256,          
    num_trees   = 500,
    replace     = TRUE,
    seed        = 123,
    respect_unordered_factors = "partition"
)
isoforest$fit(dataset = dades_isoF)

predicciones <- isoforest$predict(data = dades_isoF)
head(predicciones)  

## cuando una profundidad PEQUEÑA == se aisla con pocos cortes = más anómalo (cola hacia izquierda).
ggplot(data = predicciones, aes(x = average_depth)) +
    geom_histogram(color = "gray40", bins = 60) +
    geom_vline(
        xintercept = quantile(predicciones$average_depth, seq(0, 1, 0.1)),
        color      = "red",
        linetype   = "dashed") +
    labs(
        title    = "Distribución de las distancias medias del Isolation Forest",
        subtitle = "Cuantiles marcados en rojo") +
    theme_bw() +
    theme(plot.title = element_text(size = 11))  #parece que un valor de average_depth menor de 7 es un atípico

quantile(predicciones$average_depth, c(0, 0.001, 0.005, 0.01, 0.05, 0.5))
umbral_iso <- quantile(predicciones$average_depth, 0.005) #aproxima 0.7

dades$score_iso <- predicciones$average_depth

dades$outlier_iso <- dades$score_iso < umbral_iso #los ind. con average_depth menor de umbral
table(dades$outlier_iso)

#para ver si cambia una semilla resultado sale muy diferente o no  -> se ve que no hay mucha diferencia entre lo qyue salen
#isoforest2 <- isolationForest$new(sample_size = 256, num_trees = 500,
#                                  replace = TRUE, seed = 456,
#                                  respect_unordered_factors = "partition")
#isoforest2$fit(dataset = dades_isoF)
#cor(dades$score_iso, isoforest2$predict(data = dades_isoF)$anomaly_score,
#    method = "spearman") 

# comparación entre métodos----
dades$num_alertas <- dades$outlier_mah + dades$outlier_lof + dades$outlier_iso
table(dades$num_alertas) #hay 56 outliers detectados por 2 o mas metodos

## numero de casos comparten cada par de métodos
m <- as.matrix(dades[, c("outlier_mah", "outlier_lof", "outlier_iso")]) * 1
crossprod(m) 

##outliers señalados por al menos 2 métodos
quienes <- which(dades$num_alertas >= 2)
length(quienes)
revision <- data.frame(ID          = base$ID[quienes],
                       conjunto    = base$conjunto[quienes],
                       num_alertas = dades$num_alertas[quienes],
                       dist_mah    = round(dades$dist_mah[quienes], 1),
                       lof         = round(dades$lof[quienes], 2),
                       iso         = round(dades$score_iso[quienes], 3),
                       base[quienes, c(var_num, var_cat)])

#mirar el excel outliers_revision.csv
#write.csv(revision, file = "outliers_revision.csv", row.names = FALSE)


saveRDS(base, file.path("datos", "03_datos_outliers.rds"))
