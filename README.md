# Grupo8_MEMDA
Grupo8_MEMDA Marriage Longevity Classification Challenge

Predicción de la probabilidad de divorcio (`divorced`, 0/1) a partir de características de la pareja. Métrica: ROC AUC.
Datos: `datos/train.csv` (35 999 filas, con respuesta; 46 % de divorcios) y `datos/test.csv` (9 001 filas, sin respuesta).

| Script | Contenido | Genera |
|---|---|---|
| `EDA.R` | Análisis exploratorio | `datos/01_datos_eda.rds` |
| `Preprocesado.R` | Tratamiento de valores faltantes: kNN y MICE; final kNN (numéricas) + argmax ordinal + log (categóricas) | `datos/02_datos_imputados.rds`, `datos/02_datos_imputados_media.rds`, `datos/02_mice_bases.rds`, `datos/02_folds.rds`, `datos/02_info_preprocesado.rds` |

Los scripts se ejecutan en este orden; cada uno lee el `.rds` del anterior. La carpeta `cache_missings/` solo acelera `Preprocesado.R` y puede borrarse.

## 1. EDA: conclusiones

**Calidad de los datos**
- Sin filas duplicadas en train ni en test. Rangos, enteros y formato del ID coherentes con el diccionario; ningún ID compartido entre train y test.
- Respuesta equilibrada: 46 % divorcios / 54 % no (train, n = 35999). No hace falta corregir desbalanceo.
- Las celdas vacías (`""`) de las 5 categóricas afectadas se recodifican como NA, no como categoría propia: tienen la misma tasa de divorcio que el resto, así que el vacío no es informativo.
- ~6 % de NA en 18 de las 21 predictoras (exactamente 2 700 en cada una), igual en train y test. Solo un ~33 % de filas está completo: eliminar filas no es viable, hay que imputar.
- Los faltantes son **MCAR**:
  - Numéricas: test de Little, p = 0.71 (train + test; solo train, p = 0.68). No se rechaza MCAR y con n = 45 000 el test es muy potente.
  - Categóricas (Little no las admite): gráficos y lógica. El % de NA de cada variable no cambia con los niveles de ninguna categórica (1 de 121 χ² significativo tras Bonferroni, V = 0.019) y las numéricas no cambian de media cuando falta otra variable (|DE| ≤ 0.05).
  - Los NA de distintas variables son independientes: el nº de NA por fila sigue la binomial esperada y la correlación entre indicadores de NA es ≤ 0.013.
  - Sin indicios de MNAR (p. ej., las filas sin ingresos tienen el mismo estrés financiero y nivel educativo). Un 6 % exacto en cada columna indica que los NA se generaron al azar.
- Train y test tienen la misma distribución (KS y χ² sin diferencias tras Bonferroni; D máximo = 0.017).
- Ningún nivel de las categóricas por debajo del 1 % (mínimo: "Tercer matrimonio", 5 %): no hay que agrupar niveles.

**Variables más relacionadas con el divorcio** (tamaño del efecto según Cohen: AUC* 0.56 / 0.64 / 0.71 y V de Cramér 0.10 / 0.30 / 0.50 = pequeño / medio / grande)

\*AUC univariante orientado, max(AUC, 1 − AUC): mide la fuerza de la relación sin importar su signo.

- Efecto medio: `years_married` (0.70; a más años, menos divorcio), `contempt` (0.69; más desprecio, más divorcio), `positive_negative_ratio` (0.67) y `repair_attempt_success` (0.66), ambas protectoras, y `criticism` (0.64; más crítica, más divorcio).
- Efecto pequeño, aunque en la parte alta de la franja: `stonewalling` (0.63), `defensiveness` (0.63) y `conflict_frequency_weekly` (0.61) aumentan el riesgo; `shared_activities_weekly` (0.62) lo reduce. Con algo menos de fuerza, `financial_stress` (0.60; aumenta) y `household_income_usd` (0.59; reduce). Las dos primeras están casi en el umbral de efecto medio (0.64): entre las 11 primeras variables el AUC* baja de forma gradual (de 0.70 a 0.59), sin saltos, y el corte real aparece después de los ingresos (de 0.59 a 0.52).
- Categóricas con efecto pequeño: `education_level` (V = 0.20; de 63 % de divorcio con "Menos que secundaria" a 30 % con "Posgrado") y `marriage_number` (V = 0.16; 42 % / 55 % / 72 % en el primer, segundo y tercer matrimonio); `premarital_counseling` (V = 0.10; 37 % con asesoramiento frente a 49 % sin él) está justo en el umbral.
- `age_at_marriage` es la única con relación no monótona (en U): la tasa de divorcio es mínima entre 30 y 35 años (39 %) y sube hacia los extremos (≈ 55 % con ≤ 19 años y con > 45). Por eso su AUC* lineal es casi nulo (0.52) y sube a 0.56 por tramos. El resto son monótonas, pero `positive_negative_ratio`, `household_income_usd` y `years_married` no son lineales en el logit (LRT lineal vs spline, p < 10⁻¹⁷): el log corrige las dos primeras (p = 0.90 y 0.34), mientras que en `years_married` la tasa se mantiene en ~63 % los primeros 5 años y luego cae hasta ~1 %, y Box-Cox acentúa la curvatura en vez de corregirla. `contempt`, `shared_activities_weekly` y `defensiveness` muestran una curvatura significativa pero despreciable.
- Relación significativa pero por debajo del umbral pequeño: `child_before_marriage` (V = 0.06; 53 % frente a 45 %), `age_gap_years` (AUC 0.52) y `n_children` (AUC 0.51).
- Sin relación: `both_employed`, `cohabited_before` y `religious_attendance` (p > 0.4; misma tasa de divorcio en todos sus niveles).
- Las 8 variables de dinámica de pareja comparten un único factor (conflicto frente a buena relación). Su PC1 recoge el 30 % de la varianza y discrimina más que cualquier variable sola (AUC* 0.77 frente a 0.70 de la mejor). Aunque la correlación entre ellas es baja (media ≈ 0.2), la PC1 concentra casi toda su capacidad predictiva: una logística con las 8 variables apenas la mejora (AUC 0.78 frente a 0.77, validación cruzada sobre los 21 991 casos completos).

**A tener en cuenta en el preprocesado**
- Sin redundancia ni multicolinealidad: ningún |ρ| > 0.8 (máximo 0.43; el resto ≤ 0.26) y GVIF ≤ 1.75, GVIF^(1/(2·Df)) ≤ 1.30, muy por debajo del umbral √5 ≈ 2.24 (sobre el 33 % de filas completas). Relaciones útiles para imputar: ingresos–estrés financiero (ρ = −0.43), número de matrimonio–edad (η² = 0.36) y educación–ingresos (η² = 0.09). El resto de relaciones entre predictoras es casi nula (η² ≈ 0.02 o menos; V de Cramér entre categóricas ≤ 0.04): MICE probablemente rendirá parecido a una imputación simple, a comparar en validación cruzada.
- Variables muy asimétricas (asimetría ≈ 2): log en `household_income_usd` y `positive_negative_ratio` (es la transformación que elige Box-Cox, λ ≈ 0, y además las linealiza respecto al logit). `years_married` (asimetría 1.65): Box-Cox (λ ≈ 0.2) la hace simétrica pero empeora su linealidad con el logit; en modelos lineales, mejor splines o tramos; en árboles no afecta.
- Valores recortados en el máximo o el mínimo: muchos casos tienen exactamente el valor del límite, mientras que justo al lado apenas hay. `household_income_usd` tiene 100 casos con 600 000, `positive_negative_ratio` 102 con 20 y `years_married` 34 con 55 años, frente a 1-3 casos en los valores cercanos; además, `years_married` tiene 94 casos en el mínimo (0.5) frente a 38 en 0.6. Probablemente los valores que superaban el límite se fijaron en él: son datos válidos, no outliers, y se conservan.
- Las escalas 0-10 muestran el mismo efecto en sus extremos: el % de casos en 0 o en 10 es muy superior al de 0.1 o 9.9. Es más marcado en `contempt` (9.9 % en 0 frente a 0.7 % en 0.1), `stonewalling` (5.5 % en 0 frente a 0.4 %), `repair_attempt_success` (3.5 % en 10 frente a 0.3 % en 9.9) y `financial_stress` (2.6 % en 10 y 1.8 % en 0, frente a ~0.2 %).
- Incoherencias (se documentan, no se corrigen ni se eliminan): 1 604 casos con `child_before_marriage` = "Sí" y `n_children` = 0; 69 con ≥ 4 hijos, ≤ 2 años casados y sin hijo previo; 853 casados con < 18 años y 19 con edad actual > 90. Todas tienen una explicación posible y aparecen en la misma proporción en test.
- Varias sociodemográficas parecen generadas de forma independiente: `n_children` no crece con los años casados (ρ = 0.00), los ingresos no suben con dos sueldos (mediana 95 500 con `both_employed` = "Sí" frente a 97 000 con "No") y el % casado con ≤ 21 años es igual en todos los niveles educativos (~10 %, también en "Posgrado").
- `years_married` es la más predictiva, pero para los divorciados mide la duración hasta el divorcio y para el resto hasta la observación: interpretarla con cuidado.

**Cambios aplicados a la base** (`datos/01_datos_eda.rds`): `""` → NA, texto → factor y orden explícito de las ordinales (`marriage_number`, `education_level`, `religious_attendance`).

## 2. Imputación de faltantes: conclusiones

**Diagnóstico**
- 18 de las 21 predictoras tienen exactamente 2 700 NA (6 %). Solo el 33 % de las filas (14 861) está completo y ninguna tiene más de 7 NA: eliminar filas no es viable, hay que imputar.
- Mecanismo MCAR: test de Little con las 13 numéricas, p = 0.58; el % de divorcio es el mismo con y sin NA en las 18 variables (todas con p > 0.05). Bajo MCAR imputar no corrige sesgo: sirve para no perder información.
- Se imputa **train + test juntos y sin la respuesta** (test no tiene `divorced` y usarla filtraría información).

**Criterios de evaluación**

Se comparan los valores imputados (las 2 700 celdas que eran NA en cada variable) con los observados, es decir, los datos sin imputar (`na.omit`, ~42 300 valores por variable).

1. **Distribución** (criterio de clase: "se descarta un método si crea una población diferente"):
   - numéricas: estadístico D de Kolmogorov-Smirnov, $D = \max_x |F_{imp}(x) - F_{obs}(x)|$, y $sd_{rel} = sd_{imputados} / sd_{observados}$ (1 = misma variabilidad);
   - categóricas: distancia de variación total, $VT = \frac{1}{2}\sum_k |p_k^{obs} - p_k^{imp}|$, y chi-cuadrado;
   - una variable conserva la distribución si el test no la rechaza (p > 0.05).
2. **Relaciones entre variables.** Una imputación al azar conserva la distribución de cada variable pero rompe sus relaciones. En las filas imputadas se calcula la correlación de Spearman con otra variable y se divide por la observada: $ratio = \rho_{imputadas} / \rho_{observada}$. Ratio 1 = relación conservada; 0 = anulada; 2 = duplicada. Pares relacionados según el EDA: ingresos–estrés (ρ = −0.43), edad–nº de matrimonio (ρ = 0.54) y educación–ingresos (ρ = 0.32). Por método se resume como **cambio en las relaciones** = media de $|ratio - 1|$ (0 = intactas; 1 = anuladas o duplicadas).

**Complemento (no entra en la regla de decisión)**
- **`summary()` antes / después:** mínimo, cuartiles, mediana, media y máximo de los observados, de los imputados y de la variable completa (en las categóricas, % de cada nivel).
- **Test t de Welch (numéricas):** compara la media de los 2 700 valores imputados con la media de los ~42 300 observados.

$$t = \frac{\bar{x}_{imp} - \bar{x}_{obs}}{\sqrt{s^2_{imp}/n_{imp} + s^2_{obs}/n_{obs}}}, \qquad H_0: \mu_{imp} = \mu_{obs}$$

  p > 0.05: no se rechaza que lo imputado tenga la misma media que los datos sin imputar. Se usa Welch porque no supone varianzas iguales (un método que encoge lo imputado tiene menos varianza). El test t solo mira la media, no la forma de la distribución: por eso es un complemento de KS y no lo sustituye.

**Métodos probados** (26, cada uno con una base, m = 1)

| Familia | Métodos |
|---|---|
| Univariantes | mediana / moda (referencia), media, valor observado al azar |
| kNN (VIM, Gower) | k = 3, 5, 11, 25, 51 (mediana / moda de los vecinos; bloques de 2 000 filas) |
| MICE, numéricas (categóricas fijas en `logreg`/`polr`) | `pmm`, `norm`, `norm.predict`, `norm.boot`, `lasso.norm`, `cart`, `rf`, `pmm` + log, `norm` + log |
| MICE, categóricas (numéricas fijas en `pmm`) | binarias / ordinales: `logreg`/`polr`, `logreg`/`polyreg`, `logreg.boot`/`polr`, `lasso.logreg`/`polr`, `logreg`/`lda`, `cart`, `rf`, `logreg`/`polr` + log, `logreg`/`polyreg` + log |
| missForest | 100 árboles |

- En MICE cada tipo de variable tiene su método: binarias con logística binomial (`logreg`), ordinales con logística ordinal (`polr`, usa el orden de los niveles) o multinomial (`polyreg`, no lo usa). Nunca se aplica un método numérico a un factor.
- **+ log:** ingresos y ratio son muy asimétricos. En numéricas se imputan en escala log; en categóricas, log(ingresos) y log(ratio) se usan como predictoras.
- No se prueban `midastouch` (con 45 000 filas necesita varios GB de memoria por variable) ni MIMMI (solo 3 predictoras están completas y apenas se relacionan con las demás).

**Regla de decisión** (por separado para numéricas y categóricas)
1. Se descartan los métodos que no conservan la distribución en al menos la mitad de las variables.
2. Se descartan los que cambian las relaciones más de un 20 % de media (cambio > 0.2).
3. Entre los que quedan, el de **menor distancia** (D o VT).

**Resultados del cribado: numéricas**

| Método | Conservan distribución | D | sd_rel | Misma media (test t) | Cambio relaciones |
|---|---|---|---|---|---|
| **MICE `pmm` + log** | **92 %** | **0.017** | **1.00** | **100 %** | **0.03** |
| MICE `pmm` | 92 % | 0.018 | 0.99 | 100 % | 0.05 |
| MICE `cart` | 85 % | 0.019 | 1.01 | 100 % | 0.02 |
| MICE `rf` | 77 % | 0.020 | 0.99 | 100 % | 0.09 |
| Aleatorio | 85 % | 0.020 | 1.01 | 100 % | 0.95 |
| MICE `norm` + log | 31 % | 0.041 | 0.97 | 77 % | 0.04 |
| MICE `norm`, `norm.boot`, `lasso.norm` | 0-23 % | 0.054-0.059 | 0.95 | 54-77 % | 0.12-0.16 |
| kNN (k = 3 → 51) | 0 % | 0.10 → 0.32 | 0.68 → 0.23 | 23-31 % | 0.26-0.38 |
| missForest | 0 % | 0.28 | 0.37 | 77 % | 0.89 |
| MICE `norm.predict` | 0 % | 0.29 | 0.34 | 77 % | 0.88 |
| Media / mediana | 0 % | 0.51 / 0.48 | 0 | 38 % / 23 % | 1 |

"Conservan distribución" y "Misma media" = % de las 13 numéricas con p > 0.05 en KS y en el test t. "Cambio relaciones" = media de $|ratio - 1|$.

- **Pasan los dos filtros `pmm` + log, `pmm`, `cart` y `rf`.** Se elige **`pmm` + log**, el de menor distancia, aunque `pmm` (0.018) y `cart` (0.019) quedan casi igual.
- **Los métodos que imputan un valor central deforman la distribución.** Media, mediana, kNN, missForest y `norm.predict` imputan la media de los vecinos, de los árboles o la predicción de la regresión: lo imputado tiene entre 0 y 0.68 veces la variabilidad real y no conserva la distribución en ninguna variable. Al subir k, kNN deforma más (D de 0.10 a 0.32).
- **Esos mismos métodos alteran las relaciones, en dos sentidos.** La media y la mediana las anulan: lo imputado es constante, el ratio es 0 y el cambio, 1. missForest y `norm.predict` las exageran: el ratio va de 1.45 a 2.2 según el par (gráfico `05_relaciones.png`), porque el valor imputado es una función exacta de las demás variables, sin ruido; de ahí su cambio de 0.88-0.89.
- **El test t no basta.** missForest y `norm.predict` mantienen la media en el 77 % de las variables, aunque reducen la variabilidad a un tercio. El test t solo compara medias; KS compara toda la distribución, por eso es el que decide.
- **La regresión normal no se ajusta a estas variables** (`norm`, `norm.boot`, `lasso.norm`): son asimétricas, acotadas (escalas 0-10) y discretas. El log ayuda (`norm` + log: 31 % de variables conservadas frente a 8 %), pero no basta. `pmm` y los árboles no tienen este problema porque imputan valores observados.
- **El aleatorio** conserva la distribución pero rompe las relaciones (ratio ~0, cambio 0.95): es el caso que justifica el criterio 2.

**Resultados del cribado: categóricas**

| Método | Conservan distribución | VT | Cambio relaciones |
|---|---|---|---|
| **MICE `logreg`/`polr`** | **100 %** | **0.008** | **0.05** |
| MICE `logreg`/`polyreg`, `logreg`/`lda`, `lasso.logreg`/`polr`, + log | 100 % | 0.009-0.010 | 0-0.19 |
| MICE `cart` | 100 % | 0.011 | 0.05 |
| MICE `logreg.boot`/`polr` | 100 % | 0.012 | 0.23 |
| Aleatorio | 100 % | 0.011 | 1.12 |
| MICE `rf` | 0 % | 0.071 | 0.10 |
| kNN (k = 3 → 51) | 0 % | 0.06 → 0.31 | 0.29-0.74 |
| missForest | 0 % | 0.33 | 1.36 |
| Moda | 0 % | 0.46 | 1 |

- Los modelos lineales y `cart` conservan la distribución en las 5 variables. Se elige **`logreg`/`polr`**, el de menor VT.
- **Ordinal (`polr`) frente a multinomial (`polyreg`):** dan lo mismo (VT 0.008 y 0.009). Usar el orden de los niveles no empeora y `polr` es el modelo más simple (un coeficiente por predictora en lugar de uno por nivel).
- **El log como predictora no cambia nada** en las categóricas (VT 0.009).
- `logreg.boot`/`polr` y el aleatorio no pasan el filtro de relaciones. En las categóricas solo se puede medir el par educación–ingresos, así que este filtro es más ruidoso que en las numéricas. missForest las exagera (ratio 2.36, cambio 1.36).

**Métodos elegidos, por variable** (cribado: MICE con 5 iteraciones)
- `pmm` + log conserva la distribución en 12 de las 13 numéricas; solo se rechaza en `defensiveness` (D = 0.030, p = 0.021). $sd_{rel}$ entre 0.98 y 1.02 y el test t no rechaza la igualdad de medias en ninguna (p entre 0.24 y 0.92).
- `logreg`/`polr` conserva la distribución en las 5 categóricas (VT entre 0.001 y 0.021).

**Robustez: ¿basta m = 1 para elegir el método?**
- Cada base de MICE es un sorteo del mismo modelo, así que más bases no cambian el valor esperado de los criterios, solo su ruido. Se comprueba repitiendo los 3 mejores métodos de MICE de cada tipo con 5 bases.
- **Los finalistas están empatados.** La distancia media cambia 0.0002-0.0003 de un método a otro, mientras que de una base a otra varía con desviación típica 0.001-0.0035 (entre 3 y 17 veces más). El mejor cambia según la base: en numéricas `pmm` + log y `cart` ganan en 2 de 5 y `pmm` en 1; en categóricas `polr` y `polyreg` ganan en 2 y `lda` en 1.
- **Los métodos descartados quedan muy lejos.** Tienen distancias de 0.04 a 0.51 frente a ~0.02, muy por encima de esa variación.
- El % de variables que conservan la distribución también cambia con la base (60-100 %): con 2 700 imputados y ~42 300 observados, KS rechaza a partir de D ≈ 0.027, y varias variables están cerca de ese límite. Por eso se usa solo como filtro y no para elegir entre los finalistas.
- Conclusión: con m = 1 se separan sin ambigüedad los métodos buenos de los malos, y entre los finalistas da igual cuál se elija.

**Imputación final: MICE con `pmm` + log en numéricas y `logreg`/`polr` en categóricas**
- **Cómo se imputa:** una nueva ejecución de MICE con 10 iteraciones y 10 bases (`pmm` + log en las 13 numéricas, `logreg` en las 3 binarias y `polr` en las 2 ordinales).
  - `pmm` ajusta una regresión con las otras 20 variables, busca las 5 filas observadas con la predicción más parecida y copia el valor de una de ellas al azar. Ingresos y ratio se imputan en escala log y se devuelven a la original.
  - Las categóricas sortean la categoría según las probabilidades de la logística.
  - Lo imputado respeta el rango y la resolución de cada variable.
- **Convergencia:** en las 10 cadenas, la media y la desviación de lo imputado se mezclan sin tendencia a lo largo de las 10 iteraciones.
- **Cada base conserva la distribución:** categóricas, las 5 variables en las 10 bases (VT 0.007-0.011); numéricas, D 0.018-0.024 en todas las bases, aunque el % de variables que pasan KS va del 54 al 92 %.
- **Lo imputado cambia mucho de una base a otra:** en las numéricas la desviación entre bases es el 77-96 % de la de la variable, y en las categóricas las bases no coinciden en el 93-100 % de las celdas. Las demás variables explican poco de cada una (correlaciones bajas en el EDA), así que cada base es un sorteo con mucha incertidumbre.
- **Una base y no la media de las bases.** Promediar las bases estrecha la distribución: en las numéricas D pasa de 0.019 a 0.18 (media de 5) y 0.22 (media de 10) y la variabilidad baja a la mitad ($sd_{rel}$ 0.56 y 0.48); en las categóricas, el voto lleva a la moda y VT pasa de 0.009 a 0.13 y 0.15. No se conserva la distribución en ninguna variable: promediar bases se comporta como imputar la media, que es justo lo que descarta el criterio de clase.
- **m = 5:** eficiencia de Rubin $EF = (1 + \gamma/m)^{-1}$, con $\gamma \approx 0.06$ (fracción de NA): 0.943 con m = 1, 0.988 con m = 5 y 0.994 con m = 10. Pasar de 5 a 10 solo gana un 0.6 %. La base final es la base 1 y las 5 bases se guardan aparte.

Se imputa con MICE: cada variable con NA se modela a partir de las demás y se sortea un valor plausible. En las numéricas, pmm copia el valor real de uno de los 5 casos observados con predicción más parecida (ingresos y ratio en escala log). En las binarias, una logística (logreg) da la probabilidad de cada categoría y se sortea con ella; en las ordinales se hace lo mismo con una logística ordinal (polr).

**Comprobaciones de la base final** (MICE final, 10 iteraciones, base 1)
- **Formato:** sin NA, valores observados sin cambios, rango, resolución, tipos y niveles correctos.
- **Distribución conservada en 16 de 18 variables.** El test la rechaza en `defensiveness` (D = 0.032, p = 0.011) y `repair_attempt_success` (D = 0.038, p = 0.001), pero en el gráfico antes / después las curvas no se distinguen: con ~42 000 observados el test detecta diferencias muy pequeñas.
  - En el cribado (mismos métodos, 5 iteraciones) solo se rechazaba `defensiveness`; `repair_attempt_success` pasaba (D = 0.021, p = 0.22). Son dos ejecuciones distintas de MICE y las dos variables están cerca del umbral de KS (D ≈ 0.027), así que el resultado del test cambia con el sorteo.
- **Medias conservadas (test t):** no se rechaza que la media de lo imputado sea igual a la de los datos sin imputar en ninguna numérica (p entre 0.12 y 0.99). Tampoco en `defensiveness` (4.79 frente a 4.76) ni en `repair_attempt_success` (5.70 frente a 5.63): ahí la diferencia que detecta KS está en la forma de la distribución, no en la media.
- **`summary()` antes / después:** en lo imputado los cuartiles coinciden con los observados o se mueven un paso (`repair_attempt_success`: primer cuartil 4.1 frente a 4.0), las medias difieren menos de un 2 % y las proporciones de las categóricas menos de 2 puntos. La variable completa es casi igual a la observada (medias < 0.2 %, proporciones ≤ 0.1 puntos). Algunos extremos imputados quedan dentro del rango observado (`conflict_frequency_weekly`: máximo 9 frente a 12), porque `pmm` copia valores de donantes y los extremos son raros.
- **Relaciones conservadas:** ratios entre 0.98 y 1.06.
- **Coherencia:** hay hijo antes del matrimonio con 0 hijos en el 4.11 % de las filas con `n_children` imputado y en el 4.70 % de las observadas. La imputación respeta esta característica de los datos.

**Limitaciones**
- Imputación única: la base final no refleja la incertidumbre de lo imputado, que es grande (las demás variables explican poco de cada una). Para inferencia, o para entrenar un modelo por base y promediar las probabilidades, están las 5 bases (`02_mice_bases.rds`).
- Con ~42 000 observados, KS y chi-cuadrado rechazan diferencias muy pequeñas, y su p-valor cambia de una base a otra. Por eso la decisión se apoya también en la distancia (D o VT) y en los gráficos antes / después.

**Salida**
- `datos/02_datos_imputados.rds`: **base final** (base 1 de MICE), la que usan las fases siguientes.
- `datos/02_mice_bases.rds`: las 5 bases de MICE.
- `datos/02_folds.rds` y `datos/02_info_preprocesado.rds`: folds de la validación cruzada (los mismos que antes) y métodos, criterios y decisiones de la imputación.
- `resultados_preprocesado/`: gráficos de la auditoría, relaciones, robustez, convergencia y base final, y el registro de la ejecución.

## 3. Outliers

La base contiene 45.000 individuos descritos por 14 variables numéricas y 7 categóricas. La detección se realizó sobre la base completa (train y test), excluyendo la variable identificadora `ID`, la variable de partición `conjunto` y la variable respuesta `divorced`. Así, el procedimiento es no supervisado y no utiliza información de la respuesta.

Se siguió un enfoque en dos niveles:

- **Análisis univariante**, que examina cada variable por separado.
- **Análisis multivariante**, que examina la combinación de variables y detecta individuos que no son extremos en ninguna variable aislada, pero sí en su conjunto. Se aplicaron tres métodos: la distancia de Mahalanobis y el LOF, sobre las coordenadas de un Análisis Factorial de Datos Mixtos (FAMD), e Isolation Forest, directamente sobre la base mixta.

Los individuos señalados se revisaron uno a uno para decidir si debían corregirse, eliminarse o conservarse.

### Los datos

La detección se realizó sobre la base ya imputada. Se transformaron las variables numéricas más asimétricas, para que su cola larga no se confundiera con valores atípicos:

- `household_income_usd` y `positive_negative_ratio`: transformación logarítmica.
- `years_married`: transformación de Box-Cox, con el parámetro λ estimado en el conjunto de entrenamiento.

Las variables categóricas se trataron como factores. La mayor correlación entre variables numéricas, en valor absoluto, es menor de 0.5, por lo que no hay variables redundantes.

### Análisis univariante

El análisis univariante no reveló valores imposibles ni categorías anómalas: todas las variables toman valores dentro de su rango lógico.

#### Variables categóricas

Se representaron las proporciones de cada categoría mediante diagramas de barras. En una variable categórica, un valor atípico sería una categoría muy poco frecuente o un código no válido. Ninguna de las 7 variables presenta códigos erróneos: la categoría menos frecuente es «Tercer matrimonio», con un 5,2 % (unos 2.300 individuos), y las variables binarias tienen repartos entre el 19 % y el 81 %. Por tanto, lo atípico en la parte categórica solo puede encontrarse en combinaciones de categorías, lo que justifica incluir estas variables en el análisis multivariante.

#### Variables numéricas

Para cada variable numérica se representó el histograma de su puntuación z, con los umbrales habituales de ±3. Superar el umbral (|z| > 3) indica que un valor es poco frecuente, no que sea erróneo. Por ello, el análisis univariante se utilizó como exploración, y la identificación de atípicos se basó en los métodos multivariantes.

### Análisis multivariante

#### Análisis Factorial de Datos Mixtos (FAMD)

La distancia de Mahalanobis y el LOF requieren variables numéricas. Para aplicarlos a una base mixta se utilizó el FAMD, que combina un análisis de componentes principales para las variables numéricas con un análisis de correspondencias múltiples para las categóricas. Cada individuo obtiene unas coordenadas numéricas en un espacio de dimensiones no correlacionadas. El FAMD escala internamente las variables numéricas, por lo que no fue necesario estandarizarlas antes.

Se retuvieron las 23 primeras dimensiones, que explican al menos el 90 % de la inercia total. Así se conserva casi toda la información de la base y se descartan las dimensiones residuales.

#### Distancia de Mahalanobis

La distancia de Mahalanobis mide lo alejado que está cada individuo del centro de los datos, teniendo en cuenta la varianza de cada dimensión. Se calculó sobre las coordenadas del FAMD.

El punto de corte se fijó en el percentil 99.7 de las distancias (**49.60**), que señala a 135 individuos. *No se utilizó el cuantil teórico de la χ², porque las coordenadas del FAMD derivadas de variables categóricas no siguen una distribución normal multivariante.*

#### Local Outlier Factor (LOF)

El LOF compara la densidad local de cada individuo con la de sus k vecinos más próximos. Un valor próximo a 1 indica una densidad similar a la de sus vecinos, y valores superiores indican que el individuo está más aislado. A diferencia de la distancia de Mahalanobis, que mide el alejamiento respecto al centro global, el LOF detecta individuos atípicos respecto a su entorno.

Se calculó sobre las coordenadas del FAMD con la función `lof()` del paquete `dbscan`. Esta función obtiene el mismo resultado que `Rlof::lof()` y `DMwR2::lofactor()`, pero es viable con 45.000 individuos. Se compararon distintos valores de k: con k ≤ 10 el LOF resultó inestable, con menor concordancia entre valores de k y mayor sensibilidad a pequeñas perturbaciones de los datos. Por ello se calculó para k = 20, 30, 40 y 50, y se tomó el valor máximo de cada individuo.

El punto de corte se fijó en el percentil 99.5 (**aproxama al 1.30**), que señala a 247 individuos.

#### Isolation Forest

Isolation Forest se basa en que los individuos atípicos son pocos y diferentes, y por tanto más fáciles de aislar. El método construye árboles que dividen los datos mediante cortes aleatorios. La profundidad media de aislamiento (`average_depth`) es el número medio de cortes necesarios para aislar a cada individuo: cuanto menor es, más atípico es el individuo.

Se aplicó con el paquete `solitude` directamente sobre la base mixta, con las variables originales, sin estandarizar ni transformar. Se utilizaron 500 árboles con submuestras de 256 individuos.

El punto de corte se fijó en el percentil 0.5 de la profundidad media (**6.96**): se consideraron atípicos los 225 individuos con una profundidad inferior a este valor.

### Criterio de consenso y resultados

| Método | Datos | Criterio de atípico | Individuos señalados |
| --- | --- | --- | --- |
| Mahalanobis | Coordenadas FAMD | Distancia > 49.60 (percentil 99.7) | 135 |
| LOF | Coordenadas FAMD | LOF > 1.30 (percentil 99.5) | 247 |
| Isolation Forest | Base mixta original | Profundidad media < 6.96 (percentil 0.5) | 225 |

Cada método detecta un tipo distinto de anomalía (alejamiento global, baja densidad local y facilidad de aislamiento), por lo que se consideró atípico al individuo señalado por al menos dos de ellos.

El solapamiento entre métodos es reducido, lo que confirma que cada uno capta aspectos distintos:

| | Mahalanobis | LOF | Isolation Forest |
| --- | --- | --- | --- |
| **Mahalanobis** | 135 | 29 | 19 |
| **LOF** | 29 | 247 | 33 |
| **Isolation Forest** | 19 | 33 | 225 |

La diagonal indica los individuos señalados por cada método, y el resto de celdas, los señalados a la vez por cada par de métodos.

| Número de métodos que lo señalan | Individuos |
| --- | --- |
| Ninguno | 44464 |
| 1 | 475 |
| 2 | 51 |
| 3 | 10 |
| **Total de atípicos (2 o 3 métodos)** | **61 (0.14 %)** |


### Revisión de los casos y decisión final

Se revisaron los valores originales de los 61 individuos. No se encontró ningún valor imposible: todos están dentro del rango de su variable. Los casos corresponden a perfiles poco frecuentes:

- **Terceros matrimonios.** Representan el 24.6 % de los atípicos (15 de 61), frente al 5.2 % de la base.
- **Valores extremos pero posibles**, como diferencias de edad entre cónyuges de hasta 16 años, matrimonios a los 16 o 17 años o matrimonios de más de 50 años de duración.
- **Valores en el máximo de la variable**: ingresos de 600.000 y razón positivo/negativo de 20. Son compatibles con un tope en el registro de estas variables.

Los 61 individuos se consideraron valores extremos legítimos y se conservaron en la base, sin corregirlos ni imputarlos de nuevo. Eliminarlos supondría perder parte de la variabilidad real de la población, precisamente en los perfiles menos frecuentes.


### Conclusión

La base no contiene errores de registro detectables, por lo que no fue necesario eliminar, corregir ni volver a imputar ninguna observación. El análisis univariante no mostró valores fuera de rango ni categorías anómalas, y el consenso entre los tres métodos multivariantes señaló solo 61 individuos (0.14 %), todos ellos plausibles tras su revisión. Este resultado es coherente con una base de gran tamaño, ya depurada e imputada, y con variables mayoritariamente acotadas, como escalas de 0 a 10 y recuentos pequeños.


## 4. Ingeniería de variables: conclusiones

**Planteamiento**
- Entrada: `datos/03_datos_outliers.rds` (mismas observaciones que la base imputada: el análisis de outliers no elimina ni corrige ninguna).
- Orden: preselección → transformación → extracción (variables nuevas) → selección → una base por tipo de modelo. Se selecciona al final para que los métodos de selección vean ya las variables transformadas.
- **Modelo de referencia: regresión logística en train.** Con ella se comparan las versiones de cada variable (forma, codificación, variables nuevas, interacciones, selección) mediante el test de razón de verosimilitudes (LRT) para modelos anidados y el AIC / BIC. Se comprueban sus supuestos: sin duplicados, linealidad en el logit (es lo que corrige la transformación), sin multicolinealidad (índice de condición 2.4, GVIF^(1/2gl) ≤ 1.29), casos de sobra (16 566 divorcios para ≤ 32 parámetros), mismas filas de train en todos los modelos comparados y convergencia de todos los ajustes.
- **Se decide con el AIC.** El objetivo es predecir, y el AIC equivale asintóticamente a la validación cruzada *leave-one-out* (Stone, 1977). El BIC penaliza más cada parámetro (log n = 10.5 frente a 2) y busca el modelo más simple. Se muestra como referencia, y se indica dónde los dos criterios no coinciden.
- Sin validación cruzada programada, como en los apuntes. Solo hay validación interna en tres métodos embebidos, para elegir su parámetro: `cv.glmnet` (λ), `rpart` (poda) y `gbm` (nº de árboles). El random forest mide la importancia *out-of-bag*. No se aplican wrappers (reentrenan el modelo para muchos subconjuntos de variables).
- Lambdas de Box-Cox, nudos del spline, cuantiles y cargas del PCA se calculan solo con train y se aplican igual a test. **Las bases se guardan sin estandarizar:** en la modelización hay validación cruzada, y la media y la desviación se calculan con la parte de entrenamiento de cada fold (`preProcess = c("center", "scale")` en `caret::train`). Si se escalaran aquí con todo train, cada fold usaría también las filas que valida.
- Limitación: el resto de decisiones de esta fase (formas funcionales, variables nuevas, selección) se han tomado con todo train, así que la AUC de la validación cruzada será algo optimista. Con 35 999 filas y pocas decisiones el efecto es pequeño.
  
**Preselección**
- No hay nada que quitar por redundancia: ninguna variable con varianza casi nula, ninguna combinación lineal y ninguna |r| > 0.9. La mayor correlación es ingresos–estrés financiero (r = −0.40); el resto, ≤ 0.24. Los umbrales usados (|r| > 0.9, índice de condición > 30, GVIF > 2.24) no condicionan nada: los valores observados quedan muy lejos.
- Categóricas casi independientes entre sí (V ≤ 0.04). Relaciones no lineales entre predictoras despreciables (ξ de Chatterjee máx. 0.11).
- Con la respuesta: `years_married` (AUC 0.70), `contempt` (0.69), `positive_negative_ratio` (0.66), `repair_attempt_success` (0.66) y `criticism` (0.64). Por sí solas, `age_at_marriage`, `age_gap_years` y `n_children` apenas se relacionan. Categóricas: educación (V = 0.19; del 62 % de divorcio sin secundaria al 31 % con posgrado), nº de matrimonio (V = 0.16; 42 / 55 / 72 %), asesoramiento (0.10) e hijo antes del matrimonio (0.06). `religious_attendance`, `both_employed` y `cohabited_before` no se relacionan con el divorcio (p > 0.35).
- No linealidad en el logit: clara en `years_married`, `age_at_marriage`, `household_income_usd` y `positive_negative_ratio`.
- **Paradoja de Simpson en la edad:** sola apenas discrimina (AUC 0.52), pero dentro de cada nº de matrimonio el divorcio baja con la edad. Quien se casa mayor suele ir por el segundo o tercer matrimonio, así que edad y nº de matrimonio tienen que ir juntas en el modelo.

**Transformación**
- **Log en ingresos y ratio:** λ de Box-Cox ≈ 0 (0.01 y 0.03). Quita la asimetría y la curvatura en el logit (p = 0.25 y 0.93; antes p < 10⁻³⁰).
- **Ordinales:** `marriage_number` y `religious_attendance` entran como dummies en la base lineal (ΔAIC −2.6 y −4.3; con el BIC no entrarían). `education_level` se queda como entero: el divorcio baja de forma regular con los estudios (dummies: ΔAIC +5.2, LRT p = 0.85). Binarias como 0/1.
- **Forma funcional** (ΔAIC respecto a la lineal, con el resto de variables en el modelo):

| Forma | `years_married` | `age_at_marriage` |
|---|---|---|
| log | +912 | – |
| **bisagra con corte en 4 años (2 pendientes)** | **−75** | – |
| bisagra plana (corte en 4) | −65 | – |
| spline natural (4 gl) | −72 | **−142** |
| cuadrática | – | −108 |
| tramos del EDA | +93 | −77 |
| tramos de 10 años | – | +49 |

- Años casados: el corte de la bisagra se estima por AIC entre 2 y 10 años, y sale **4 años**. Se suman 2 puntos al AIC por estimar el corte y la bisagra sigue ganando (−73). El riesgo sube un poco los 4 primeros años y después baja.
- Edad: **spline**. Quitar la edad sube el AIC 784 puntos (LRT p < 10⁻¹⁷⁰). Por encima de 45-50 años el efecto estimado vuelve a subir, pero hay pocos casos y esa subida no es fiable.
- **Coerciones: siempre peores.** Discretizar todas las numéricas sube el AIC +342 (deciles) y +883 (quintiles); el estrés en tres niveles, +32; juntar niveles, +220 (nº de matrimonio), +93 (educación) y +4.4 (asistencia religiosa).

**Extracción (variables nuevas)**
- Se crean 14 variables: agregados (`jinetes`, `interacciones`, `edad_final`), indicadores sintéticos (`indice_conflicto`, `pc1_dinamica`), cocientes (`conflictos_por_actividad`, `log_ingresos_persona`, `hijos_por_anio`, `prop_vida_casado`) y binarias (`hijo_previo_sin_hijos`, `casado_joven`, `ratio_5`, `primeros_5_anios`, `desprecio_sin_reparacion`).
- Indicadores sintéticos poco consistentes: α de Cronbach 0.66 con las 8 de dinámica y 0.48 con los cuatro jinetes; la PC1 explica el 29.7 %.
- En la logística, 5 son combinaciones lineales de columnas que ya están: `jinetes`, `interacciones`, `indice_conflicto`, `pc1_dinamica` y `edad_final` (los años y las dos pendientes de la bisagra suman `years_married`). Añadidas una a una, **entran 2**:
  - `prop_vida_casado`: ΔAIC −15.5, LRT p < 10⁻⁴; también baja el BIC.
  - `desprecio_sin_reparacion`: ΔAIC −0.6, p = 0.10; mejora mínima.
- **Sustituir las originales por sus combinaciones no compensa:** ΔAIC +262 (4 jinetes → `jinetes`), +343 (conflictos + actividades → `interacciones`), +393 (8 de dinámica → `indice_conflicto`) y +320 (→ `pc1_dinamica`); LRT p < 10⁻⁵⁷. Forzar el mismo peso pierde información: `contempt` pesa más que los otros jinetes, y conflictos y actividades compartidas tienen efectos opuestos.
- Interacciones: **entra nº de matrimonio × edad** (ΔAIC −2.3, p = 0.04; con el BIC no entraría). Estrés × log ingresos, conflictos × reparación y años × índice de conflicto no aportan (ΔAIC +1.8 a +2.0; p = 0.36 a 0.74).
- **PCA / MCA / FAMD no son útiles:** la varianza se reparte (la primera componente del PCA explica el 17.7 % y hacen falta 11 de 14 componentes para el 80 %). Las variables son casi independientes y no hay nada que comprimir.

**Selección**
- **Filtros** (AUC, correlación, ξ, V, información mutua, incertidumbre simétrica, Fisher): coinciden en el orden. Al final quedan `both_employed`, `cohabited_before` y `religious_attendance`. Miran las variables de una en una, por eso la edad queda la 16.ª (efecto Simpson). El filtro MDLC de FSinR descarta `years_married`, la variable más predictiva: no es fiable aquí.
- **Embebidos (9 métodos).** En CART, random forest y boosting cada variable se compara con su **variable sombra**, una copia permutada de sí misma, en 5 repeticiones. Es relevante si supera a su sombra en las 5 (por azar, P = 0.5⁵ = 0.03). Así una binaria se compara con una sombra binaria: con una sola variable de ruido continua, los árboles la preferían frente a binarias que sí aportan.

| Método | Validación interna | Además de `both_employed` y `cohabited_before`, descarta |
|---|---|---|
| step AIC | – | – |
| step BIC | – | `religious_attendance` |
| LASSO y elastic net (λ_1se) | `cv.glmnet`, 10 folds | – |
| GAM con `select = TRUE` | – (REML) | – |
| CART podado 1-SE (68-95 hojas) | `rpart`, 10 folds | `religious_attendance`, `premarital_counseling`, `age_gap_years`, `n_children` |
| Random forest (permutación) | *out-of-bag* | `religious_attendance`, `age_gap_years`, `n_children` |
| Boosting (gbm, 788 árboles) | `gbm`, 5 folds | `religious_attendance` |
| Boruta | – | `religious_attendance`, `age_gap_years`, `n_children` (`child_before_marriage` tentativa) |

- **Consenso:** son candidatas las variables relevantes en menos de la mitad de los métodos. Se quitan una a una, solo si baja el AIC:
  - `both_employed` (0 de 9): ΔAIC −2.0, p = 0.99 → **se quita**.
  - `cohabited_before` (0 de 9): ΔAIC −2.0, p = 0.93 → **se quita**.
  - `religious_attendance` (4 de 9): ΔAIC +2.4, p = 0.04 → se queda en las bases, pero **es prescindible**. Con el BIC se quitaría (−23), no se relaciona con el divorcio en el EDA, ningún árbol la ve relevante y su peso en el kNN es 0.001. Al entrenar se puede quitar como las otras dos.
- Otras en la frontera: `age_gap_years` y `n_children` (6 de 9; las pierden CART, random forest y Boruta).

**Bases finales** (todas con `conjunto`, `ID`, `divorced`, las 45 000 filas en el orden de la base de entrada y **sin escalar**)

| Fichero | Para | Columnas | Contenido | Escalado en la modelización |
|---|---|---|---|---|
| `04_feature_lineal.rds` | logística, LASSO/ridge, LDA, SVM lineal, redes | 29 | 19 variables: log de ingresos y ratio; años como bisagra en 4 (2 columnas); edad como spline (4 columnas); dummies de nº de matrimonio y asistencia religiosa; nº de matrimonio × edad; `prop_vida_casado` y `desprecio_sin_reparacion` | z dentro de cada fold (no cambia la logística; sí LASSO/ridge, SVM y redes) |
| `04_feature_arboles.rds` | CART, random forest, boosting | 19 | 19 variables en su escala (ordinales como entero, binarias 0/1) | no hace falta |
| `04_feature_distancias.rds` | kNN, SVM radial, naive Bayes | 19 | 19 variables, una columna cada una: log de ingresos y ratio, Box-Cox en años (`bc_years_married`; asimetría 1.65 → 0.00) | kNN y SVM: z en todas las columnas, también las binarias; naive Bayes: no hace falta, con binarias y ordinales como factor |
| `04_info_feature.rds` / `.xlsx` | documentación | – | diccionario de columnas, variables de cada base, parámetros de train, cortes y formas, consenso, sombras, pesos del kNN y decisiones | – |

- En kNN y SVM, z y no min-max: con min-max las binarias tienen desviación 0.41 y las numéricas 0.21, así que pesarían el doble en la distancia.
- Pesos para un kNN ponderado (|coeficiente| de la logística, suman 1): están guardados pero no aplicados. Los mayores son años (0.14), nº de matrimonio (0.12) y `contempt` (0.10); los menores, `age_gap_years` (0.02), `n_children` (0.01) y `religious_attendance` (0.001).
- Progresión del AIC de la logística respecto a las 21 variables sin tratar: log en ingresos y ratio −88; forma de años y edad −311; interacción y variables nuevas −329; base lineal final −333.
- Avisos esperados de la comprobación final:
  - Las dos columnas de la bisagra salen con varianza casi nula por construcción: `hasta4` vale 4 en el 84 % de los matrimonios y `desde4` vale 0 en el 17 %.
  - En la base completa hay redundancias a propósito (sumas, índice, PC1, log y original), así que con ella hay que elegir qué columnas entran.

**Conclusiones principales**
- **La información está en las variables originales.** Lo que más mejora la logística es ajustar la forma de la relación: log en ingresos y ratio, bisagra en 4 años para los años casados y spline para la edad (−311 de AIC en total).
- **Discretizar, categorizar o juntar niveles siempre empeora el modelo.**
- **Las variables nuevas e interacciones aportan poco:** solo `prop_vida_casado` mejora claramente; `desprecio_sin_reparacion` y nº de matrimonio × edad entran por muy poco. Resumir la dinámica en índices o componentes pierde mucha información.
- **Se quitan `both_employed` y `cohabited_before`** (0 de 9 métodos). `religious_attendance` se mantiene solo por el AIC y es prescindible.
- **El criterio importa solo en el margen:** con el BIC las dos variables nuevas pequeñas, la interacción y las dummies no entrarían y `religious_attendance` se quitaría; todo lo importante coincide en los dos criterios.



## 5. Reglas de asociación

El **objetivo** de este apartado es identificar los antecedentes que más se asocian con el divorcio (`divorced=Sí`) y con el no divorcio (`divorced=No`), y comprobar que los resultados son estables.

Se han utilizado los 35999 individuos de train, con todas las variables discretizadas, y se ha excluido `years_married`. Los itemsets frecuentes se han obtenido con Eclat y las reglas con `ruleInduction()`. Solo se han conservado las reglas con `divorced` en el consecuente, no redundantes y con un máximo de tres ítems en el antecedente.

### Selección de parámetros

**Lift mínimo = 1.3.** Se exige que el antecedente aumente al menos un 30 % la probabilidad de la clase respecto a su tasa base: 46.0 % de divorcios y 54.0 % de no divorcios. Como el consecuente es fijo, el lift mínimo determina la confianza mínima: 0.598 para el divorcio y 0.702 para el no divorcio. Es un criterio común a las dos clases y alcanzable por ambas, ya que el lift máximo posible es 2.17 y 1.85, respectivamente.

**Soporte mínimo = 0.01.** Equivale a que cada regla se cumpla en al menos 360 individuos.

| Soporte mínimo | Individuos mínimos | Reglas divorcio | Reglas no divorcio |
|---|---|---|---|
| 0.005 | 180 | 1925 | 1234 |
| **0.01** | **360** | **1363** | **1163** |
| 0.02 | 720 | 760 | 925 |
| 0.03 | 1080 | 448 | 699 |
| 0.05 | 1800 | 171 | 366 |
| 0.10 | 3600 | 21 | 66 |

El número de reglas disminuye de forma gradual, sin un punto de corte claro, así que el soporte se ha fijado con dos criterios:

- Los ítems menos frecuentes de la base son `positive_negative_ratio=<1` (3.8 %), `marriage_number=Tercer matrimonio` (5.2 %) y `contempt=alto` (6.9 %). Con un soporte de 0.05 o superior, sus reglas no podrían aparecer.
- Bajar a 0.005 añadiría 562 reglas de divorcio que se apoyan en solo 180 individuos.

Con estos parámetros se obtienen 1363 reglas para el divorcio y 1163 para el no divorcio. El 86 % y el 91 % tienen tres ítems en el antecedente, y muchas son variantes del mismo patrón. Por eso no se interpretan una a una, sino a tres niveles:

1. cada ítem por separado;
2. las combinaciones más fuertes (mayor lift);
3. las combinaciones más generales (mayor soporte, con lift ≥ 1.5).

### Estabilidad de los resultados

#### Frente a la muestra

**Para qué sirve.** Las reglas se obtienen a partir de una muestra concreta de individuos. Si una regla refleja un patrón real, debería volver a aparecer con otros individuos. Si, en cambio, aparece por azar en esta muestra (por ejemplo, porque su soporte queda justo por encima del mínimo), desaparecería al cambiar los datos. Esta comprobación mide si las mejores reglas dependen de los individuos concretos de train.

**Cómo funciona.**

1. Se toman como referencia las 20 reglas con mayor lift obtenidas con toda la base de train (35999 individuos).
2. Se dividen los individuos al azar en dos mitades sin individuos en común (17999 y 18000 individuos). Se fija una semilla (`set.seed(2026)`) para que el resultado sea reproducible.
3. En cada mitad se repite el análisis completo con los mismos parámetros (soporte mínimo 0.01 y lift mínimo 1.3): búsqueda de itemsets, generación de reglas y eliminación de las redundantes. Como el soporte es una proporción, en cada mitad el umbral equivale a unos 180 individuos.
4. Se calcula qué proporción de las 20 reglas de referencia vuelve a aparecer en cada mitad.

**Por qué en mitades.** Es una prueba exigente. Con la mitad de individuos, el soporte y la confianza de cada regla varían más por azar que en la base completa, así que una regla que supera los umbrales en las dos mitades difícilmente se debe a la casualidad. Además, como las mitades no comparten individuos, funcionan como dos réplicas independientes del análisis.

**Resultados.** En el divorcio se repite el 95 % del top-20 en las dos mitades, es decir, 19 de las 20 reglas. En el no divorcio se repite el 100 % en una mitad y el 95 % en la otra. Que alguna regla no reaparezca es esperable cuando su soporte o su lift están muy cerca de los umbrales. Las mejores reglas, por tanto, no dependen de la muestra concreta.

Se trata de una única partición aleatoria: con otra semilla los porcentajes podrían variar ligeramente.

#### Frente al soporte

Con soportes de 0.005, 0.01 y 0.02, las variables que dominan el antecedente de las 30 mejores reglas son las mismas: `contempt`, `criticism` y `repair_attempt_success` en el divorcio, y `education_level` y `positive_negative_ratio` en el no divorcio. Solo cambia su orden. La regla más débil del top-30 pasa de 183 individuos (0.005) a 367 (0.01) y 721 (0.02). Por tanto, 0.01 evita apoyarse en reglas demasiado extremas sin perder las más fuertes.

Los resultados no dependen ni de la muestra concreta ni del soporte elegido.

### Antecedentes del divorcio

#### Lo frecuente no es lo asociado

Los itemsets más frecuentes que incluyen el divorcio lo combinan con las categorías mayoritarias de la muestra. Por ejemplo, `{divorced=Sí, premarital_counseling=No}` tiene un soporte de 0.369. Sin embargo, por sí solas estas categorías apenas se asocian con el divorcio:

- `premarital_counseling=No`: lift 1.06
- `positive_negative_ratio=1-5`: lift 1.11
- `child_before_marriage=No`: lift 0.97

Aparecen en muchas reglas como simples "acompañantes" porque son muy frecuentes. Por ello, la importancia de un antecedente se valora por su lift individual y no por cuántas veces aparece en las reglas.

#### Factores individuales

Nueve ítems superan por sí solos el lift mínimo de 1.3:

| Antecedente | Soporte | Confianza | Lift |
|---|---|---|---|
| `contempt=alto` | 0.053 | 0.768 | 1.67 |
| `positive_negative_ratio=<1` | 0.028 | 0.758 | 1.65 |
| `marriage_number=Tercer matrimonio` | 0.037 | 0.719 | 1.56 |
| `repair_attempt_success=bajo` | 0.111 | 0.667 | 1.45 |
| `stonewalling=alto` | 0.067 | 0.655 | 1.42 |
| `criticism=alto` | 0.107 | 0.650 | 1.41 |
| `education_level=Menos que secundaria` | 0.057 | 0.619 | 1.35 |
| `defensiveness=alto` | 0.118 | 0.611 | 1.33 |
| `shared_activities_weekly=bajo` | 0.137 | 0.601 | 1.31 |

Destacan los **comportamientos negativos de comunicación en nivel alto**:

- **El desprecio (`contempt=alto`) es el antecedente más fuerte.** Entre las parejas con desprecio alto, el 76.8 % se divorcia, frente al 46.0 % general.
- Le siguen el **bloqueo** (`stonewalling`), la **crítica** (`criticism`) y la **actitud defensiva** (`defensiveness`) en nivel alto.
- También influyen **el fracaso de los intentos de reparación** (`repair_attempt_success=bajo`) y **un ratio de interacciones positivas/negativas inferior a 1**.

A estos se suman el **tercer matrimonio**, el **nivel educativo inferior a secundaria** y **pocas actividades compartidas**. Con un efecto moderado (lift entre 1.2 y 1.3) pero que afectan a muchos individuos (soportes entre 0.158 y 0.232) aparecen `contempt=medio`, `financial_stress=alto` y `conflict_frequency_weekly=alto`.

Los antecedentes más fuertes corresponden a **niveles minoritarios**: entre el 3.8 % y el 6.9 % de la muestra. Es lo esperable, porque son los niveles extremos de las variables de riesgo. Son factores **muy fuertes pero que afectan a pocas parejas**, mientras que `repair_attempt_success=bajo`, `criticism=alto` o `defensiveness=alto` tienen un efecto algo menor y afectan a más individuos.

#### Combinaciones de antecedentes

**Perfiles de alto riesgo (top por lift).** Las 20 reglas más fuertes tienen:

- una confianza entre 0.857 y 0.898;
- un lift entre 1.86 y 1.95, cerca del máximo posible de 2.17;
- un soporte entre 0.010 y 0.017, es decir, entre 360 y 620 individuos aproximadamente.

17 de estas 20 reglas contienen `contempt=alto`. Cuando el desprecio alto se combina con otro comportamiento negativo o con conflictos frecuentes, la proporción de divorcios pasa del 76.8 % a cerca del 90 %:

- `{contempt=alto, repair_attempt_success=bajo, conflict_frequency_weekly=alto} → divorcio`: confianza 0.898, lift 1.95, 396 individuos.
- `{contempt=alto, repair_attempt_success=bajo} → divorcio`: confianza 0.871, lift 1.89, 622 individuos.

**Patrones generales (top por soporte con lift ≥ 1.5).** Las combinaciones que afectan a más parejas tienen:

- un soporte entre 0.058 y 0.071, es decir, entre 2075 y 2543 individuos;
- una confianza en torno al 70 %;
- un lift entre 1.50 y 1.60.

Las más claras son:

- `{repair_attempt_success=bajo, conflict_frequency_weekly=alto} → divorcio`: confianza 0.724, lift 1.57 (2271 individuos).
- `{contempt=medio, repair_attempt_success=bajo} → divorcio`: confianza 0.736, lift 1.60 (2088 individuos).
- `{criticism=alto, conflict_frequency_weekly=alto} → divorcio`: confianza 0.707, lift 1.54 (2151 individuos).

Es decir, **los conflictos frecuentes que no se consiguen reparar** son el patrón de riesgo más extendido.

### Antecedentes del no divorcio

Los antecedentes del no divorcio son, en gran medida, el **reflejo inverso** de los del divorcio: niveles bajos de los comportamientos negativos y niveles altos de los positivos.

| Antecedente | Soporte | Confianza | Lift |
|---|---|---|---|
| `positive_negative_ratio=>=5` | 0.183 | 0.718 | 1.33 |
| `education_level=Posgrado` | 0.088 | 0.694 | 1.29 |
| `conflict_frequency_weekly=bajo` | 0.076 | 0.694 | 1.29 |
| `repair_attempt_success=alto` | 0.232 | 0.688 | 1.27 |
| `defensiveness=bajo` | 0.177 | 0.683 | 1.26 |
| `criticism=bajo` | 0.209 | 0.679 | 1.26 |
| `contempt=bajo` | 0.354 | 0.664 | 1.23 |
| `financial_stress=bajo` | 0.148 | 0.662 | 1.23 |
| `shared_activities_weekly=alto` | 0.238 | 0.658 | 1.22 |

Solo **un ratio de interacciones positivas/negativas de 5 o más** supera por sí solo el lift de 1.3: el 71.8 % de estas parejas no se divorcia, frente al 54.0 % general. Los lifts del no divorcio son más bajos que los del divorcio porque su máximo posible también lo es (1.85 frente a 2.17), así que no son directamente comparables entre clases.

**Perfiles más protectores (top por lift).** Las 20 reglas más fuertes tienen:

- una confianza entre 0.873 y 0.896;
- un lift entre 1.62 y 1.66.

14 de ellas contienen `education_level=Posgrado` y 11 contienen `positive_negative_ratio=>=5`. Aunque el posgrado tiene por sí solo un lift de 1.29, **refuerza claramente la protección cuando se combina con una buena comunicación**. Por ejemplo, `{education_level=Posgrado, defensiveness=bajo, positive_negative_ratio=>=5} → no divorcio` tiene una confianza de 0.896.

**Patrón más general.** `{marriage_number=Primer matrimonio, contempt=bajo, repair_attempt_success=alto} → no divorcio` tiene una confianza de 0.813 y un lift de 1.51, y afecta a 4627 individuos (soporte 0.129).

### El caso de `years_married`

**Una variable muy predictiva.** `years_married` es la variable más relacionada con el divorcio en el EDA (AUC* 0.70): la tasa de divorcio se mantiene en torno al 63 % los primeros 5 años y después cae hasta cerca del 1 %. En la ingeniería de variables es también la de mayor peso en la logística de referencia (0.14 en los pesos |β|) y necesita una forma no lineal (bisagra en 4 años).

**Por qué se excluye en las reglas.** La variable no mide lo mismo en los dos grupos: en los divorciados son los años hasta el divorcio, y en los no divorciados, los años casados hasta la observación. Su valor depende, por tanto, del propio consecuente, y parte de su asociación con el divorcio es mecánica:

- para llevar 20 años casados hay que no haberse divorciado antes;
- muchos divorciados tienen pocos años de matrimonio porque el divorcio corta el recuento.

Una regla como "≥ 20 años casados → no divorcio" describe cómo está medida la variable, no que los años de matrimonio protejan del divorcio.

**Qué pasa si se incluye** (con los mismos parámetros):

- se obtienen 1909 reglas de divorcio y 1562 de no divorcio, y la variable aparece en el 29 % y el 26 % de ellas;
- ocupa el 55 % del top-20 de divorcio y el 100 % del top-20 de no divorcio (aparece en las 30 mejores reglas de no divorcio);
- en el no divorcio oculta otros antecedentes: `education_level` aparece 1 vez en el antecedente de las 30 mejores reglas con `years_married` y 20 veces sin ella.

**Qué cambia al excluirla.** Las demás reglas no cambian: las obtenidas sin la variable coinciden exactamente con las del análisis completo que no la contienen. Solo cambia qué reglas llegan al top. En el divorcio se mantienen los mismos antecedentes (`contempt`, `criticism`, `repair_attempt_success`), y en el no divorcio aparecen los que la variable ocultaba (`education_level` y `positive_negative_ratio`).

**Implicación para los modelos.** En los modelos predictivos que siguen, la variable puede mantenerse: su objetivo es predecir y en test se mide igual que en train, así que su información es válida para la predicción. Lo que no se puede es interpretar su efecto como una protección de los años de matrimonio. Por eso las reglas de asociación, cuyo objetivo es interpretar, se centran en los demás antecedentes.

### Robustez frente a la imputación

El análisis se ha repetido con la base limpia sin imputar, con los mismos individuos, variables y parámetros. En ella, 15 de las 17 variables antecedentes tienen alrededor de un 6 % de valores faltantes, y el 39.8 % de los individuos (14337 de 35999) tiene informadas las 17 (en las 21 predictoras de la base completa, el 33 %; ver EDA). En las reglas de asociación un valor faltante significa simplemente que el individuo no tiene ítem para esa variable, así que no es necesario imputar.

- **Número de reglas:** 1309 frente a 1363 en el divorcio y 1158 frente a 1163 en el no divorcio.
- **Reglas en común:** el 87 % de las reglas de divorcio y el 93 % de las de no divorcio obtenidas con la base imputada también aparecen en la base sin imputar.
- **Factores individuales:** son los mismos y con lifts prácticamente idénticos. En los ítems importantes la diferencia no supera 0.03 (la mayor es la de `contempt=alto`: 1.67 frente a 1.70).
- **Estabilidad:** en la base sin imputar se repite entre el 90 % y el 100 % del top-20 en las dos mitades aleatorias.
- **Top-20 de reglas:** coincide en un 45 % en el divorcio y en un 75 % en el no divorcio. Estas reglas tienen un soporte cercano al mínimo (0.010–0.017) y lifts muy parecidos entre sí. Sin imputar, cada regla se apoya en algo menos de individuos, y eso basta para cambiar qué reglas concretas entran en el top. Su composición, en cambio, se mantiene: `contempt=alto` aparece en 17 de las 20 reglas de divorcio en ambas bases, y `education_level=Posgrado` en 14 y 13 de las 20 reglas de no divorcio.

Por tanto, **la imputación no modifica las conclusiones**. La gran mayoría de las reglas se mantienen, y las diferencias se limitan a reglas concretas cercanas a los umbrales, que entran o salen del conjunto o del top.

### Conclusión general

- **El desprecio alto (`contempt=alto`) es el antecedente más fuerte del divorcio.** Le siguen el bloqueo, la crítica y la actitud defensiva en nivel alto, el fracaso de los intentos de reparación y un ratio de interacciones positivas/negativas inferior a 1. En combinación, estos factores elevan la proporción de divorcios hasta cerca del 90 %.
- **El patrón de riesgo más extendido** es la combinación de **conflictos frecuentes con intentos de reparación fallidos**.
- **Los antecedentes del no divorcio** son niveles bajos de comportamientos negativos y un **ratio positivo/negativo de 5 o más**. El **nivel de posgrado** refuerza la protección cuando se combina con una buena comunicación.
- **Entre las sociodemográficas destacan el número de matrimonio y el nivel educativo**, en línea con el EDA (V = 0.16 y 0.20). El tercer matrimonio es el tercer antecedente más fuerte del divorcio (lift 1.56), pero aparece poco en las combinaciones porque es poco frecuente (5.2 %) y sus combinaciones no llegan al soporte mínimo. El posgrado actúa sobre todo como refuerzo de una buena comunicación. El resto (ingresos, edad, hijos) tiene un papel secundario.
- **`years_married` se excluye de las reglas:** es la variable más predictiva, pero su asociación con el divorcio es en parte mecánica por cómo se mide. En los modelos predictivos puede mantenerse, pero su efecto no debe interpretarse como protector.
- **Los resultados son estables** frente a la muestra, frente al soporte mínimo y frente a la imputación.

### Qué aportan las reglas a los modelos

- **Variables que deben estar en los modelos.** Los antecedentes más fuertes son las variables de dinámica de pareja (`contempt`, `positive_negative_ratio`, `repair_attempt_success`, `stonewalling`, `criticism`, `defensiveness`), el número de matrimonio y el nivel educativo. Confirma el orden de importancia del EDA con una medida distinta.
- **Efectos casi aditivos.** Al combinar factores, la proporción de divorcios sube aproximadamente lo que se espera sumando sus efectos en escala logit, o algo menos. Por ejemplo, `contempt=alto` (76.8 %) y `repair_attempt_success=bajo` (66.7 %) llevarían a un 88.6 % si sus efectos se sumaran, y la regla observada da un 87.1 %. No hay indicios de interacciones fuertes, lo que coincide con la ingeniería de variables (`desprecio_sin_reparacion` y conflictos × reparación apenas aportan): un modelo sin interacciones debería recoger casi toda la información.
- **La base imputada es adecuada.** Las asociaciones son prácticamente las mismas con y sin imputar, así que los modelos pueden entrenarse con la base imputada.
- **Variables continuas para predecir.** Las reglas necesitan variables discretizadas, pero discretizar pierde información (ingeniería de variables): sirven para interpretar, y en los modelos se mantienen las variables continuas con sus transformaciones.
- **`years_married`:** puede usarse para predecir, pero su efecto no debe interpretarse como protector.
- **Interpretación de las predicciones.** Los perfiles de las reglas (por ejemplo, desprecio alto + intentos de reparación fallidos + conflictos frecuentes, con un 89.8 % de divorcios) ayudan a explicar qué parejas reciben probabilidades altas en los modelos.

**Limitaciones.** Las reglas de asociación describen asociaciones y no relaciones causales. Además, los resultados dependen de cómo se han discretizado las variables (terciles y tramos fijos): discretizar pierde información (ver ingeniería de variables) y, por ejemplo, los terciles de `age_at_marriage` no recogen su relación en U con el divorcio.

## 6. kNN: conclusiones

Script: `KNN/Modelos_kNN_corregido.Rmd`. Genera `KNN/modelos_knn/06_folds_estratificados.rds`, `06_resultados_knn.rds` y las submissions `submission_knn*.csv`.

**Planteamiento**
- kNN no ajusta ningún modelo: para cada matrimonio busca los k más parecidos de train y estima la probabilidad de divorcio como la proporción (ponderada, si hay pesos) de divorciados entre ellos.
- **Datos:** la base 1 de MICE con las transformaciones de la ingeniería de variables (log en ingresos y ratio, Box-Cox en `years_married` con λ = 0.2033, ordinales como entero, binarias 0/1). Se comprueba que reproduce exactamente `04_feature_distancias.rds` (diferencia máxima 0).
- **Variables (conjunto principal, 18):** sin `both_employed` ni `cohabited_before` (ingeniería de variables) y sin `religious_attendance` (prescindible: no se relaciona con el divorcio y su peso en la distancia era 0.001). En la configuración del Rmd se pueden definir otros conjuntos.
- **Validación:** 5 folds estratificados por `divorced` (46 % de divorcios en cada uno; `set.seed(123)`), los mismos que logística, gbm y XGBoost. En cada fold se entrena con el 80 % y se evalúa en el 20 % restante; la estandarización y los pesos de las variables se calculan solo con la parte de entrenamiento.
- **Métrica:** AUC, la de la competición. **Referencia:** logística con `04_feature_lineal.rds` en los mismos folds, **AUC 0.8630**.

**Qué se prueba**

Cuatro decisiones: distancia, variables, pesos a las variables y pesos a los individuos, con k de 5 a 1 001.

| Configuración | Distancia y variables | Pesos a las variables | Pesos a los individuos |
|---|---|---|---|
| 1. kNN clásico (clase, `caret`) | euclídea (z), 14 numéricas | no | no |
| 2. Control | Gower, 14 numéricas | no | no |
| 3. kNN mixto (`VIM`) | Gower, 18 variables | no, \|β\| o random forest | no, 1 − d, 1/d, triangular, gaussiano |
| 4. kNN euclídeo (`kknn`) | euclídea (z), 16, 18, 19 y 21 variables | no | no, 1/d, triangular, epanechnikov, gaussiano |
| 5. Euclídea ponderada | euclídea (z), 18 variables | \|β\|, β² o random forest | como en 4 |
| Anexo (no es de clase) | efecto de cada variable en el logit | – | como en 4 |

- **Pesos a las variables (w):** deciden *quiénes* son los vecinos. Se estiman en cada fold con su parte de entrenamiento y suman 1:
  - **\|β\|:** coeficiente en valor absoluto de una logística con las variables estandarizadas (los mismos pesos que propone la ingeniería de variables);
  - **β²:** da todavía más peso a las variables importantes;
  - **random forest:** importancia de cada variable (`ranger`), lo que hace `VIM::kNN` con `weights = "auto"`.

  En Gower entran en la media de las distancias parciales: $d = \sum_j w_j d_j / \sum_j w_j$. En la euclídea, en la suma de cuadrados: $d = \sqrt{\sum_j w_j (z_j - z'_j)^2}$.
- **Pesos a los individuos (ω):** deciden *cuánto vota* cada vecino:
  - 1 − d (`VIM` con `weightDist = TRUE`);
  - 1/d (kNN ponderado de clase);
  - triangular, epanechnikov y gaussiano (`kknn`), sobre la distancia relativa al vecino k + 1.
- Cada configuración se evalúa con todos los núcleos, así que se prueban las cuatro combinaciones (sin pesos, solo a los individuos, solo a las variables y ambos) con las dos distancias.
- En cada fold se buscan una sola vez los 1 002 vecinos más cercanos y con esa lista se obtienen todos los k y núcleos.

**Cómo se elige k y el modelo** (regla de un error estándar)
- **k:** para cada configuración, el **k más pequeño** cuyo AUC no queda por debajo del máximo en más de un error estándar de la diferencia pareada por fold. Es la forma objetiva de "elegir k cuando la curva se estabiliza" (Clase 7). Un k más pequeño conserva la localidad y no aprovecha diferencias de diezmilésimas que pueden ser azar. Ningún modelo tiene el mejor k en el borde de la rejilla.
- **Modelo:** entre las configuraciones que no quedan a más de un error estándar de la mejor, la más simple (menos tipos de pesos y menos variables). El anexo no entra en la elección.

**Comprobaciones con los paquetes de clase** (la búsqueda de vecinos es propia para no repetirla en cada k)
- `caret::train(method = "knn", metric = "ROC")` con los mismos folds: mismo AUC que el bloque 4 sin pesos para k = 5 a 151 (diferencias ≤ 0.0001). Con k mayores, `knn3` se para ("too many ties").
- `kknn` directo (k = 51, triangular): diferencia máxima 8·10⁻¹⁶.
- `VIM::kNN` con 1 000 individuos, k = 151 y las 6 combinaciones de pesos (ninguno, \|β\| o `"auto"`, con y sin `weightDist`): correlación 1.0000 y diferencia 0 con \|β\| y sin pesos; con `"auto"` correlación 0.9999 (VIM ajusta su propio random forest).

**Resultados**

AUC de validación cruzada en el k elegido (conjunto principal, 18 variables):

| Distancia | Pesos a las variables | Sin pesos a los individuos | Con pesos a los individuos |
|---|---|---|---|
| Gower | no | 0.8458 (k = 151) | 0.8466 (triangular, k = 301) |
| Gower | \|β\| | 0.8513 (k = 151) | 0.8524 (gaussiano, k = 501) |
| Gower | random forest | 0.8487 (k = 201) | 0.8492 (triangular, k = 301) |
| Euclídea | no | 0.8516 (k = 301) | 0.8520 (epanechnikov, k = 501) |
| Euclídea | **\|β\|** | 0.8578 (k = 401) | **0.8582 (triangular, k = 751)** |
| Euclídea | β² | 0.8536 (k = 101) | 0.8545 (epanechnikov, k = 251) |
| Euclídea | random forest | 0.8497 (k = 151) | 0.8505 (epanechnikov, k = 301) |

Por familia (mejor configuración, AUC de CV):

| Familia | AUC | Diferencia con la logística |
|---|---|---|
| 1. kNN clásico (14 numéricas) | 0.8284 | −0.035 |
| 2. Gower, 14 numéricas | 0.8252 | −0.038 |
| 3. Gower mixto (VIM) | 0.8524 | −0.011 |
| 4. Euclídea sin pesos de variables (mejor conjunto: 16 variables) | 0.8526 | −0.010 |
| **5. Euclídea con pesos \|β\|** | **0.8582** | **−0.005** |
| Anexo (reescalado por riesgo) | 0.8539 | −0.009 |
| Logística | 0.8630 | – |

- **Las categóricas aportan:** con Gower, pasar de las 14 numéricas a las 18 variables sube el AUC de 0.825 a 0.846.
- **Pesar las variables es lo que más mejora:** \|β\| sube el AUC unas 6 milésimas con las dos distancias. β² se pasa (deja casi fuera variables útiles) y el random forest queda por debajo de \|β\|: su importancia favorece a las variables con muchos valores (ingresos, estrés) y quita peso a las binarias y ordinales (`marriage_number` 0.14 frente a 0.88 con \|β\|).
- **Pesar a los individuos aporta poco:** como mucho 1 milésima, en todas las combinaciones.
- **Euclídea mejor que Gower** en todas las combinaciones (entre 0.001 y 0.006).
- **Pesos \|β\| del modelo final** (relativos a la variable más importante): `years_married` 1, `marriage_number` 0.88, `contempt` 0.70, `age_at_marriage` 0.57, `education_level` 0.55, `repair_attempt_success` 0.47; los menores, `household_income_usd` 0.19, `age_gap_years` 0.13 y `n_children` 0.10. Coinciden con los de la ingeniería de variables.
- **Conjuntos de variables** (euclídea sin pesos de variables): 16 variables (sin `age_gap_years` ni `n_children`) 0.8526, 18 variables 0.8520, 19 variables 0.8516 y 21 variables 0.8509. Sin pesos, cada variable irrelevante añade ruido a la distancia.
- **¿Sobra alguna variable más?** Quitando cada variable del modelo final de una en una, ninguna mejora el AUC en 4 o 5 folds. `n_children` (+0.0000, 3 de 5 folds) y `age_gap_years` (−0.0001) quedan empatadas, porque con \|β\| ya pesan casi 0. Las que más pierden son `years_married` (−0.038), `marriage_number` (−0.015) y `contempt` (−0.013).

**Modelo final:** euclídea con las 18 variables en z, pesos \|β\| a las variables, núcleo triangular a los individuos y **k = 751**. **AUC (CV) 0.8582**. Ninguna otra configuración queda a menos de un error estándar, así que la regla elige la de mayor AUC.

**Sobreajuste e infraajuste** (AUC en train, con cada individuo como vecino de sí mismo, frente a AUC de validación; curva según k con una muestra de 2 000 individuos de train por fold y la base 1):

| Modelo | k | Train | Validación | Diferencia |
|---|---|---|---|---|
| Final | 5 | 1.000 | 0.784 | 0.216 |
| Final | 51 | 0.956 | 0.848 | 0.107 |
| **Final** | **751** | **0.862** | **0.858** | **0.004** |
| Final | 1 001 | 0.859 | 0.858 | 0.001 |
| Clásico | 5 | 0.880 | 0.762 | 0.118 |
| Clásico | 301 | 0.822 | 0.828 | −0.006 |

- Con k pequeño, el modelo memoriza train (AUC de train 1 con el núcleo triangular, porque el propio individuo recibe casi todo el peso): **sobreajuste**.
- Con el k elegido la validación ya es estable y la diferencia con train es pequeña: 0.004 en la curva y 0.011 con todos los individuos de train de cada fold (0.870 frente a 0.858, ver «Métricas de los modelos exportados»). La muestra de 2 000 por fold sirve para ver la forma de la curva, pero su AUC de train tiene un error de muestreo de casi una centésima. Hay un sobreajuste leve, en parte inevitable en kNN: en train cada individuo es su propio vecino.
- Con k = 1 001 el AUC de validación no mejora: el modelo empieza a perder localidad.

**Métricas de clase** (modelo final, predicciones fuera de fold de las 5 bases de MICE promediadas, como la submission)

| Punto de corte | Accuracy | Sensibilidad | Especificidad | Precisión | F1 |
|---|---|---|---|---|---|
| 0.5 | 0.780 | 0.746 | 0.808 | 0.768 | 0.757 |
| Youden (0.462-0.464, elegido con los otros 4 folds) | 0.778 | 0.794 | 0.765 | 0.742 | 0.767 |

El punto de Youden (máximo de sensibilidad + especificidad − 1 en la curva ROC) baja el corte por debajo de 0.5: detecta más divorcios (sensibilidad +5 puntos) a cambio de más falsos positivos. Para Kaggle no hace falta corte: se evalúa el AUC de las probabilidades.

**Combinación con la logística:** α · logística + (1 − α) · kNN, con α elegido por CV y la logística final de `Modelos_logistica.Rmd` (5 bases de MICE). El mejor es α = 0.85, con AUC 0.8631: +0.0001 sobre la logística sola (0.8630), mejor solo en 3 de 5 folds. La correlación entre las predicciones del kNN y de la logística es 0.979: el kNN aporta muy poca información que la logística no tenga.

**Predicción de test**
- El modelo final se reentrena con todo train en cada una de las 5 bases de MICE (mismas transformaciones y parámetros de la ingeniería de variables) y se promedian las 5 probabilidades.
- Entre bases, las predicciones se correlacionan entre 0.982 y 0.983: promediar elimina la parte que depende del sorteo de la imputación.
- La distribución de las probabilidades de test es la misma que la de validación con las 5 bases (mediana 0.462 frente a 0.457; media 0.462 frente a 0.460).

**Submissions** (cabecera `ID,divorced`, los 9 001 ID en el orden de `test.csv`, probabilidades con 6 decimales; cada fichero se vuelve a leer y se comprueba):

| Fichero | Modelo | AUC CV base 1 | AUC CV 5 bases |
|---|---|---|---|
| `submission_knn_logistica.csv` | 0.85 · logística + 0.15 · kNN final | 0.8631 | 0.8662 |
| **`submission_knn.csv`** | **kNN final** | **0.8582** | **0.8614** |
| `submission_knn_euclidea_kknn.csv` | euclídea sin pesos de variables, 16 variables, k = 501 | 0.8526 | 0.8564 |
| `submission_knn_clasico.csv` | clásico, 14 numéricas, k = 301 | 0.8284 | 0.8320 |

Los modelos con Gower no se exportan: quedan por debajo de los euclídeos con los mismos pesos y repetir su validación cruzada con las 5 bases de MICE tarda más de una hora por base. Se mantienen en la comparación de modelos con la base 1.

**Métricas de los modelos exportados** (validación cruzada con las 5 bases de MICE promediadas, como la submission: en cada fold y en cada base el modelo se aplica con su 80 % de entrenamiento y se promedian las probabilidades; media de los 5 folds, corte 0.5)

| Submission | AUC train | AUC test | Diferencia | Accuracy | Recall | Especificidad | Precisión | F1 |
|---|---|---|---|---|---|---|---|---|
| `submission_knn_logistica.csv` | 0.8680 | 0.8662 | 0.002 | 0.784 | 0.761 | 0.803 | 0.767 | 0.764 |
| **`submission_knn.csv`** | **0.8728** | **0.8614** | **0.011** | **0.780** | **0.746** | **0.808** | **0.768** | **0.757** |
| `submission_knn_euclidea_kknn.csv` | 0.8734 | 0.8564 | 0.017 | 0.775 | 0.726 | 0.817 | 0.772 | 0.748 |
| `submission_knn_clasico.csv` | 0.8347 | 0.8320 | 0.003 | 0.752 | 0.700 | 0.797 | 0.746 | 0.722 |

- **Train:** el 80 % de entrenamiento de cada fold, predicho por el mismo modelo (cada individuo es uno de sus vecinos). **Test:** el 20 % del fold, las predicciones fuera de fold.
- **Promediar las 5 bases sube el AUC de CV unas 3-4 milésimas en todos los modelos** (el final, de 0.8582 a 0.8614): la media de las 5 bases quita la parte de la predicción que depende del sorteo de la imputación. La logística también promedia sus 5 bases, así que la comparación con ella debe hacerse con el mismo número de bases.
- **Sobreajuste leve:** en el modelo final el AUC de train supera al de test en 0.011, y la accuracy y el F1 en 1 punto (0.789 frente a 0.780 y 0.768 frente a 0.757). La diferencia es mayor con k más pequeño (kknn, k = 501: 0.017) y casi nula en el clásico (sin pesos a los individuos, 0.003) y en la mezcla (0.002). Cambia de un fold a otro (desviación 0.009) porque el AUC de test varía entre folds (0.853-0.872) y el de train casi no (0.870-0.875).
- **Matriz de confusión media del modelo final** (% del total, corte 0.5): en test, 43.6 % no divorcios y 34.4 % divorcios bien clasificados, 10.4 % falsos positivos y 11.7 % falsos negativos; en train, 44.0 %, 34.9 %, 10.0 % y 11.1 %. Con el corte de Youden (≈ 0.46) los falsos negativos bajan al 9.5 % y los falsos positivos suben al 12.7 %.
- Las métricas de cada fold (media ± desviación), las matrices de train y test con los dos cortes y el AUC con 1 base están en el HTML.

**Conclusiones**
1. **El mejor kNN es la distancia euclídea con pesos \|β\| en las variables** (AUC 0.8582, k = 751). Lo que más mejora el kNN es decidir bien qué variables cuentan en la distancia: los pesos a las variables aportan unas 6 milésimas; los pesos a los individuos, como mucho 1.
2. **Las variables categóricas aportan** (+0.02 de AUC con Gower), y la selección de la ingeniería de variables es adecuada para kNN: ninguna variable más mejora al quitarla.
3. **El kNN no supera a la logística** (−0.005, peor en los 5 folds) y combinarlos apenas gana (+0.0001, mejor solo en 3 de 5 folds). El mejor k es muy grande: cada predicción se basa en el 2.6 % de train, así que el kNN acaba estimando una función suave y global, que es justo lo que la logística, con las formas de la ingeniería de variables, ya hace con menos ruido.
4. **Sobreajuste leve en el modelo elegido:** con todos los individuos de train de cada fold, el AUC de train es 0.870 y el de validación 0.858 (diferencia 0.011); con las 5 bases, 0.873 y 0.861. Las métricas de clase cambian en torno a 1 punto entre train y test.
5. **Promediar las 5 bases de MICE mejora la predicción:** el AUC de CV del modelo final sube de 0.8582 a 0.8614, y el de todos los modelos exportados, entre 3 y 4 milésimas.
6. **Resultados verificados con `caret`, `kknn` y `VIM`** (diferencias ≤ 0.0001) y **reproducibles**: semillas en los folds (`set.seed(123)`), el random forest (`seed = 123`), las muestras de train (semilla = nº de fold), `caret` y `VIM`. El resto de cálculos es determinista.

## 7. Regresión logística: conclusiones

**Planteamiento**
- `Logistica/Modelos_logistica_v2.Rmd`. Es la versión 2 de `Modelos_logistica.Rmd`: la v1 se ejecutó con la ingeniería de variables anterior (BIC) y se deja sin tocar.
- **Referencia (B1): `04_feature_lineal.rds`**, 19 variables y 29 columnas: log en ingresos y ratio, bisagra en `years_married` con corte en 4 años, spline natural de 4 gl en la edad, dummies en `marriage_number` y `religious_attendance`, la interacción nº de matrimonio × edad, `prop_vida_casado` y `desprecio_sin_reparacion`.
- La ingeniería de variables decidió con el AIC sobre todo train, y varias decisiones ganaron por 2-4 puntos. Aquí se comprueban con validación cruzada, poniendo y quitando cada cosa: **61 modelos** (55 logísticas y 6 regularizadas con `glmnet`).

| Grupo | Qué se prueba |
|---|---|
| A. Sin transformar | todas las variables lineales, sin log ni formas |
| B. Variables | + `both_employed` y `cohabited_before`; − `religious_attendance` (B3); B3 + `hijos_por_anio` (B4); B1 limpio: sin `religious_attendance`, la interacción ni `desprecio_sin_reparacion` (B5); quitar cada variable de una en una |
| C. Formas | forma de `years_married`, corte de la bisagra (2 a 10 años), forma de la edad |
| D. Ordinales | cada ordinal como entero o como dummies |
| E. Columnas nuevas | quitar la interacción y cada variable nueva; añadir `hijos_por_anio` |
| M. Modelo BIC | sin las 3 que quita el BIC, ordinales enteras, sin interacción ni nuevas (M1), y añadiéndole columnas una a una (M2-M5) |
| F. Aditiva | splines en todas las numéricas |
| G. Regularizada | ridge, elastic net y LASSO con 18 variables; LASSO con 18 variables + todas las variables nuevas e interacciones candidatas |
| H. Interacciones | todas las de 2.º orden + LASSO (246 columnas) |

- M3, M4, M5, B4 y B5 se añadieron después de una primera ejecución, para combinar lo que mostraban los demás modelos. Su AUC es algo optimista, pero de forma despreciable con diferencias de cienmilésimas.

**Validación y elección**
- Los mismos 5 folds estratificados que el kNN (`06_folds_estratificados.rds`). KPI: AUC medio de los 5 folds. Cada modelo se compara con B1 fold a fold (diferencia, error estándar de la diferencia pareada y en cuántos folds gana).
- **Base 1 para elegir, 5 bases para el modelo enviado:** los 61 modelos se comparan con la base 1 de MICE. Los exportados se validan además con las 5 bases promediadas (en cada fold, un modelo por base y media de las 5 probabilidades), que es como se predice `test.csv`.
- **Parámetros fijos:** el corte de la bisagra, los nudos de los splines, los cuartiles y las medias de las interacciones se calculan una vez con el train de la base 1 y se aplican igual en todos los folds y en las 5 bases de MICE. No usan la respuesta, reproducen exactamente `04_feature_lineal.rds` y permiten combinar las 5 bases con las reglas de Rubin. Los coeficientes y λ sí se estiman dentro de cada fold.
- **Regla de un error estándar**, como en el kNN: para λ en `glmnet`, el λ más grande que no se distingue del mejor; entre modelos, el de menos coeficientes de entre los que no quedan por debajo del mejor en más de un error estándar.
- **Comprobaciones, todas correctas:** B1 = `04_feature_lineal.rds` (diferencia 0), AUC propio = `pROC`, mismo AUC por fold que `caret::train(method = "glm")`, mismo perfil que `cv.glmnet` (diferencia 2·10⁻⁶), convergencia de todas las logísticas y, en las métricas de los exportados, los modelos reajustados en cada fold dan exactamente las predicciones y el AUC de la validación cruzada.

**Resultados** (validación cruzada con la base 1; diferencias con B1 en diezmilésimas de AUC)

| Modelo | AUC | Dif. con B1 | Folds mejor que B1 | Coef. |
|---|---|---|---|---|
| B1. `04_feature_lineal` | 0.8630 | 0 | – | 30 |
| B3. B1 sin `religious_attendance` | 0.8630 | −0.2 | 2 | 27 |
| B5. B1 limpio | 0.8630 | −0.3 | 3 | 25 |
| M3. Modelo BIC + `prop_vida_casado` | 0.8630 | −0.2 | 2 | 24 |
| **M4. M3 con bisagra plana (final)** | **0.8630** | **−0.4** | **2** | **23** |
| H1. Interacciones de 2.º orden + LASSO | 0.8630 | −0.3 | 3 | 83 |
| M1. Modelo BIC | 0.8628 | −2.5 | 0 | 23 |
| G3. LASSO, 18 var. | 0.8628 | ≈ −2.5 | 0 | 23 |
| F1. Aditiva (splines) | 0.8622 | ≈ −8 | 0 | 66 |
| A1. Sin transformar | 0.8597 | ≈ −33 | 0 | 22 |

- **La logística está en una meseta de AUC 0.8630:** más de veinte modelos quedan a menos de una diezmilésima de B1, mientras que el AUC varía 0.0076 entre folds. El de mayor AUC (B1 + `hijos_por_anio`) gana por ruido.
- **Variables:** solo sobra `religious_attendance` (−0.2, error estándar 0.5). `age_gap_years` sí aporta (−5.3, en los 5 folds), aunque los árboles la descartaban; `n_children` está en el límite (−1.7) y se queda. Las más importantes al quitarlas son `years_married` (−368), `marriage_number` (−132), `contempt` (−131), la edad (−80) y `education_level` (−78).
- **Variables nuevas:** solo aporta `prop_vida_casado` (+2.3 sobre el modelo BIC, en los 5 folds). La interacción (+0.3), `desprecio_sin_reparacion` (0.0) y `hijos_por_anio` (0.0 sobre B1 y sobre B1 sin `religious_attendance`, −0.1 sobre el final) no aportan. El LASSO con todas las candidatas no mejora al LASSO sin ellas (+0.8, error estándar 1.1).
- **Formas y codificación:** el corte de la bisagra entre 2 y 5 años da lo mismo (el 4 del AIC es correcto); `years_married` en log empeora mucho (−33); la edad lineal o cuadrática pierde frente al spline. Las ordinales como entero dan el mismo AUC que con dummies (también las de `marriage_number`: B5 frente a M3, −0.2).
- **Regularización e interacciones:** penalizar no mejora (el mejor λ es el más pequeño). LASSO deja 73 de las 224 interacciones de 2.º orden, pero el AUC no sube: la relación es casi aditiva en el logit.
- **Sobreajuste:** en los modelos exportados, el AUC de train supera al de CV en 0.0005-0.0007, con 1 base y con 5 bases. No hay sobreajuste.

**Modelo final (M4)**
- **23 coeficientes:** las 18 variables sin `both_employed`, `cohabited_before` ni `religious_attendance`; ordinales como entero; log en ingresos y ratio; spline en la edad; bisagra plana en `years_married` (riesgo constante los 4 primeros años y una pendiente después); y `prop_vida_casado`. Mismo AUC que B1 (0.8630) con 7 coeficientes menos.
- Reentrenado con todo train en cada una de las 5 bases de MICE y promediando las 5 probabilidades de test. Entre bases, las predicciones se correlacionan entre 0.980 y 0.982.
- **AUC de CV con las 5 bases promediadas: 0.8661** (0.858-0.876 por fold), frente a 0.8630 con la base 1.
- **Calibración** (CV, 5 bases): en cada decil, la predicha y la observada difieren como mucho 0.013; las probabilidades intermedias quedan algo encogidas hacia 0.5, efecto de promediar las 5 bases. No afecta al AUC. La distribución de test es casi igual a la de validación (media 0.462 frente a 0.460).
- **Odds ratio (Rubin):** cada matrimonio más × 3.13; cada punto de `contempt` × 1.27; cada nivel de estudios × 0.70; asesoramiento prematrimonial × 0.63; hijo antes del matrimonio × 1.60; cada año casado a partir del 4.º × 0.84.
- **Importancia por permutación:** `years_married` > `marriage_number` > `contempt` > edad > `education_level` > `repair_attempt_success`, el orden esperado.

**Submissions** (`Logistica/modelos_logistica/`; cabecera `ID,divorced`, los 9 001 ID en el orden de `test.csv`, probabilidades con 6 decimales; cada fichero se vuelve a leer y se comprueba). El modelo final y los 10 de mayor AUC de CV:

| Fichero | Modelo | Coef. | AUC CV base 1 | AUC CV 5 bases | Public LB |
|---|---|---|---|---|---|
| **`submission_logistica_v2_final.csv`** | **M4 (final)** | **23** | **0.8630** | **0.8661** | **0.8607** |
| `submission_logistica_v2_top01_E5.csv` | B1 + `hijos_por_anio` | 31 | 0.8630 | 0.8661 | 0.8610 |
| `submission_logistica_v2_top02_C_corte_03.csv` | B1, bisagra con corte en 3 | 30 | 0.8630 | 0.8661 | 0.8610 |
| `submission_logistica_v2_top03_B1.csv` | B1 | 30 | 0.8630 | 0.8661 | 0.8610 |
| `submission_logistica_v2_top04_E3.csv` | B1 sin `desprecio_sin_reparacion` | 29 | 0.8630 | 0.8661 | 0.8610 |
| `submission_logistica_v2_top05_D4.csv` | B1 + `education_level` como dummies | 33 | 0.8630 | 0.8661 | 0.8610 |
| `submission_logistica_v2_top06_C_years_bisagra_plana.csv` | B1 con bisagra plana | 29 | 0.8630 | 0.8661 | 0.8610 |
| `submission_logistica_v2_top07_B4.csv` | B3 + `hijos_por_anio` | 28 | 0.8630 | 0.8661 | 0.8608 |
| `submission_logistica_v2_top08_D1.csv` | B1, `marriage_number` como entero | 29 | 0.8630 | 0.8661 | 0.8610 |
| `submission_logistica_v2_top09_M3.csv` | M1 + `prop_vida_casado` | 24 | 0.8630 | 0.8661 | 0.8607 |
| `submission_logistica_v2_top10_B3.csv` | B1 sin `religious_attendance` | 27 | 0.8630 | 0.8661 | 0.8608 |

- Todas son variantes de B1 con una correlación ≥ 0.9995 con la final. En el Public Leaderboard quedan entre 0.8607 y 0.8610: 3 diezmilésimas de diferencia, ruido para una parte de test. Que quede algo por debajo de la CV (0.8661) entra en la variación entre folds (0.858-0.876). Las 2 submissions finales se eligen por el AUC de CV, no por el Public.

**Métricas de los modelos exportados** (validación cruzada con las 5 bases de MICE promediadas, como la submission; media de los 5 folds del modelo final; el corte de Youden de cada fold se elige con los otros 4)

| Corte | Conjunto | AUC | Accuracy | Recall | Especificidad | Precisión | F1 |
|---|---|---|---|---|---|---|---|
| 0.5 | train | 0.8667 | 0.785 | 0.763 | 0.803 | 0.767 | 0.765 |
| **0.5** | **test** | **0.8661** | **0.784** | **0.762** | **0.802** | **0.766** | **0.764** |
| Youden (0.43-0.48) | train | 0.8667 | 0.783 | 0.798 | 0.770 | 0.747 | 0.772 |
| Youden (0.43-0.48) | test | 0.8661 | 0.781 | 0.797 | 0.767 | 0.745 | 0.770 |

- **Train:** el 80 % de entrenamiento de cada fold, predicho por el mismo modelo. **Test:** el 20 % del fold, las predicciones fuera de fold.
- **Sin sobreajuste:** train y test se diferencian en 0.0006 de AUC y 0.1 puntos de accuracy y F1. El AUC de test varía más entre folds (desviación 0.007) que el de train (0.002).
- **Matriz de confusión media del modelo final** (% del total, corte 0.5, test): 43.3 % no divorcios y 35.1 % divorcios bien clasificados, 10.7 % falsos positivos y 11.0 % falsos negativos. Con el corte de Youden los falsos negativos bajan al 9.4 % y los falsos positivos suben al 12.6 %.
- Los otros 10 exportados dan las mismas métricas (diferencias ≤ 0.001). Las métricas de cada fold, las matrices de train y test con los dos cortes y el AUC con 1 base están en el HTML y en `07_metricas_exportados.rds`.

**Conclusiones principales**
- **La ingeniería de variables funciona:** frente a las variables sin transformar aporta 33 diezmilésimas de AUC, sobre todo por las formas de `years_married` y de la edad y por el log.
- **Las decisiones que el AIC tomó por poco no se notan en la validación cruzada:** dummies, interacción, `desprecio_sin_reparacion` y `religious_attendance`. Quitándolas (B5) se mantiene el mismo AUC con 25 coeficientes, y el modelo final es aún más simple (23).
- **De las variables nuevas, solo aporta `prop_vida_casado`.** Ni penalizar ni añadir interacciones mejora.
- **Promediar las 5 bases de MICE mejora la predicción:** el AUC de CV sube de 0.8630 a 0.8661 en todos los modelos exportados por igual, así que no cambia la elección del modelo.
- **La logística (AUC 0.8630 con la base 1; 0.8661 con 5 bases) queda por encima del kNN (0.8582; 0.8614)** y es la referencia para el resto de modelos.

## 8. Árboles de decisión (CART): conclusiones

Script: `CART/Modelos_CART.Rmd`. Genera `CART/modelos_cart/09_resultados_cart.rds` y las submissions `submission_cart_top1..5_*.csv`. La carpeta `modelos_cart/cache` solo acelera la ejecución y puede borrarse.

**Planteamiento**
- Árboles de clasificación con `rpart`. **Solo postpoda con cp:** se crece el árbol máximo (cp = 0) y se poda con una rejilla de 41 cp (0 y 40 valores entre 10⁻⁶ y 0.032, en escala log). Después, como alternativa, una búsqueda en rejilla de la prepoda (laboratorio de poda).
- **Datos:** la base 1 de MICE (`03_datos_outliers.rds`), con binarias 0/1 y ordinales como entero. Reproduce `04_feature_arboles.rds` (diferencia 0). Las variables nuevas se calculan con los parámetros de la ingeniería de variables y reproducen `04_feature_completa.rds` (diferencia 0). Para T9, `01_datos_eda.rds` (con NA).
- **Validación:** los mismos 5 folds estratificados que el kNN y la logística. KPI: AUC medio de los 5 folds. Todo lo que se aprende de los datos (cp por `xerror`, variables de T4, reglas de asociación, terciles de la discretización) se calcula dentro de cada fold, con su 80 % de entrenamiento.
- **Cuatro criterios para el cp** (cada uno da un candidato):
  - `xerror_min`: cp del `xerror` mínimo de la validación interna de `rpart` (10 folds dentro del 80 %), como en clase;
  - `xerror_1se`: el árbol más pequeño con `xerror` ≤ mínimo + `xstd` (regla 1-SE);
  - `auc_max`: el cp de la rejilla con mayor AUC medio de validación en los 5 folds comunes;
  - `auc_1se`: el cp más grande cuyo AUC no queda por debajo del máximo en más de un error estándar de la diferencia pareada (la misma regla que el k del kNN y el λ de la logística).
- **Conjuntos de variables:**
  - **S1** (15): las que superan a su variable sombra en CART en las 5 repeticiones (ingeniería de variables);
  - **S2** (18): las 21 originales sin `both_employed`, `cohabited_before` ni `religious_attendance` (las mismas que el kNN y la logística);
  - **S3** (29): S2 + las 11 variables nuevas que combinan dos o más variables (`jinetes`, `interacciones`, `edad_final`, `indice_conflicto`, `pc1_dinamica`, `conflictos_por_actividad`, `log_ingresos_persona`, `hijos_por_anio`, `prop_vida_casado`, `hijo_previo_sin_hijos`, `desprecio_sin_reparacion`). No entran las binarias de una sola variable: el árbol ya hace ese corte.
- **Transformaciones:** log, Box-Cox, splines y bisagra no se usan. Un árbol solo usa el orden de los valores, así que una transformación creciente da el mismo árbol. Lo que sí le ayuda son las combinaciones de variables, porque solo corta por una variable cada vez.

**Candidatos** (cada paso parte del mejor árbol hasta ese momento)

| Paso | Qué se prueba |
|---|---|
| T1 | `rpart` por defecto (cp = 0.01, `minsplit` 20), S2 |
| S1, S2, S3 | Los tres conjuntos, Gini, `minbucket` 7, `maxdepth` 30 (`minsplit` = 21), 4 criterios de cp |
| T8 | Entropía (`split = "information"`) con el conjunto ganador |
| Prepoda | Rejilla `minbucket` {7, 20, 50, 100, 200} × `maxdepth` {4, 6, 8, 12, 30}, `minsplit` = max(20, 3 · `minbucket`), con el conjunto y el criterio ganadores. Para cada combinación, cp por AUC máximo; se elige la de menos hojas entre las que no quedan a más de 1 error estándar de la mejor |
| T4 | Solo las variables que el mejor árbol usa en algún corte (en cada fold, las del árbol de ese fold), y se vuelve a crecer y podar |
| T7 | Indicadores 0/1 de los ítems de las reglas extremas (confianza ≥ 0.85) de las dos clases + `years_married`. Eclat repetido en cada fold con su 80 % |
| T9 | S2 sin imputar: `rpart` envía las observaciones con NA por la variable sustituta del corte (`usesurrogate = 2`) |
| Corrección | Corregir las predicciones del mejor árbol con las reglas extremas; entra solo si mejora el AUC en 4 o 5 folds |

**Resultados** (AUC medio de CV con la base 1; entre paréntesis, hojas medias)

| Candidato | `xerror_min` | `xerror_1se` | `auc_max` | `auc_1se` |
|---|---|---|---|---|
| S1 · 15 variables | 0.7863 (202) | 0.7814 (101) | 0.7852 (285) | 0.7838 (92) |
| S2 · 18 originales | 0.7852 (195) | 0.7818 (92) | 0.7851 (296) | 0.7838 (92) |
| S3 · 18 + 11 nuevas | 0.8105 (51) | 0.8075 (23) | 0.8193 (94) | = `auc_max` |
| T8 · entropía, S3 | 0.8149 (44) | 0.8040 (19) | 0.8170 (85) | 0.8160 (39) |
| Prepoda · S3, `minbucket` 20, `maxdepth` 8 | 0.8087 (26) | 0.8056 (18) | 0.8277 (89) | = `auc_max` |
| **T4 · variables del árbol anterior** | 0.8098 (28) | 0.8056 (18) | **0.8278 (90)** | = `auc_max` |
| T7 · indicadores de las reglas | 0.7832 (123) | 0.7802 (64) | 0.7890 (374) | = `auc_max` |
| T9 · S2 sin imputar | 0.7886 (207) | 0.7842 (99) | 0.7877 (283) | 0.7877 (195) |
| T1 · `rpart` por defecto | 0.7177 (4.6) | – | – | – |
| Logística final (referencia) | 0.8630 | – | – | – |

"= `auc_max`": el criterio da el mismo árbol y en el ranking cuenta como duplicado.

- **Las variables nuevas son la mayor mejora** (S2 → S3: de 0.785 a 0.819). `pc1_dinamica` es el primer corte. Además el árbol necesita menos hojas y sobreajusta menos.
- **Prepoda:** `minbucket` 20 y `maxdepth` 8 (89 hojas, cp = 0) añaden +0.008. Queda a 0.0001 de la mejor combinación (`minbucket` 50, `maxdepth` 12, 104 hojas) con menos hojas, y no está en el borde de la rejilla. `maxdepth` 4 limita demasiado (0.782, unas 8 hojas) y `minbucket` 200 también pierde (0.81).
- **Criterio de poda:** con S3 y sus variantes y con T7, elegir el cp por AUC da árboles más grandes y mejores que `xerror` (de +0.002 a +0.019 sobre `xerror_min`). `xerror` mide el error de clasificación con corte 0.5 y no premia ordenar bien las probabilidades. Con S1, S2 y T9 los dos criterios empatan (`xerror_min` incluso +0.001). Los árboles 1-SE por `xerror` de la familia de S3 (~20 hojas, AUC ~0.806) son la opción si se quiere interpretabilidad.
- **Gini y entropía dan prácticamente lo mismo.** Quitar variables (S1 frente a S2, T4) no cambia el AUC.
- **`rpart` por defecto** (cp = 0.01) deja 4-5 hojas y AUC 0.718: hay que crecer el árbol completo y podar.
- **Reglas extremas como variables (T7):** igualan a las 18 originales (0.789 frente a 0.785) pero quedan lejos de S3.
- **Sin imputar (T9):** las variables sustitutas dan el mismo AUC que MICE o algo más (+0.003 con los dos criterios de cp).

**Sobreajuste según el tamaño del árbol** (en el cp de mayor AUC de validación)

| Conjunto | Hojas | AUC train | AUC validación | Diferencia |
|---|---|---|---|---|
| S1 | 285 | 0.842 | 0.785 | 0.057 |
| S2 | 296 | 0.843 | 0.785 | 0.058 |
| S3 | 94 | 0.836 | 0.819 | 0.017 |

Con S1 y S2 el árbol necesita unas 290 hojas, aun así se queda en 0.785 y sobreajusta mucho más. Con el árbol final, AUC de train de los folds 0.847 frente a 0.828 en validación: sobreajuste moderado.

**Modelo final: `T4_auc_max`**
- Gini, `minsplit` 60, `minbucket` 20, `maxdepth` 8, cp = 0 (por AUC máximo), con las variables que usa el árbol con prepoda (18.8 de media por fold). Con todo train (base 1): 82 hojas y 15 variables (`pc1_dinamica`, `years_married`, `education_level`, `marriage_number`, `edad_final`, `defensiveness`, `indice_conflicto`, `financial_stress`, `household_income_usd`, `contempt`, `prop_vida_casado`, `child_before_marriage`, `repair_attempt_success`, `log_ingresos_persona` y `age_at_marriage`).
- **AUC de CV 0.8278** con la base 1. Frente a la logística: −0.035 (error estándar 0.0014), **peor en los 5 folds**; correlación de las predicciones 0.895.
- **Lectura:** el primer corte es `pc1_dinamica` y el segundo `years_married`. Dinámica mala con menos de 13 años casados: 76 % de divorcio. Dinámica buena con 12 años o más: 13 %. Dentro de los matrimonios cortos, un nivel educativo bajo y ser el segundo matrimonio o posterior suben el riesgo.
- **Curva de `xerror`** (árbol máximo con todo train): mínimo con 44 cortes (0.522) y regla 1-SE con 22 cortes (0.527). Se aplana a partir de unos 20 cortes.
- **Importancia por permutación:** `pc1_dinamica` (0.144), `years_married` (0.083), `marriage_number` (0.022), `education_level` (0.015), `edad_final` (0.013) e `indice_conflicto` (0.010); el resto, < 0.002. `years_married` pesa lo mismo que en la logística (0.083). `pc1_dinamica` absorbe el efecto de las variables de dinámica, que en la logística entran por separado.
- **Importancia de `rpart`** (`variable.importance`): `pc1_dinamica` 24 %, `indice_conflicto` 23 %, `years_married` 12 %. `indice_conflicto`, `contempt` y `defensiveness` salen altas porque esta medida suma la mejora también como sustitutas: el árbol las usa en pocos cortes, y están muy correlacionadas con `pc1_dinamica`.

**Puntos de corte** (predicciones fuera de fold del modelo final)

| Corte | Accuracy | Precisión | Recall | Especificidad | F1 |
|---|---|---|---|---|---|
| 0.30 | 0.724 | 0.650 | 0.867 | 0.602 | 0.743 |
| 0.408 (Youden) | 0.753 | 0.711 | 0.780 | 0.730 | 0.744 |
| 0.50 | 0.753 | 0.737 | 0.719 | 0.782 | 0.728 |
| 0.70 | 0.737 | 0.795 | 0.578 | 0.873 | 0.669 |

- El AUC no depende del corte; las métricas de clase sí. La accuracy es casi plana entre 0.35 y 0.65 (0.745-0.754): el corte solo decide el equilibrio entre recall y especificidad.
- Por fold (corte 0.5): accuracy 0.753 ± 0.008, recall 0.719 ± 0.021, especificidad 0.782 ± 0.008, F1 0.728 ± 0.012. Matriz de confusión media (% del total): VP 33.1 · FP 11.8 · FN 12.9 · VN 42.2; con Youden (elegido con los otros 4 folds), VP 35.5 · FP 14.3 · FN 10.5 · VN 39.7.

**Reglas de asociación frente al árbol** (reglas obtenidas en cada fold)
- El 40.5 % de los individuos cumple alguna regla extrema; el 6.2 % (2 227) tiene una predicción del árbol contraria a la regla.
- En esas contradicciones la tasa real de divorcio queda entre el árbol y la regla, mucho más cerca del árbol: cuando la regla dice divorcio, tasa real 0.441 (árbol 0.277, regla 0.873); cuando dice no divorcio, 0.578 (árbol 0.701, regla 0.132). Fuera de muestra, las reglas no mantienen su confianza justo donde contradicen al árbol. Una razón es que las reglas no usan `years_married` y el árbol sí.
- Ninguna corrección mejora: sustituir por la confianza de la regla −0.022 (0 folds), media de árbol y regla −0.0002 (3 folds), girar 1 − p −0.011 (0 folds).

**Promediar las 5 bases de MICE**
- Cada modelo exportado se reentrena con todo train en las 5 bases y se promedian las probabilidades de test.
- **AUC de CV promediando las 5 bases:** 0.843 el mejor árbol (frente a 0.828 con la base 1). Hay dos motivos: el árbol tiene mucha varianza, y un árbol solo da tantas probabilidades distintas como hojas, mientras que la media de 5 árboles ordena a los individuos con más detalle.
- No es comparable con el 0.863 de la logística, que es de la base 1. Promediando bases, la logística sube a ~0.866 (análisis de la carpeta `Final`), así que la distancia baja a ~0.023 pero se mantiene.
- Las probabilidades de test tienen la misma media que las de validación (0.46, igual que la proporción de divorcios) y están algo menos concentradas en los extremos, porque son la media de 5 árboles.

**Comprobaciones:** `caret::train(method = "rpart")` con los mismos folds reproduce el AUC de la rejilla propia (diferencia máxima 0.0007, solo con cp muy pequeños, porque `caret` detiene el crecimiento con cp en lugar de podar el árbol con cp = 0). Con `oneSE` elige cp = 0.00059, el mismo que `auc_1se` con S2. El AUC propio coincide con el de `pROC`.

**Submissions** (`CART/modelos_cart/`; 9 001 filas, ID y probabilidad con 6 decimales; el formato se comprueba al escribirlas)

| Fichero | Modelo | AUC CV base 1 | AUC CV 5 bases |
|---|---|---|---|
| **`submission_cart_top1_T4_auc_max.csv`** | **T4, prepoda, cp por AUC** | **0.8278** | **0.8434** |
| `submission_cart_top2_prepoda_S3_mb20_md8_auc_max.csv` | S3 con prepoda | 0.8277 | 0.8431 |
| `submission_cart_top3_S3_auc_max.csv` | S3 | 0.8193 | 0.8374 |
| `submission_cart_top4_T8_S3_entropia_auc_max.csv` | S3, entropía | 0.8170 | 0.8360 |
| `submission_cart_top5_T8_S3_entropia_auc_1se.csv` | S3, entropía, 1-SE | 0.8160 | 0.8320 |

La 1 y la 2 son prácticamente el mismo árbol (correlación 0.998 en test): basta con subir la 1. Todas tienen correlación ≥ 0.96 con la primera.

**Conclusiones principales**
- **El mejor árbol (AUC 0.828) queda 0.035 por debajo de la logística (0.863)** y pierde en los 5 folds. La relación con el divorcio es casi aditiva en el logit, y un árbol la aproxima con escalones.
- **Lo que más ayuda al árbol son las variables nuevas** (+0.034), sobre todo `pc1_dinamica`: le dan hecha la combinación lineal de la dinámica de pareja. En la logística no aportaban porque son sumas de columnas que ya tiene.
- **Hay que crecer el árbol completo y podar:** `rpart` por defecto se queda en 0.718. Con las variables nuevas, elegir el cp por AUC es mejor que por `xerror`, y la prepoda añade +0.008.
- **Las reglas extremas no mejoran el árbol**, ni como variables ni para corregir sus predicciones: en las contradicciones acierta más el árbol.
- **El árbol es inestable:** promediar los árboles de las 5 bases sube el AUC a 0.843. Apunta a que bagging / random forest debería mejorar.
- **Limitación:** el conjunto, el criterio y la rejilla se eligen con los mismos folds con que se evalúan, así que el AUC del ganador es algo optimista (poco, porque las diferencias entre los mejores son pequeñas).

## 9. Bagging y random forest: conclusiones

Script: `Bagging/Modelos_bagging.Rmd`. Genera `Bagging/modelos_bagging/10_resultados_bagging.rds`, `10_metricas_exportados.rds` y las submissions `submission_rf_top1..5*.csv`. Resumen de la metodología: `Bagging/Resumen_bagging.docx`. La carpeta `modelos_bagging/cache` solo acelera la ejecución y puede borrarse.

**Planteamiento**
- Bosques de probabilidad con `ranger` (`probability = TRUE`): la probabilidad es la media, entre los árboles, de la proporción de divorcios en la hoja. Bagging = `mtry` igual al nº de variables; random forest = `mtry` menor.
- **Validación:** los mismos 5 folds estratificados que el kNN, la logística y CART, con un bucle propio. Para cada configuración, tres AUC: validación (con él se elige), OOB (comprobación; correlación 0.993 con el de validación) y train (para medir el sobreajuste).
- **Regla de elección** en todas las fases: se descartan las configuraciones con AUC train − AUC validación > 0.05 (sobreajuste); entre las demás, la regla 1-SE pareada (la del kNN, la logística y CART) con la más sencilla.
- **Conjuntos de variables:** S21 (las 21 originales), S18 (las del kNN y la logística), S19 (S18 + `religious_attendance`), S29 (S18 + las 11 nuevas, el mejor de CART) y S30 (S29 + `religious_attendance`).
- **Número de árboles:** 500, el menor nº cuyo AUC queda a menos de 0.0005 del máximo de la curva (0.8499 frente a 0.8503 con 1 500). Se usa en todo el script.

**Fases** (cada una parte de lo elegido en la anterior; fases 1-4 con la base 1)

| Paso | Qué se prueba | Elegido (AUC val.; diferencia train − val.) |
|---|---|---|
| Conjunto provisional | RF por defecto (`mtry` √p, hoja 1) en los 5 conjuntos; solo para explorar | S21 (0.8502; 0.150) |
| 1. `mtry` × hoja | Gini, 11 `mtry` × 10 hojas (1-500) | `mtry` 2, hoja 150 (0.8504; 0.049) |
| 2. Profundidad | sin límite, 6, 10, 15, 20 | sin límite |
| 3. Conjunto × regla × `mtry` × hoja | 5 conjuntos × Gini/extratrees × `mtry` 2-20 × hojas (Gini 150-300; extratrees 40-200) | **S18, extratrees, `mtry` 4, hoja 80 (0.8557; 0.044)** |
| 4. Cortes al azar | `num.random.splits` 1 o 5 | 1 (con 5, diferencia 0.060) |
| 5. Imputación | 1, 5 o 10 bases de MICE; sin imputar (`na.learn`) | **10 bases (0.8592; 0.044)** |
| 6. Pareto 80 % | variables que suman el 80 % de la importancia (impureza) | todas (Pareto: 0.8455) |

**Resultados**
- **Sin limitar las hojas el bosque memoriza:** con los valores por defecto el AUC de train es 1 y la diferencia 0.15. Con hojas de 1 a 80 (Gini) todas las combinaciones sobreajustan; la primera válida (hoja 150) pierde solo 0.002 de AUC.
- **Bagging < random forest:** bagging S18 0.8444, RF por defecto S18 0.8493 (los dos sobreajustan), RF elegido 0.8557 con la base 1.
- **Extratrees gana a Gini en los 5 conjuntos** (+0.004 a +0.006, mejor en los 5 folds de cada uno). Sobreajusta menos y permite hojas de 80 en lugar de 150-200.
- **El conjunto apenas importa:** los mejores de cada conjunto con extratrees van de 0.8551 (S21) a 0.8560 (S30). S18 entra en la regla 1-SE y es el más sencillo. Las variables nuevas, que en CART eran la mayor mejora (+0.034), aquí no aportan; `religious_attendance` tampoco.
- **Promediar bases ayuda:** de 0.8557 (1 base) a 0.8589 (5) y 0.8592 (10). Sin imputar sobreajusta (diferencia 0.084).
- **Rejilla comprobada:** ningún ganador queda en el borde. Con S29 y S30, `mtry` 15 y 20 sobreajustan con hoja 80 y dan menos AUC con hoja 150.

**Modelo final**
- `ranger` con extratrees (1 corte al azar), `mtry` 4, `min.node.size` 80, sin límite de profundidad, S18 y 500 árboles repartidos entre las 10 bases de MICE (50 por base).
- **AUC de CV 0.8592** (OOB 0.8587, train 0.9034, diferencia 0.044); por fold, de 0.8516 a 0.8678. Con la base 1, 0.8557.
- **Importancia por permutación:** `years_married` (0.076), `contempt` (0.036), `marriage_number` (0.025), `education_level` (0.019) y `repair_attempt_success` (0.016). Por impureza, 10 de las 18 variables suman el 80 %.
- **Calibración:** probabilidades encogidas hacia el centro (decil más bajo 0.12 predicho frente a 0.03 real; el más alto, 0.82 frente a 0.94). No afecta al AUC.

**Puntos de corte** (predicciones fuera de fold, 10 bases)

| Corte | Accuracy | Precisión | Recall | Especificidad | F1 |
|---|---|---|---|---|---|
| 0.40 | 0.759 | 0.688 | 0.872 | 0.663 | 0.769 |
| 0.463 (Youden) | 0.776 | 0.741 | 0.789 | 0.765 | 0.764 |
| 0.50 | 0.776 | 0.771 | 0.731 | 0.815 | 0.750 |
| 0.60 | 0.741 | 0.847 | 0.534 | 0.918 | 0.655 |

**Submissions** (`Bagging/modelos_bagging/`; extratrees, 10 bases, 500 árboles)

| Fichero | Configuración | AUC CV | Diferencia | Cor. con el elegido |
|---|---|---|---|---|
| `submission_rf_top1.csv` | S29, `mtry` 11, hoja 80 | 0.8594 | 0.048 | 0.981 |
| `submission_rf_top2.csv` | S30, `mtry` 11, hoja 80 | 0.8594 | 0.048 | 0.981 |
| `submission_rf_top3.csv` | S29, `mtry` 8, hoja 80 | 0.8592 | 0.045 | 0.982 |
| **`submission_rf_top4_elegido.csv`** | **S18, `mtry` 4, hoja 80** | **0.8592** | **0.044** | **1** |
| `submission_rf_top5.csv` | S19, `mtry` 4, hoja 80 | 0.8590 | 0.045 | 0.998 |

Las 5 tienen el mismo AUC (diferencias ≤ 0.0004). El elegido sale cuarto porque se elige con la regla 1-SE, no por el máximo. Como segunda submission, el top1: mismo AUC y la más distinta del elegido.

**Comprobaciones:** `caret::train(method = "ranger")` con los mismos folds reproduce el AUC del bucle propio (diferencia máxima 0.00035). El AUC propio coincide con el de `pROC`. La curva de árboles del modelo elegido se estabiliza a partir de 300. Las probabilidades de test tienen media 0.46, igual que la proporción de divorcios.

**Conclusiones principales**
- **El random forest (0.8557 con la base 1) mejora mucho a CART (0.8278) y queda cerca del kNN (0.8582), pero por debajo de la logística (0.8630).** Con su imputación: RF 0.8592 frente a CART con 5 bases 0.8434 y logística ~0.866.
- **Promediar árboles corrige la inestabilidad de CART:** +0.028 sobre el mejor árbol con la base 1. Lo que más aporta dentro del bosque es extratrees (+0.005) y promediar bases de MICE (+0.0035).
- **El sobreajuste se controla con la hoja mínima:** el bosque por defecto memoriza el entrenamiento (AUC de train 1). Con hojas de 80 y extratrees la diferencia baja a 0.044 sin perder AUC.
- **Las variables nuevas no ayudan al bosque:** al promediar muchos árboles ya combina variables, que es lo que aportaban a un árbol solo.
- **Limitación:** las fases se eligen con los mismos folds con que se evalúan, así que el AUC del ganador es algo optimista (poco, porque las diferencias entre los mejores son de milésimas).
