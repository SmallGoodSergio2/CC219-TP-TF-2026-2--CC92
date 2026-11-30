# Amazon: sistema inteligente de clasificación de productos y sentimientos de usuarios

**Curso:** 1ACC0219 – Aplicaciones de Data Science · Sección 4894 · 2026-02
**Universidad:** Universidad Peruana de Ciencias Aplicadas (UPC) – Ciencias de la Computación
**Profesor:** Richard Fernando Fernandez Vasquez

## Objetivo del trabajo

Transformar el texto no estructurado de las reseñas de productos Amazon en información categorizada mediante dos tareas de clasificación de texto:

1. **Sentimiento:** ¿es posible clasificar automáticamente una reseña como *positiva*, *neutral* o *negativa* a partir de su contenido textual (`reviews.text`)? La etiqueta se construye desde la calificación: 1-2 estrellas = negativo, 3 = neutral, 4-5 = positivo.
2. **Familia de producto:** ¿es posible identificar a qué familia pertenece el producto (Echo / Tap (Alexa), Kindle e-readers, Fire TV, Tablets Fire, Fundas y protectores, Accesorios) usando solo el texto de la reseña? La etiqueta se obtiene del nombre del producto, que **no** se usa como predictor para evitar fuga de información.

## Integrantes

| Nombre | Código |
|---|---|
| Becerra Salas, Joaquin Estuardo | 20231F717 |
| Parra Flores, Franco Andre | U202322315 |
| Saavedra Cervera, Sergio Andres | U202321420 |

## Descripción del dataset

- **Archivo:** `7817_1.csv` (1 597 registros × 27 columnas; cada fila es una reseña con metadatos del producto y texto libre).
- **Origen:** Datafiniti, *Consumer Reviews of Amazon Products* (base de productos de Datafiniti). Copia usada para la descarga automática en Kaggle: [`yasserh/amazon-product-reviews-dataset`](https://www.kaggle.com/datasets/yasserh/amazon-product-reviews-dataset).
- **Variables principales:** `name`, `brand`, `categories`, `reviews.rating`, `reviews.text` (variable principal), `reviews.title`, `reviews.date`, `reviews.numHelpful`, `reviews.doRecommend`.
- **Calidad de los datos:** 420 reseñas sin calificación (26.3 %), 3 columnas totalmente vacías, `reviews.doRecommend` con 66.25 % de nulos y marca casi constante (Amazon). Se eliminan textos repetidos y el residuo "Read more".
- **Corpus depurado:** 908 reseñas únicas con calificación. Hay desbalance marcado: 84.4 % positivas, 7.9 % negativas y 7.7 % neutrales; Echo / Tap (Alexa) concentra el 68 % de las reseñas y Accesorios solo 4.

## Metodología

1. **EDA y normalización:** carga (pandas y Polars), completitud, duplicados, limpieza de texto, construcción de `sentimiento` y `familia_producto`, longitud y términos frecuentes.
2. **Representación:** TF-IDF (unigramas y bigramas).
3. **Modelos:** Regresión Logística, LinearSVC y Multinomial Naive Bayes, con partición estratificada 80/20, validación cruzada y optimización de hiperparámetros con `GridSearchCV`.
4. **Métricas:** accuracy, precision, recall, F1, **F1 macro** (por el desbalance) y matriz de confusión.

## Estructura del repositorio

```
CC219-TP-TF-2026-2-CC92/
├── data/
│   ├── 7817_1.csv                  # dataset original
│   ├── dataset_limpio.csv          # dataset preparado para el análisis
│   ├── resultados_modelos.csv      # comparativa de modelos
│   └── resultados_optimizados.csv
├── code/
│   └── CC219_Amazon_Clasificacion_Hito1_Hito2.ipynb
├── figures/                        # figuras generadas por el notebook
└── README.md
```

## Cómo ejecutar

```bash
pip install pandas numpy matplotlib scikit-learn kagglehub
# opcional: polars
jupyter notebook code/CC219_Amazon_Clasificacion_Hito1_Hito2.ipynb
```

La celda 1.0 del notebook descarga el dataset con `kagglehub` y lo copia a `data/7817_1.csv` si todavía no existe. Si Kaggle solicita autenticación, usa `kagglehub.login()` o las variables de entorno `KAGGLE_USERNAME` y `KAGGLE_KEY`.

## Resultados

> **Completar con los valores obtenidos al ejecutar el notebook** (conjunto de prueba).

| Tarea | Mejor modelo | Accuracy | F1 macro |
|---|---|---|---|
| Sentimiento | [modelo] | [x] | [y] |
| Familia de producto | [modelo] | [x] | [y] |

## Conclusiones

> **Completar con los resultados reales antes de entregar.** Texto base:

Se aplicó minería de textos con representación TF-IDF y tres clasificadores (Regresión Logística, LinearSVC y Multinomial Naive Bayes) sobre 908 reseñas únicas de productos Amazon. Para la clasificación de **sentimiento**, el mejor modelo fue **[modelo]**, con accuracy de **[x]** y F1 macro de **[y]**; para la **familia de producto**, **[modelo]** alcanzó accuracy de **[x]** y F1 macro de **[y]**. El fuerte desbalance de clases hace que la accuracy por sí sola sea engañosa, y las clases minoritarias (neutral, negativo y Accesorios) presentan menor desempeño. Como trabajo futuro se propone ampliar el corpus con el conjunto completo de Datafiniti (más de 34 000 reseñas), balancear las clases, probar embeddings o modelos Transformer preentrenados y desarrollar una interfaz sencilla para usuarios de negocio.

## Licencia

- **Código:** [elegir: p. ej., MIT]. Si eliges MIT, agrega un archivo `LICENSE` en la raíz del repositorio.
- **Datos:** el dataset pertenece a Datafiniti y se redistribuye según los términos indicados en su página de Kaggle; revísalos antes de publicar el CSV en el repositorio.
