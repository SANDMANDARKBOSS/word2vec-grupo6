# Experimentos y resultados (C5) — borrador de Dennis Uquillas

> **C5 ejecutado con el corpus y la clase del repositorio.** Las tablas, figuras y conclusiones de abajo corresponden a corridas reales. El equipo debe revisar y aceptar el baseline, las semillas y el protocolo de analogías antes de la entrega final.

## Objetivo

Evaluar cómo cambian las representaciones obtenidas por `Word2VecPropio` al modificar hiperparámetros y condiciones del corpus. Se estudiarán seis factores indicados en la guía y el reparto: ventana, dimensión, cantidad de muestras negativas, submuestreo, frecuencia mínima y tamaño del corpus. La evaluación cuantitativa queda sujeta a acordar una métrica compatible con el vocabulario y con la implementación del grupo.

## Diseño experimental

Se utilizará el corpus español incluido en el repositorio. El manifiesto declara 12 documentos y 199 560 palabras en el corpus reunido. Al ejecutar el preprocesador real, el 100 % queda en 10 782 segmentos y 197 108 tokens; el vocabulario contiene 8 258 palabras con frecuencia mínima 1, 4 267 con mínimo 3 y 3 117 con mínimo 5. La diferencia respecto al conteo del manifiesto corresponde a la segmentación/limpieza y al descarte de segmentos con menos de dos tokens. En cada bloque se cambia un solo factor y se mantienen constantes los restantes. El perfil de referencia operativo es ventana=2, dimensión=50, K=5, submuestreo activado, frecuencia mínima=3, tasa=0,025, cinco épocas y 25 % del corpus para los cinco barridos de hiperparámetros. Se usa 25 % como baseline para mantener viable la matriz; el bloque de tamaño compara 25 %, 50 % y 100 %. El baseline es una decisión de diseño, no un valor prescrito por los documentos.

Cada configuración se repetirá con las semillas fijas propuestas 11, 23, 37, 51 y 69. Se utilizarán las mismas semillas en los niveles de un bloque para facilitar la comparación. El tamaño del corpus se implementa con una permutación fija de los segmentos preprocesados (semilla de selección 2026) y prefijos anidados que alcanzan 25 %, 50 % y 100 % del presupuesto de tokens; se registrarán tanto segmentos como tokens efectivos. Así las muestras son anidadas y la misma selección se usa en todas las semillas de entrenamiento. Se reportará media y desviación estándar muestral (`ddof=1`), conservando cada observación. Estos valores de semillas y la regla de muestreo son propuestas operativas para confirmar con el equipo.

| Experimento | Pregunta | Variable y valores | Hipótesis previa |
|---|---|---|---|
| Ventana | ¿Cuánto contexto conviene mirar para obtener vecinos útiles? | 1, 2, 5 | Una ventana mayor puede capturar asociaciones temáticas más amplias, mientras una menor puede privilegiar relaciones locales. El efecto depende del corpus y debe medirse. |
| Dimensión | ¿Más dimensiones mejoran la calidad de las palabras similares? | 10, 50, 100 | Una dimensión mayor podría representar más matices, aunque requiere más datos y entrenamiento y no garantiza una mejora en este corpus. |
| Negativas | ¿Qué efecto tiene aumentar el número de muestras negativas K? | 1, 5, 15 | Más negativas pueden aportar una señal de contraste más rica, con más costo de entrenamiento; el beneficio podría estabilizarse. |
| Submuestreo | ¿El submuestreo ayuda a representar palabras menos frecuentes? | sin, con | Podría reducir el dominio de las palabras muy frecuentes y mejorar el aprendizaje de otras, aunque descartar contexto en exceso puede perjudicar. El umbral depende de la clase real. |
| Frecuencia mínima | ¿Cómo cambia la calidad al excluir palabras raras? | 1, 3, 5 | Un mínimo mayor reduce vocabulario y conteos escasos, pero puede eliminar palabras informativas y reducir las analogías evaluables. |
| Corpus | ¿Cuánto texto hace falta? | 25 %, 50 %, 100 % | Más texto podría mejorar cobertura y estabilidad, con mayor costo de cómputo y posibles rendimientos decrecientes. Las particiones se harán deterministas y anidadas. |

Los demás parámetros se mantienen idénticos en el cuaderno: tasa=0,025 y cinco épocas. La clase real acepta los seis factores, `random_state`, tasa y épocas. El corpus preprocesado se encuentra dentro del intervalo de 100 000 a 500 000 palabras señalado en la guía.

## Evaluación

El reparto plantea evaluar palabras similares, analogías y proyecciones 2D sin fijar las métricas. Como protocolo cuantitativo propuesto se implementó exactitud top-1 de analogías por 3CosAdd: se combina el vector de `b - a + c`, se eligen por similitud coseno las palabras candidatas excluyendo `a`, `b` y `c`, y se compara la primera predicción con la respuesta esperada. Solo se puntúan preguntas con los cuatro términos en vocabulario; se informa aparte la cobertura de preguntas evaluables. La frecuencia mínima cambia el vocabulario y por eso puede cambiar la cobertura. Esta métrica debe quedar aprobada por el equipo antes de presentarse como protocolo definitivo.

Los vecinos de cinco anclas se guardan por configuración y semilla como ejemplos cualitativos; no se les asigna una puntuación automática de calidad porque no se adjuntó un conjunto validado de similitud léxica. La proyección PCA del baseline de 25 % (semilla 11) sirve como inspección visual y no sustituye la métrica. Las 25 analogías candidatas del CSV se revisaron contra los vocabularios del corpus completo y los cortes anidados: las 25 están presentes con mínimos de frecuencia 1, 3 y 5 en cada corte antes del submuestreo. Son analogías morfológicas de singular/plural, no un benchmark externo validado. La ejecución guarda resultados por semilla, resumen de media y desviación estándar muestral, vecinos y figuras SVG bajo `resultados/c5/` y `figuras/`.

## Resultados

Se ejecutaron 17 niveles con cinco semillas por nivel. El CSV conserva las 85 filas del diseño (60 entrenamientos únicos; los resultados del baseline se reutilizaron entre bloques). Se reporta exactitud top-1 de analogías y desviación estándar muestral (`ddof=1`). La cobertura fue de 25/25 preguntas (100 %) en todos los niveles. Para generar la PCA tras reanudar el checkpoint se volvió a entrenar el baseline con la semilla 11; esa ejecución auxiliar no se cuenta entre los 60 ajustes experimentales.

| Experimento | Nivel | Exactitud media ± DE | Vocabulario medio | Tiempo medio por entrenamiento |
|---|---:|---:|---:|---:|
| Ventana | 1 | 1,6 % ± 3,6 pp | 1 941 | 2,3 s |
| Ventana | 2 | 0,0 % ± 0,0 pp | 1 941 | 3,4 s |
| Ventana | 5 | 0,0 % ± 0,0 pp | 1 941 | 4,8 s |
| Dimensión | 10 | 0,0 % ± 0,0 pp | 1 941 | 3,4 s |
| Dimensión | 50 | 0,0 % ± 0,0 pp | 1 941 | 3,4 s |
| Dimensión | 100 | 0,0 % ± 0,0 pp | 1 941 | 3,8 s |
| Muestras negativas K | 1 | 0,0 % ± 0,0 pp | 1 941 | 2,8 s |
| Muestras negativas K | 5 | 0,0 % ± 0,0 pp | 1 941 | 3,4 s |
| Muestras negativas K | 15 | 0,8 % ± 1,8 pp | 1 941 | 5,4 s |
| Submuestreo | Sin | 12,8 % ± 3,3 pp | 1 941 | 64,3 s |
| Submuestreo | Con | 0,0 % ± 0,0 pp | 1 941 | 3,4 s |
| Frecuencia mínima | 1 | 1,6 % ± 2,2 pp | 4 818 | 6,6 s |
| Frecuencia mínima | 3 | 0,0 % ± 0,0 pp | 1 941 | 3,4 s |
| Frecuencia mínima | 5 | 0,0 % ± 0,0 pp | 1 271 | 2,7 s |
| Tamaño del corpus | 25 % | 0,0 % ± 0,0 pp | 1 941 | 3,4 s |
| Tamaño del corpus | 50 % | 0,8 % ± 1,8 pp | 2 964 | 10,2 s |
| Tamaño del corpus | 100 % | 0,0 % ± 0,0 pp | 4 267 | 23,0 s |

Los tiempos son mediciones de este entorno y sirven solo para describir el costo relativo. Las gráficas de media y desviación estándar están en `figuras/c5_ventana.svg`, `c5_dimension.svg`, `c5_negativas.svg`, `c5_submuestreo.svg`, `c5_frecuencia_minima.svg` y `c5_tamano_corpus.svg`. La proyección de cinco palabras ancla del baseline de 25 % y semilla 11 está en `figuras/c5_pca_baseline.svg`.

## Análisis y conclusiones

- **Ventana:** la hipótesis de que una ventana mayor capturaría relaciones útiles no se refleja en esta evaluación. Solo ventana 1 tuvo aciertos (2 de 125 preguntas acumuladas en cinco semillas); ventana 2 y 5 tuvieron 0. La diferencia es pequeña y la variabilidad alta en ventana 1.
- **Dimensión:** 10, 50 y 100 dimensiones dieron 0 % de exactitud media. Con esta métrica no hay evidencia de que aumentar dimensión mejorara el resultado.
- **Muestras negativas:** K=15 obtuvo un acierto de 125 (0,8 % medio); K=1 y K=5 no acertaron. El efecto observado es escaso y no demuestra una tendencia estable.
- **Submuestreo:** sin submuestreo alcanzó 12,8 % ± 3,3 pp frente a 0 % con submuestreo. En este diseño de cinco épocas, desactivarlo también aumentó el tiempo medio de 3,4 a 64,3 segundos por entrenamiento, porque se procesaron más pares. La señal favorece “sin” solo para este conjunto de analogías; no basta para afirmar una mejora general de calidad.
- **Frecuencia mínima:** el mínimo 1 alcanzó 1,6 % ± 2,2 pp y amplió el vocabulario medio a 4 818 términos. Los mínimos 3 y 5 obtuvieron 0 %. La diferencia no basta para establecer una ventaja general de conservar palabras raras.
- **Tamaño del corpus:** 50 % logró 0,8 % ± 1,8 pp; 25 % y 100 % obtuvieron 0 %. No se observa una mejora monótona al aumentar texto. El tiempo medio subió de 3,4 s en 25 % a 23,0 s en 100 %.

La exactitud top-1 fue baja en todos los bloques salvo la comparación de submuestreo. La inspección cualitativa del baseline también fue débil: por ejemplo, `investigación` tuvo como vecinos `de`, `para`, `a`, `la` y `el`, con cosenos cercanos a 0,995; `estudiante` tuvo vecinos como `se`, `que` y `ley`. Esto sugiere que las representaciones actuales no ordenan de forma convincente las palabras ancla bajo el baseline. Conviene revisar el comportamiento de entrenamiento y acordar con Sariri cómo interpretar este resultado antes de defender la calidad del modelo.

Las analogías usadas son 25 transformaciones de singular a plural construidas con términos del corpus, no un benchmark académico externo. La cobertura completa elimina el problema de OOV en estas corridas, pero el conjunto es pequeño y estrecho. No se recibió un conjunto gold de similitud léxica; por eso los vecinos se describen cualitativamente y PCA se usa solo para inspección visual. Las conclusiones deben limitarse a esta tarea y a estos hiperparámetros, corpus, cinco semillas y cinco épocas.

## Material listo para integrar

- `resultados/c5/resultados_por_semilla.csv`: observaciones por bloque y semilla, incluidas métricas, vocabulario, tiempo y términos fuera de vocabulario.
- `resultados/c5/resumen_media_desviacion.csv`: medias y desviaciones estándar muestrales.
- `resultados/c5/vecinos_por_semilla.csv` y `vecinos_cualitativos_baseline.csv`: salidas de `mas_similares` para inspección.
- `figuras/`: seis gráficas de resultados y una proyección PCA, generadas desde vectores y mediciones reales.
- `notebooks/experimentos.ipynb` y `notebooks/ejecutar_experimentos.py`: diseño y código reproducible con el corpus y la clase del grupo.

Antes de entregar, Dennis y el equipo deben confirmar que aceptan el baseline de 25 %, las semillas propuestas y el protocolo 3CosAdd. Alejandro puede integrar esta sección y las figuras en el informe; los valores no deben cambiarse al resumirlos en la discusión o el Resumen.
