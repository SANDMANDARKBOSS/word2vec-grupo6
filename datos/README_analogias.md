# Analogías candidatas para C5

`analogias.csv` contiene 25 preguntas candidatas de singular a plural. Cada fila sigue la relación `a : b :: c : respuesta_esperada`, evaluada con `vector(b) - vector(a) + vector(c)` y similitud coseno top-1. Los campos son:

- `categoria`: tipo de relación; aquí todas son de pluralización.
- `a`, `b`, `c`, `respuesta_esperada`: cuatro palabras en minúsculas.
- `estado_vocabulario`: `validado_en_cortes_preprocesados` indica que los cuatro términos están en el vocabulario construido a partir de los cortes de 25 %, 50 % y 100 % con frecuencia mínima 1, 3 y 5.
- `nota`: observaciones puntuales.

En cada configuración del experimento se vuelve a calcular la cobertura sobre el vocabulario de `Word2VecPropio`. Los OOV y la cobertura quedan registrados en `resultados/c5/resultados_por_semilla.csv`.

Estas analogías se construyeron para este corpus normativo y no son un benchmark externo ni una prueba amplia de semántica. Por eso los resultados se interpretan como exactitud en esta lista concreta; no como calidad general de Word2Vec.
