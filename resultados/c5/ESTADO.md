# Estado de C5

**Completado el 2026-12-09** con `datos/corpus.txt` y `src/modelo_propio.py` del ZIP del grupo.

- 17 niveles, cinco semillas por nivel: 85 filas de resultados.
- 60 entrenamientos únicos; las corridas del baseline se reutilizan entre bloques.
- Analogías: 25 candidatas, 100 % de cobertura en todos los niveles.
- Desviación estándar muestral (`ddof=1`).
- Resumen: `resumen_media_desviacion.csv`.
- Vecinos cualitativos: `vecinos_por_semilla.csv` y `vecinos_cualitativos_baseline.csv`.
- Figuras reales (seis comparaciones y una PCA) en `../../figuras/`.
- La PCA se regeneró con un ajuste auxiliar del baseline, semilla 11; este no se incluye en las 60 configuraciones/semillas reportadas.

El nivel submuestreo sin se ejecutó con cinco semillas y se guardó completo. Las decisiones provisionales de baseline, semillas y métrica están descritas en el notebook y el informe; Dennis y el equipo deben confirmarlas antes de la defensa.
