# Word2Vec desde cero — Grupo 6 (ESPOCH)

Implementación desde cero en Python (NumPy puro) del modelo **Word2Vec (*skip-gram* con muestreo negativo)** para aprendizaje autosupervisado de representaciones de palabras en español.

- **Asignatura:** Base de Conocimiento — Carrera de Software (Séptimo semestre, ESPOCH - FIE - EIS)
- **Repositorio:** https://github.com/SANDMANDARKBOSS/word2vec-grupo6
- **Metodología:** CRISP-ML(Q)

## Integrantes y roles

| Integrante | Rol / Aporte principal |
| :--- | :--- |
| Nuria Velez | Coordinación, descripción y usos (C1), fundamento teórico y ejemplo a mano (C2), referencias IEEE |
| Alejandro Villena | Metodología CRISP-ML(Q), discusión y conclusiones, integración del informe en LaTeX |
| Jhonatan Guanulema | Estructura del repositorio y README, corpus normativo ESPOCH–CES y preprocesamiento, pruebas unitarias (`pytest`) y conteo de parámetros (C4) |
| Sariri Saransig | Implementación desde cero de `Word2VecPropio` en NumPy (C3) |
| Dennis Guallinas | Experimentación controlada con semillas y evaluación de analogías (C5) |
| Sebastián Yambay | Simulador interactivo en Streamlit y cuaderno de demostración (C6) |

## Estructura del repositorio

```text
word2vec-grupo6/
├── README.md                          # Documentación general e instrucciones de ejecución
├── requirements.txt                   # Dependencias del proyecto
├── pytest.ini                         # Configuración de rutas para pytest
├── src/
│   ├── __init__.py
│   └── modelo_propio.py               # Clase Word2VecPropio (NumPy puro)
├── datos/
│   ├── corpus.txt                     # Corpus Normativo ESPOCH-CES (12 documentos, 199 560 palabras)
│   ├── preprocesar.py                 # Limpieza, segmentación en oraciones y tokenización
│   └── fuentes_pdf/
│       └── resumen_fuentes.json       # Registro y URLs oficiales de los 12 documentos
├── tests/
│   ├── test_preprocesar.py            # Pruebas del corpus y preprocesamiento
│   └── test_word2vec.py               # Verificación del ejemplo a mano y propiedades del modelo
├── notebooks/
│   ├── experimentos.ipynb             # Experimentos controlados (C5)
│   └── demo.ipynb                     # Cuaderno de demostración para la defensa
├── simulador/
│   └── app.py                         # Simulador interactivo paso a paso (Streamlit)
├── presentacion/                      # Diapositivas de la defensa
└── informe/                           # Código fuente LaTeX del informe final
```

## Instalación

```bash
git clone https://github.com/SANDMANDARKBOSS/word2vec-grupo6.git
cd word2vec-grupo6
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Cómo ejecutar cada componente

Todo el proyecto funciona **sin conexión a internet** (el corpus está incluido en `datos/corpus.txt`).

1. **Preprocesamiento y estadísticas del corpus:**
   ```bash
   python datos/preprocesar.py
   ```

2. **Verificación y pruebas unitarias (ejemplo a mano y propiedades del modelo):**
   ```bash
   pytest -v
   ```

3. **Uso básico del modelo desde Python:**
   ```python
   from datos.preprocesar import preprocesar_corpus
   from src.modelo_propio import Word2VecPropio

   oraciones = preprocesar_corpus()
   modelo = Word2VecPropio(dimension=50, ventana=2, negativas=5, tasa=0.025, epocas=5, frecuencia_minima=3, random_state=42)
   modelo.entrenar(oraciones)
   print(modelo.mas_similares("estudiante", n=5))
   ```

4. **Simulador interactivo (Streamlit):**
   ```bash
   streamlit run simulador/app.py
   ```
