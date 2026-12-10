"""Simulador interactivo de Word2Vec (C6).

Usa la clase Word2VecPropio del grupo (src/modelo_propio.py) y el corpus
ESPOCH-CES (datos/corpus.txt). Ejecutar desde la raíz del repositorio:

    streamlit run simulador/app.py

Se puede abrir directamente en una época con  ?epoca=N  en la URL.
"""
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from datos.preprocesar import preprocesar_corpus  # noqa: E402
from src.modelo_propio import Word2VecPropio  # noqa: E402

# Costo aproximado por par (centro, contexto) en microsegundos, medido con
# la clase del grupo con el corpus completo: ~41 µs + ~2,2 µs por negativa.
US_FIJO, US_NEGATIVA = 41.0, 2.2
LIMITE_SEG = 115  # el proyecto pide que todo corra en menos de 2 minutos

# Palabras vacías que no se dibujan en el gráfico (sí se entrenan)
VACIAS = set("""de la el y en del los a que o las para con se por al su un una
sus lo no es como le les ser este esta estos estas cada otro otra sin sobre
entre según hasta desde cuando donde mediante así e u ni ya sea será serán
dicho dicha dichos dichas cual cuales mismo misma tanto toda todo todos todas
cuyo cuya bajo ante tal tales art literal numeral""".split())


# ------------------------------------------------------------- funciones
@st.cache_data
def cargar_corpus():
    return preprocesar_corpus()


@st.cache_data
def fraccion_corpus(porcentaje):
    """Toma un porcentaje de oraciones, siempre las mismas (semilla fija)."""
    oraciones = cargar_corpus()
    orden = np.random.default_rng(2026).permutation(len(oraciones))
    n = max(1, int(len(oraciones) * porcentaje / 100))
    return [oraciones[i] for i in sorted(orden[:n])]


def estimar_segundos(corpus, ventana, negativas, epocas, frec_min):
    """Cuenta los pares que se van a generar (sin submuestreo, así que es
    una cota superior) y los multiplica por el costo medido de cada uno."""
    conteo = {}
    for oracion in corpus:
        for p in oracion:
            conteo[p] = conteo.get(p, 0) + 1
    pares = 0
    for oracion in corpus:
        n = sum(1 for p in oracion if conteo[p] >= frec_min)
        for d in range(1, ventana + 1):
            pares += 2 * max(0, n - d)
    return pares * epocas * (US_FIJO + US_NEGATIVA * negativas) / 1e6


@st.cache_resource(show_spinner=False)
def entrenar(porcentaje, dim, ventana, negativas, tasa, epocas, semilla, submuestreo, frec_min):
    modelo = Word2VecPropio(dimension=dim, ventana=ventana, negativas=negativas,
                            tasa=tasa, epocas=epocas, frecuencia_minima=frec_min,
                            submuestreo=submuestreo, random_state=semilla)
    inicio = time.time()
    modelo.entrenar(fraccion_corpus(porcentaje))
    return modelo, time.time() - inicio


def similares(W, vocab, palabra, n):
    """Similitud coseno con los vectores de una época cualquiera
    (misma fórmula que Word2VecPropio.mas_similares)."""
    i = vocab.index(palabra)
    normas = np.linalg.norm(W, axis=1)
    sim = (W @ W[i]) / np.maximum(normas * normas[i], 1e-12)
    sim[i] = -np.inf
    mejores = np.argsort(-sim, kind="stable")[:n]
    return [(vocab[j], float(sim[j])) for j in mejores]


def pca_2d(X, base=None):
    """Proyecta X a 2D. Si se pasa `base` (media, componentes) se reutiliza,
    así los ejes no cambian entre épocas."""
    if base is None:
        media = X.mean(axis=0)
        _, _, Vt = np.linalg.svd(X - media, full_matrices=False)
        base = (media, Vt[:2])
    media, comp = base
    return (X - media) @ comp.T, base


# ------------------------------------------------------------- interfaz
st.set_page_config(page_title="Simulador Word2Vec", layout="wide")
st.title("Simulador de Word2Vec")
st.caption("Skip-gram con muestreo negativo · Word2VecPropio · corpus normativo ESPOCH-CES")

with st.sidebar.form("hiperparametros"):
    st.header("Hiperparámetros")
    dim = st.slider("Dimensión de los vectores", 2, 50, 20)
    ventana = st.slider("Ventana de contexto", 1, 3, 2)
    negativas = st.slider("Muestras negativas", 1, 10, 5)
    tasa = st.select_slider("Tasa de aprendizaje",
                            options=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1],
                            value=0.025)
    epocas = st.slider("Épocas", 1, 10, 2)
    semilla = st.number_input("Semilla", min_value=0, max_value=9999, value=42, step=1)
    with st.expander("Opciones extra"):
        porcentaje = st.select_slider("Tamaño del corpus (%)",
                                      options=[5, 10, 25, 50, 100], value=100)
        submuestreo = st.checkbox("Submuestreo de palabras frecuentes", value=False)
        frec_min = st.slider("Frecuencia mínima", 1, 20, 5)
    st.form_submit_button("Entrenar")

estimado = estimar_segundos(fraccion_corpus(porcentaje), ventana, negativas, epocas, frec_min)
if estimado > LIMITE_SEG and not submuestreo:
    st.warning(f"Con estos valores el entrenamiento tardaría unos {estimado:.0f} s "
               f"(más de 2 minutos). Baja el tamaño del corpus, las épocas o la ventana.")
    st.stop()

try:
    with st.spinner(f"Entrenando... (unos {estimado:.0f} s como máximo)"):
        modelo, segundos = entrenar(porcentaje, dim, ventana, negativas, tasa,
                                    epocas, int(semilla), submuestreo, frec_min)
except ValueError as e:
    st.error(str(e))
    st.stop()

vocab = list(modelo.vocab_)
inst = [h["vectores"] for h in modelo.historial_]
perdidas = modelo.perdida_
st.caption(f"Entrenado en {segundos:.1f} s · vocabulario de {len(vocab):,} palabras · "
           f"{modelo.historial_[-1]['pares']:,} pares por época")

# ------------------------------------------------------- época a mostrar
inicial = int(st.query_params.get("epoca", epocas))
epoca = st.slider("Época a visualizar (0 = antes de entrenar)", 0, epocas,
                  min(max(inicial, 0), epocas))
W = inst[epoca]

col_pca, col_der = st.columns([3, 2])

with col_der:
    st.subheader("Palabras similares")
    por_defecto = next((p for p in ["rector", "estudiantes", "docente"] if p in modelo.vocab_),
                       vocab[0])
    palabra = st.selectbox("Palabra", vocab, index=vocab.index(por_defecto))
    k = st.slider("Cuántas mostrar", 1, 10, 5)
    tabla = similares(W, vocab, palabra, k)
    st.table({"palabra": [p for p, _ in tabla],
              "similitud coseno": [round(s, 3) for _, s in tabla]})

# Palabras a dibujar: las más frecuentes que no son vacías, más la buscada y sus similares
n_graf = st.sidebar.slider("Palabras en el gráfico", 20, 150, 60)
zoom = st.sidebar.checkbox("Zoom automático en cada época",
                           value=st.query_params.get("zoom") == "1",
                           help="Al inicio los vectores son muy pequeños y quedan amontonados; "
                                "con zoom se ven igual, pero los ejes cambian entre épocas.")
frecuencias = np.array([modelo.frecuencias_[p] for p in vocab])
orden = np.argsort(-frecuencias, kind="stable")
elegidas = [i for i in orden if vocab[i] not in VACIAS and len(vocab[i]) > 2][:n_graf]
resaltadas = [modelo.vocab_[palabra]] + [modelo.vocab_[p] for p, _ in tabla]
elegidas = list(dict.fromkeys(elegidas + resaltadas))

# La base PCA sale de la última época y se usa en todas: los ejes no saltan
_, base = pca_2d(inst[-1][elegidas])
puntos, _ = pca_2d(W[elegidas], base)
todos = puntos if zoom else np.vstack([pca_2d(m[elegidas], base)[0] for m in inst])
margen = 0.08 * (todos.max(axis=0) - todos.min(axis=0))
lim_min, lim_max = todos.min(axis=0) - margen, todos.max(axis=0) + margen

with col_pca:
    st.subheader(f"Proyección PCA — época {epoca}")
    fig, ax = plt.subplots(figsize=(8, 6))
    color = ["tab:red" if i in resaltadas else "tab:blue" for i in elegidas]
    ax.scatter(puntos[:, 0], puntos[:, 1], c=color, s=18, alpha=0.8)
    for (x, y), i in zip(puntos, elegidas):
        ax.annotate(vocab[i], (x, y), fontsize=7, xytext=(2, 2), textcoords="offset points",
                    color="tab:red" if i in resaltadas else "black",
                    weight="bold" if i in resaltadas else "normal")
    ax.set_xlim(lim_min[0], lim_max[0])
    ax.set_ylim(lim_min[1], lim_max[1])
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption(f"Se dibujan {len(elegidas)} de {len(vocab):,} palabras. "
               "En rojo: la palabra buscada y sus similares.")

with col_der:
    st.subheader("Curva de pérdida")
    fig2, ax2 = plt.subplots(figsize=(5, 3.2))
    ax2.plot(np.arange(1, epocas + 1), perdidas, marker="o", markersize=3)
    if epoca > 0:
        ax2.axvline(epoca, color="red", linestyle="--", linewidth=1)
    ax2.set_xticks(np.arange(1, epocas + 1))
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Pérdida promedio")
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    st.pyplot(fig2)
    if epoca > 0:
        st.metric("Pérdida en esta época", f"{perdidas[epoca - 1]:.4f}")
