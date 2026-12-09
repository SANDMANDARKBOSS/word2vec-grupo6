"""Ejecución reproducible de C5 con el corpus y Word2VecPropio del repositorio.

Ejecutar desde la raíz del repositorio o desde experimentos.ipynb. Este script
no crea datos de ejemplo: solo carga datos/corpus.txt y la clase del grupo.
"""
from __future__ import annotations

import json
import html
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datos.preprocesar import preprocesar_corpus, resumen_corpus
from src.modelo_propio import Word2VecPropio

OUT = ROOT / "resultados" / "c5"
FIG = ROOT / "figuras"
ANALOGIES_PATH = ROOT / "datos" / "analogias.csv"

# Propuesta explícita para C5; confirmar con el equipo antes de presentar.
BASELINE = {
    "ventana": 2,
    "dimension": 50,
    "negativas": 5,
    "submuestreo": True,
    "frecuencia_minima": 3,
    "tasa": 0.025,
    "epocas": 5,
}
BASELINE_FRACTION = 0.25
SEEDS = [11, 23, 37, 51, 69]
CORPUS_SEED = 2026  # Selección anidada y reproducible de segmentos.
NIVELES = {
    "ventana": [1, 2, 5],
    "dimension": [10, 50, 100],
    "negativas": [1, 5, 15],
    "submuestreo": [False, True],
    "frecuencia_minima": [1, 3, 5],
    "tamano_corpus": [0.25, 0.50, 1.00],
}
ANCLAS = ["estudiante", "docente", "universidad", "investigación", "aprendizaje"]


def crear_subconjuntos_anidados(oraciones: list[list[str]]) -> dict[float, list[list[str]]]:
    """Permuta segmentos una vez y toma prefijos anidados por presupuesto de tokens."""
    if not oraciones:
        raise ValueError("El preprocesador no devolvió oraciones.")
    orden = np.random.default_rng(CORPUS_SEED).permutation(len(oraciones))
    permutadas = [oraciones[int(i)] for i in orden]
    longitudes = np.asarray([len(oracion) for oracion in permutadas], dtype=int)
    total = int(longitudes.sum())
    subconjuntos: dict[float, list[list[str]]] = {}
    acumulado = np.cumsum(longitudes)
    for fraccion in NIVELES["tamano_corpus"]:
        objetivo = int(np.ceil(fraccion * total))
        n_segmentos = int(np.searchsorted(acumulado, objetivo, side="left") + 1)
        subconjuntos[fraccion] = permutadas[:n_segmentos]
    return subconjuntos


def evaluar_analogias(modelo: Word2VecPropio, analogias: pd.DataFrame) -> dict[str, object]:
    """Puntuación 3CosAdd top-1 y cobertura sobre las candidatas del CSV."""
    palabras = list(modelo.vocab_)
    indices = modelo.vocab_
    matriz = np.asarray(modelo.W_entrada_, dtype=float)
    normas = np.linalg.norm(matriz, axis=1, keepdims=True)
    normalizada = np.divide(matriz, normas, out=np.zeros_like(matriz), where=normas > 0)
    correctas = 0
    evaluables = 0
    fuera_vocabulario: list[str] = []
    for numero, fila in enumerate(analogias.itertuples(index=False), start=1):
        a, b, c, respuesta = (
            str(fila.a).strip().lower(),
            str(fila.b).strip().lower(),
            str(fila.c).strip().lower(),
            str(fila.respuesta_esperada).strip().lower(),
        )
        if any(palabra not in indices for palabra in (a, b, c, respuesta)):
            fuera_vocabulario.append(f"{numero}:{a}:{b}:{c}:{respuesta}")
            continue
        consulta = matriz[indices[b]] - matriz[indices[a]] + matriz[indices[c]]
        norma_consulta = np.linalg.norm(consulta)
        if norma_consulta == 0:
            continue
        puntuaciones = normalizada @ (consulta / norma_consulta)
        for palabra in (a, b, c):
            puntuaciones[indices[palabra]] = -np.inf
        predicha = palabras[int(np.argmax(puntuaciones))]
        evaluables += 1
        correctas += int(predicha == respuesta)
    total = len(analogias)
    return {
        "analogias_total": total,
        "analogias_evaluable": evaluables,
        "analogias_acierto": correctas,
        "analogias_accuracy": correctas / evaluables if evaluables else float("nan"),
        "analogias_cobertura": evaluables / total if total else float("nan"),
        "analogias_fuera_vocabulario": json.dumps(fuera_vocabulario, ensure_ascii=False),
    }


def evaluar_vecinos(modelo: Word2VecPropio) -> list[dict[str, str]]:
    """Guarda ejemplos cualitativos de vecinos; no son una métrica de calidad."""
    filas: list[dict[str, str]] = []
    for ancla in ANCLAS:
        if ancla not in modelo.vocab_:
            filas.append({"ancla": ancla, "vecinos": "fuera_de_vocabulario"})
            continue
        vecinos = modelo.mas_similares(ancla, n=5)
        filas.append({"ancla": ancla, "vecinos": json.dumps(vecinos, ensure_ascii=False)})
    return filas


def configuraciones() -> list[tuple[str, str, dict[str, object], float]]:
    """Expande los seis ejes con una sola variable respecto al baseline."""
    filas = []
    for experimento, niveles in NIVELES.items():
        for nivel in niveles:
            parametros = BASELINE.copy()
            fraccion = BASELINE_FRACTION
            if experimento == "tamano_corpus":
                fraccion = float(nivel)
            else:
                parametros[experimento] = nivel
            filas.append((experimento, str(nivel), parametros, fraccion))
    return filas


def guardar_checkpoint(registros: list[dict[str, object]]) -> None:
    """Escribe el checkpoint completo de forma atómica."""
    temporal = OUT / "resultados_por_semilla.csv.tmp"
    pd.DataFrame(registros).to_csv(temporal, index=False)
    temporal.replace(OUT / "resultados_por_semilla.csv")


def cargar_checkpoint() -> tuple[list[dict[str, object]], dict[tuple[object, ...], dict[str, object]], set[tuple[str, str, int]], list[dict[str, object]]]:
    """Restaura únicamente niveles con sus cinco semillas ya guardadas."""
    ruta = OUT / "resultados_por_semilla.csv"
    if not ruta.exists():
        return [], {}, set(), []
    tabla = pd.read_csv(ruta, keep_default_na=False)
    if tabla.empty:
        return [], {}, set(), []
    tabla["nivel_clave"] = tabla["nivel"].map(str)
    tabla["semilla_clave"] = tabla["semilla"].astype(int)
    completas = tabla.groupby(["experimento", "nivel_clave"])["semilla_clave"].nunique()
    grupos_completos = {clave for clave, cantidad in completas.items() if cantidad == len(SEEDS)}
    tabla = tabla[
        tabla.apply(lambda fila: (fila["experimento"], fila["nivel_clave"]) in grupos_completos, axis=1)
    ].copy()

    registros = tabla.drop(columns=["nivel_clave", "semilla_clave"]).to_dict("records")
    claves_hechas: set[tuple[str, str, int]] = set()
    cache: dict[tuple[object, ...], dict[str, object]] = {}
    vecinos_registros: list[dict[str, object]] = []
    for fila in registros:
        fila["nivel"] = str(fila["nivel"])
        fila["semilla"] = int(fila["semilla"])
        for nombre in ("ventana", "dimension", "negativas", "frecuencia_minima", "epocas"):
            fila[nombre] = int(fila[nombre])
        fila["tasa"] = float(fila["tasa"])
        fila["tamano_corpus"] = float(fila["tamano_corpus"])
        sub = fila["submuestreo"]
        fila["submuestreo"] = sub if isinstance(sub, bool) else str(sub).strip().lower() in {"true", "1", "yes"}
        experimento, nivel, semilla = fila["experimento"], fila["nivel"], fila["semilla"]
        claves_hechas.add((experimento, nivel, semilla))
        llave = (tuple(sorted((nombre, fila[nombre]) for nombre in BASELINE)), fila["tamano_corpus"], semilla)
        cache[llave] = {k: v for k, v in fila.items() if k not in {"experimento", "nivel"}}
        try:
            vecinos = json.loads(fila.get("vecinos", "[]"))
        except (TypeError, json.JSONDecodeError):
            vecinos = []
        for vecino in vecinos:
            vecinos_registros.append({"experimento": experimento, "nivel": nivel, "semilla": semilla, **vecino})
    return registros, cache, claves_hechas, vecinos_registros


def ejecutar() -> tuple[pd.DataFrame, pd.DataFrame]:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    oraciones = preprocesar_corpus(ROOT / "datos" / "corpus.txt")
    stats = resumen_corpus(oraciones)
    print("Estadísticas del corpus procesado:", stats)
    analogias = pd.read_csv(ANALOGIES_PATH, keep_default_na=False)
    subconjuntos = crear_subconjuntos_anidados(oraciones)

    registros, cache, claves_hechas, vecinos_registros = cargar_checkpoint()
    if registros:
        print(f"Reanudando desde {len(registros)} filas de niveles completos.")
    vecinos_baseline: list[dict[str, str]] | None = None
    modelo_pca: Word2VecPropio | None = None
    llave_baseline = (tuple(sorted(BASELINE.items())), BASELINE_FRACTION, SEEDS[0])
    if llave_baseline in cache:
        vecinos_baseline = json.loads(cache[llave_baseline].get("vecinos", "[]"))

    for experimento, nivel, parametros, fraccion in configuraciones():
        dataset = subconjuntos[fraccion]
        tokens_usados = sum(len(oracion) for oracion in dataset)
        for semilla in SEEDS:
            clave_corrida = (experimento, nivel, semilla)
            if clave_corrida in claves_hechas:
                continue
            # Reusa la corrida de referencia compartida entre los ejes.
            cache_key = (tuple(sorted(parametros.items())), fraccion, semilla)
            if cache_key not in cache:
                inicio = time.perf_counter()
                modelo = Word2VecPropio(**parametros, random_state=semilla)
                modelo.entrenar(dataset)
                duracion = time.perf_counter() - inicio
                medida = evaluar_analogias(modelo, analogias)
                vecinos = evaluar_vecinos(modelo)
                dato = {
                    **parametros,
                    "tamano_corpus": fraccion,
                    "semilla": semilla,
                    "segmentos": len(dataset),
                    "tokens": tokens_usados,
                    "vocabulario": len(modelo.vocab_),
                    "segundos": duracion,
                    "vecinos": json.dumps(vecinos, ensure_ascii=False),
                    **medida,
                }
                cache[cache_key] = dato
                if (
                    parametros == BASELINE
                    and fraccion == BASELINE_FRACTION
                    and semilla == SEEDS[0]
                ):
                    modelo_pca = modelo
                    vecinos_baseline = vecinos
            registros.append({
                "experimento": experimento,
                "nivel": nivel,
                **cache[cache_key],
            })
            claves_hechas.add(clave_corrida)
            for fila_vecinos in json.loads(cache[cache_key]["vecinos"]):
                vecinos_registros.append({
                    "experimento": experimento,
                    "nivel": nivel,
                    "semilla": semilla,
                    **fila_vecinos,
                })
            print(f"Listo: {experimento}={nivel}, semilla={semilla}")
        # Conserva el progreso al terminar cada nivel. Un nivel incompleto se
        # vuelve a ejecutar cuando se reanude el cuaderno.
        guardar_checkpoint(registros)

    datos = pd.DataFrame(registros)
    guardar_checkpoint(registros)
    resumen = (
        datos.groupby(["experimento", "nivel"], sort=False)
        .agg(
            n_semillas=("semilla", "nunique"),
            accuracy_media=("analogias_accuracy", "mean"),
            accuracy_sd=("analogias_accuracy", "std"),
            cobertura_media=("analogias_cobertura", "mean"),
            cobertura_sd=("analogias_cobertura", "std"),
            tokens_media=("tokens", "mean"),
            vocabulario_media=("vocabulario", "mean"),
            segundos_media=("segundos", "mean"),
        )
        .reset_index()
    )
    resumen.to_csv(OUT / "resumen_media_desviacion.csv", index=False)
    if vecinos_baseline is not None:
        pd.DataFrame(vecinos_baseline).to_csv(OUT / "vecinos_cualitativos_baseline.csv", index=False)
    pd.DataFrame(vecinos_registros).to_csv(OUT / "vecinos_por_semilla.csv", index=False)
    crear_graficas(resumen)
    if modelo_pca is None:
        modelo_pca = Word2VecPropio(**BASELINE, random_state=SEEDS[0]).entrenar(
            subconjuntos[BASELINE_FRACTION]
        )
    crear_pca(modelo_pca)
    return datos, resumen


def crear_graficas(resumen: pd.DataFrame) -> None:
    etiquetas = {
        "ventana": "Ventana",
        "dimension": "Dimensión",
        "negativas": "Muestras negativas K",
        "submuestreo": "Submuestreo",
        "frecuencia_minima": "Frecuencia mínima",
        "tamano_corpus": "Fracción del corpus",
    }
    for experimento, grupo in resumen.groupby("experimento", sort=False):
        grupo = grupo.copy()
        width, height = 960, 540
        x0, x1, y0, y1 = 105, 930, 92, 405
        esc = html.escape
        partes = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<text x="{width/2}" y="42" text-anchor="middle" font-family="Arial" font-size="22">C5: efecto de {esc(etiquetas[experimento].lower())}</text>',
        ]
        for tick in range(6):
            valor = tick / 5
            y = y1 - valor * (y1 - y0)
            partes.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#d9dee7"/>')
            partes.append(f'<text x="{x0-14}" y="{y+5:.1f}" text-anchor="end" font-family="Arial" font-size="14">{valor:.1f}</text>')
        partes.extend([
            f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#303846"/>',
            f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#303846"/>',
            f'<text transform="translate(28 {(y0+y1)/2}) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="15">Exactitud top-1 de analogías (media ± DE)</text>',
            f'<text x="{(x0+x1)/2}" y="{height-22}" text-anchor="middle" font-family="Arial" font-size="15">{esc(etiquetas[experimento])}</text>',
        ])
        niveles = grupo["nivel"].astype(str).tolist()
        medias = grupo["accuracy_media"].to_numpy(dtype=float)
        desv = grupo["accuracy_sd"].to_numpy(dtype=float)
        xs = np.linspace(x0 + 35, x1 - 35, max(len(niveles), 1))
        puntos = []
        for i, (x, media, sd) in enumerate(zip(xs, medias, desv)):
            partes.append(f'<text x="{x:.1f}" y="{y1+28}" text-anchor="middle" font-family="Arial" font-size="14">{esc(niveles[i])}</text>')
            if not np.isfinite(media):
                continue
            y = y1 - np.clip(media, 0, 1) * (y1 - y0)
            error = sd if np.isfinite(sd) else 0.0
            ya = y1 - np.clip(media + error, 0, 1) * (y1 - y0)
            yb = y1 - np.clip(media - error, 0, 1) * (y1 - y0)
            partes.append(f'<line x1="{x:.1f}" y1="{ya:.1f}" x2="{x:.1f}" y2="{yb:.1f}" stroke="#1769aa" stroke-width="2"/>')
            partes.append(f'<line x1="{x-7:.1f}" y1="{ya:.1f}" x2="{x+7:.1f}" y2="{ya:.1f}" stroke="#1769aa" stroke-width="2"/>')
            partes.append(f'<line x1="{x-7:.1f}" y1="{yb:.1f}" x2="{x+7:.1f}" y2="{yb:.1f}" stroke="#1769aa" stroke-width="2"/>')
            puntos.append((x, y))
        if len(puntos) > 1:
            coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in puntos)
            partes.append(f'<polyline points="{coords}" fill="none" stroke="#1769aa" stroke-width="3"/>')
        for x, y in puntos:
            partes.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#1769aa"/>')
        if not puntos:
            partes.append(f'<text x="{(x0+x1)/2}" y="{(y0+y1)/2}" text-anchor="middle" font-family="Arial" font-size="16">Sin analogías evaluables en este bloque</text>')
        partes.append('</svg>')
        (FIG / f"c5_{experimento}.svg").write_text("\n".join(partes), encoding="utf-8")


def crear_pca(modelo: Word2VecPropio) -> None:
    palabras = [palabra for palabra in ANCLAS if palabra in modelo.vocab_]
    if len(palabras) < 3:
        print("PCA omitida: menos de tres anclas están en el vocabulario.")
        return
    vectores = np.vstack([modelo.vector(palabra) for palabra in palabras])
    centrados = vectores - vectores.mean(axis=0, keepdims=True)
    covarianza = centrados.T @ centrados
    valores, componentes = np.linalg.eigh(covarianza)
    componentes = componentes[:, np.argsort(valores)[-2:][::-1]]
    puntos = centrados @ componentes
    xmin, xmax = float(puntos[:, 0].min()), float(puntos[:, 0].max())
    ymin, ymax = float(puntos[:, 1].min()), float(puntos[:, 1].max())
    ancho, alto = 760, 560
    margen = 90
    rango_x = max(xmax - xmin, 1e-12)
    rango_y = max(ymax - ymin, 1e-12)
    posiciones = [
        (margen + (x - xmin) / rango_x * (ancho - 2*margen),
         alto - margen - (y - ymin) / rango_y * (alto - 2*margen))
        for x, y in puntos
    ]
    partes = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{ancho}" height="{alto}" viewBox="0 0 {ancho} {alto}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{ancho/2}" y="36" text-anchor="middle" font-family="Arial" font-size="20">PCA 2D de palabras ancla (baseline 25 %, semilla 11)</text>',
        f'<line x1="{margen}" y1="{alto-margen}" x2="{ancho-margen}" y2="{alto-margen}" stroke="#303846"/>',
        f'<line x1="{margen}" y1="{margen}" x2="{margen}" y2="{alto-margen}" stroke="#303846"/>',
        f'<text x="{ancho/2}" y="{alto-24}" text-anchor="middle" font-family="Arial" font-size="14">Componente principal 1</text>',
        f'<text transform="translate(26 {alto/2}) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="14">Componente principal 2</text>',
    ]
    for palabra, (x, y) in zip(palabras, posiciones):
        partes.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="#1769aa"/>')
        partes.append(f'<text x="{x+9:.1f}" y="{y-8:.1f}" font-family="Arial" font-size="14">{html.escape(palabra)}</text>')
    partes.append('</svg>')
    (FIG / "c5_pca_baseline.svg").write_text("\n".join(partes), encoding="utf-8")


if __name__ == "__main__":
    ejecutar()
