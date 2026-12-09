"""Preprocesamiento del corpus normativo en español (ESPOCH - CES) para Word2Vec.

Funciones principales:
- cargar_texto(ruta): lee el archivo de texto plano en UTF-8.
- limpiar_oracion(texto): pasa a minúsculas y elimina signos de puntuación y números.
- preprocesar_corpus(ruta, min_palabras_oracion=2): devuelve una lista de oraciones
  tokenizadas (list[list[str]]).
- resumen_corpus(oraciones): calcula métricas descriptivas (oraciones, tokens,
  vocabulario por frecuencia mínima y palabras más frecuentes).
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

RUTA_CORPUS_DEFECTO = Path(__file__).resolve().parent / "corpus.txt"

# Separación de oraciones por puntuación de cierre o saltos de párrafo
_PATRON_ORACIONES = re.compile(r"[.!?;:\n]+")
# Solo letras del alfabeto español (sin números ni signos de puntuación)
_PATRON_PALABRAS = re.compile(r"[a-záéíóúüñ]+")


def cargar_texto(ruta: Path | str = RUTA_CORPUS_DEFECTO) -> str:
    """Carga el corpus en texto plano UTF-8."""
    return Path(ruta).read_text(encoding="utf-8")


def limpiar_oracion(texto: str) -> List[str]:
    """Convierte a minúsculas, elimina signos y números, y tokeniza en palabras."""
    return _PATRON_PALABRAS.findall(texto.lower())


def preprocesar_texto(
    texto: str,
    min_palabras_oracion: int = 2,
) -> List[List[str]]:
    """Separa un texto en oraciones limpias y tokenizadas.

    Parameters
    ----------
    texto : str
        Texto crudo en español.
    min_palabras_oracion : int, default=2
        Mínimo de palabras por oración (en Skip-gram una oración de 1 palabra
        no produce pares palabra central - contexto).

    Returns
    -------
    list[list[str]]
        Lista de oraciones, donde cada oración es una lista de palabras en minúsculas.
    """
    oraciones: List[List[str]] = []
    for segmento in _PATRON_ORACIONES.split(texto):
        tokens = limpiar_oracion(segmento)
        if len(tokens) >= min_palabras_oracion:
            oraciones.append(tokens)
    return oraciones


def preprocesar_corpus(
    ruta: Path | str = RUTA_CORPUS_DEFECTO,
    min_palabras_oracion: int = 2,
) -> List[List[str]]:
    """Lee y preprocesa el archivo del corpus devolviendo oraciones tokenizadas."""
    texto = cargar_texto(ruta)
    return preprocesar_texto(texto, min_palabras_oracion=min_palabras_oracion)


def construir_vocabulario(
    oraciones: List[List[str]],
    frecuencia_minima: int = 1,
) -> Dict[str, int]:
    """Construye el diccionario palabra -> índice ordenado por frecuencia descendente."""
    conteo = Counter(palabra for oracion in oraciones for palabra in oracion)
    palabras_filtradas = [
        palabra
        for palabra, freq in sorted(conteo.items(), key=lambda x: (-x[1], x[0]))
        if freq >= frecuencia_minima
    ]
    return {palabra: idx for idx, palabra in enumerate(palabras_filtradas)}


def resumen_corpus(oraciones: List[List[str]]) -> Dict[str, object]:
    """Calcula estadísticas generales del corpus preprocesado."""
    conteo = Counter(palabra for oracion in oraciones for palabra in oracion)
    total_palabras = sum(conteo.values())
    total_oraciones = len(oraciones)
    longitud_media = total_palabras / total_oraciones if total_oraciones else 0.0

    top_palabras: List[Tuple[str, int]] = conteo.most_common(15)
    return {
        "oraciones": total_oraciones,
        "palabras_totales": total_palabras,
        "longitud_media_oracion": round(longitud_media, 2),
        "vocabulario_min1": len(conteo),
        "vocabulario_min3": sum(1 for c in conteo.values() if c >= 3),
        "vocabulario_min5": sum(1 for c in conteo.values() if c >= 5),
        "top_15": top_palabras,
    }


def contar_parametros(tamano_vocabulario: int, dimension: int) -> int:
    """Devuelve el número total de parámetros entrenables en Word2Vec: 2 * V * d."""
    return 2 * tamano_vocabulario * dimension


if __name__ == "__main__":
    oraciones_proc = preprocesar_corpus()
    stats = resumen_corpus(oraciones_proc)
    print("=== Resumen del corpus preprocesado ===")
    print(f"Archivo:                 {RUTA_CORPUS_DEFECTO.name}")
    print(f"Oraciones (>=2 pal.):    {stats['oraciones']:,}")
    print(f"Palabras totales:        {stats['palabras_totales']:,}")
    print(f"Longitud media oración:  {stats['longitud_media_oracion']} palabras")
    print(f"Vocabulario (min=1):     {stats['vocabulario_min1']:,}")
    print(f"Vocabulario (min=3):     {stats['vocabulario_min3']:,}")
    print(f"Vocabulario (min=5):     {stats['vocabulario_min5']:,}")
    print("\nConteo de parámetros (2 * V * d) con min_count=3:")
    v3 = stats["vocabulario_min3"]
    for d in (10, 50, 100):
        print(f"  d={d:3d} -> 2 * {v3:,} * {d} = {contar_parametros(v3, d):,}")
    print("\nTop 15 palabras más frecuentes:")
    for pal, freq in stats["top_15"]:
        print(f"  {pal:20s}: {freq:,}")
