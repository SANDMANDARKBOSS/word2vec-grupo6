"""Pruebas unitarias para el preprocesamiento y el corpus del Grupo 6."""

from __future__ import annotations

import re
from pathlib import Path

from datos.preprocesar import (
    RUTA_CORPUS_DEFECTO,
    construir_vocabulario,
    contar_parametros,
    limpiar_oracion,
    preprocesar_corpus,
    preprocesar_texto,
    resumen_corpus,
)


def test_corpus_existe_y_cumple_rango_palabras():
    """El archivo datos/corpus.txt debe existir y tener entre 100 000 y 500 000 palabras."""
    assert Path(RUTA_CORPUS_DEFECTO).is_file(), "No se encontró datos/corpus.txt"
    oraciones = preprocesar_corpus(RUTA_CORPUS_DEFECTO)
    stats = resumen_corpus(oraciones)
    assert 100_000 <= stats["palabras_totales"] <= 500_000


def test_limpiar_oracion_minusculas_sin_signos_ni_numeros():
    """Debe pasar a minúsculas, conservar tildes/ñ y quitar signos y números."""
    entrada = "¡Art. 25.- La ESPOCH promueve la investigación científica en 2026!"
    esperado = [
        "art",
        "la",
        "espoch",
        "promueve",
        "la",
        "investigación",
        "científica",
        "en",
    ]
    assert limpiar_oracion(entrada) == esperado


def test_preprocesar_texto_separa_oraciones_y_descarta_cortas():
    """Debe separar en oraciones por puntuación y descartar segmentos de <2 palabras."""
    texto = "Hola. El gato come pescado; el perro duerme tranquilo. Fin!"
    oraciones = preprocesar_texto(texto, min_palabras_oracion=2)
    assert oraciones == [
        ["el", "gato", "come", "pescado"],
        ["el", "perro", "duerme", "tranquilo"],
    ]


def test_tokens_corpus_solo_letras_minusculas():
    """Todos los tokens del corpus preprocesado deben ser letras minúsculas en español."""
    oraciones = preprocesar_corpus(RUTA_CORPUS_DEFECTO)
    patron_valido = re.compile(r"^[a-záéíóúüñ]+$")
    assert len(oraciones) > 0
    for oracion in oraciones:
        assert len(oracion) >= 2
        for token in oracion:
            assert patron_valido.match(token), f"Token inválido encontrado: {token!r}"


def test_construir_vocabulario_y_conteo_parametros():
    """El vocabulario debe respetar frecuencia_minima y el conteo ser 2 * V * d."""
    oraciones = [
        ["gato", "come", "pescado"],
        ["gato", "duerme", "mucho"],
        ["gato", "come", "carne"],
    ]
    vocab_min1 = construir_vocabulario(oraciones, frecuencia_minima=1)
    vocab_min2 = construir_vocabulario(oraciones, frecuencia_minima=2)
    assert set(vocab_min2.keys()) == {"gato", "come"}
    assert len(vocab_min1) == 6
    assert contar_parametros(len(vocab_min1), 50) == 2 * 6 * 50
