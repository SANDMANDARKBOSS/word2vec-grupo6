"""Pruebas unitarias de verificación (C4) para Word2VecPropio.

Cubre los 5 requisitos obligatorios del reparto + conteo de parámetros:
1. Reproducción exacta del ejemplo resuelto a mano (Secciones 3.10 y 3.11 del informe):
   - Iteración 1: pérdida 1.3616 -> 1.2867
   - Iteración 2: pérdida 1.3602 -> 1.2973
2. Dimensiones de las matrices W_entrada_ y W_salida_ iguales a (V, d).
3. La distribución de ruido P_n(w) proporcional a f(w)^(3/4) suma 1.
4. La pérdida promedio disminuye entre épocas.
5. Reproducibilidad con la misma semilla (random_state).
6. Conteo de parámetros entrenables igual a 2 * V * d.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.modelo_propio import Word2VecPropio


CORPUS_PEQUENO = [
    ["el", "estudiante", "aprueba", "la", "asignatura", "en", "la", "facultad"],
    ["el", "docente", "evalúa", "al", "estudiante", "en", "la", "carrera"],
    ["el", "reglamento", "académico", "regula", "la", "matrícula", "y", "titulación"],
    ["la", "investigación", "científica", "fortalece", "el", "posgrado", "y", "doctorado"],
    ["el", "consejo", "politécnico", "aprueba", "el", "estatuto", "y", "reglamento"],
    ["el", "estudiante", "solicita", "una", "beca", "académica", "en", "la", "espoch"],
    ["el", "docente", "participa", "en", "proyectos", "de", "investigación", "y", "vinculación"],
    ["la", "facultad", "coordina", "la", "carrera", "y", "la", "titulación", "de", "grado"],
] * 15


def _sigmoide(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _perdida_par(vc: np.ndarray, uo: np.ndarray, uks: np.ndarray) -> float:
    """Calcula L = -[ln(sigma(uo^T vc)) + sum ln(sigma(-uk^T vc))]."""
    pos = _sigmoide(float(np.dot(uo, vc)))
    negs = [_sigmoide(float(-np.dot(uk, vc))) for uk in uks]
    return float(-(np.log(pos) + sum(np.log(p) for p in negs)))


def test_reproducir_ejemplo_a_mano_iteracion_1_y_2():
    """Reproduce exactamente las Tablas tab:ejemplo y tab:ejemplo2 del informe.

    Iteración 1: (gato, come), ruido=mesa, eta=0.5 -> pérdida 1.3616 -> 1.2867.
    Iteración 2: (gato, el), ruido=pescado, eta=0.5 -> pérdida 1.3602 -> 1.2973.
    """
    vocab = {"el": 0, "gato": 1, "come": 2, "pescado": 3, "mesa": 4}
    modelo = Word2VecPropio(
        dimension=2,
        ventana=1,
        negativas=1,
        tasa=0.5,
        epocas=1,
        frecuencia_minima=1,
        random_state=42,
    )
    modelo.vocab_ = vocab
    modelo.W_entrada_ = np.zeros((5, 2), dtype=np.float64)
    modelo.W_salida_ = np.zeros((5, 2), dtype=np.float64)

    # Vectores iniciales del ejemplo a mano (Sección 3.10 y 3.11)
    modelo.W_entrada_[vocab["gato"]] = np.array([0.2, 0.1])
    modelo.W_salida_[vocab["come"]] = np.array([0.3, -0.1])
    modelo.W_salida_[vocab["mesa"]] = np.array([-0.2, 0.4])
    modelo.W_salida_[vocab["el"]] = np.array([0.1, 0.2])
    modelo.W_salida_[vocab["pescado"]] = np.array([-0.1, -0.3])

    # --- Iteración 1: (gato, come), ruido = mesa ---
    c = vocab["gato"]
    o1 = vocab["come"]
    neg1 = np.array([vocab["mesa"]])

    perdida_antes_1 = _perdida_par(
        modelo.W_entrada_[c], modelo.W_salida_[o1], modelo.W_salida_[neg1]
    )
    assert np.isclose(perdida_antes_1, 1.3616, atol=1e-4)

    perdida_paso_1 = modelo._paso(c, o1, neg1)
    if perdida_paso_1 is not None:
        assert np.isclose(float(perdida_paso_1), 1.3616, atol=1e-4)

    assert np.allclose(modelo.W_entrada_[c], [0.3231, -0.0244], atol=1e-4)
    assert np.allclose(modelo.W_salida_[o1], [0.3488, -0.0756], atol=1e-4)
    assert np.allclose(modelo.W_salida_[neg1[0]], [-0.2500, 0.3750], atol=1e-4)

    perdida_despues_1 = _perdida_par(
        modelo.W_entrada_[c], modelo.W_salida_[o1], modelo.W_salida_[neg1]
    )
    assert np.isclose(perdida_despues_1, 1.2867, atol=1e-4)

    # --- Iteración 2: (gato, el), ruido = pescado ---
    o2 = vocab["el"]
    neg2 = np.array([vocab["pescado"]])

    perdida_antes_2 = _perdida_par(
        modelo.W_entrada_[c], modelo.W_salida_[o2], modelo.W_salida_[neg2]
    )
    assert np.isclose(perdida_antes_2, 1.3602, atol=1e-4)

    modelo._paso(c, o2, neg2)

    assert np.allclose(modelo.W_entrada_[c], [0.3725, 0.0990], atol=1e-4)
    assert np.allclose(modelo.W_salida_[o2], [0.1797, 0.1940], atol=1e-4)
    assert np.allclose(modelo.W_salida_[neg2[0]], [-0.1798, -0.2940], atol=1e-4)

    perdida_despues_2 = _perdida_par(
        modelo.W_entrada_[c], modelo.W_salida_[o2], modelo.W_salida_[neg2]
    )
    assert np.isclose(perdida_despues_2, 1.2973, atol=1e-4)


def test_dimensiones_matrices_y_conteo_parametros():
    """Las matrices W_entrada_ y W_salida_ deben medir (V, d) y sumar 2 * V * d parámetros."""
    d = 10
    modelo = Word2VecPropio(
        dimension=d,
        ventana=2,
        negativas=5,
        epocas=3,
        frecuencia_minima=1,
        random_state=42,
    )
    modelo.entrenar(CORPUS_PEQUENO)

    V = len(modelo.vocab_)
    assert V > 0
    assert modelo.W_entrada_.shape == (V, d)
    assert modelo.W_salida_.shape == (V, d)
    assert modelo.W_entrada_.size + modelo.W_salida_.size == 2 * V * d


def test_distribucion_ruido_suma_uno():
    """La distribución de ruido P_n(w) proporcional a f(w)^(3/4) debe sumar 1."""
    modelo = Word2VecPropio(
        dimension=10,
        ventana=2,
        negativas=5,
        epocas=2,
        frecuencia_minima=1,
        random_state=42,
    )
    modelo.entrenar(CORPUS_PEQUENO)

    # Busca el atributo estándar de la distribución de ruido si la clase lo expone
    dist = None
    for nombre_attr in ("distribucion_ruido_", "prob_ruido_", "dist_ruido_", "ruido_"):
        if hasattr(modelo, nombre_attr):
            dist = np.asarray(getattr(modelo, nombre_attr), dtype=np.float64)
            break

    assert dist is not None, (
        "Word2VecPropio debe exponer la distribución de ruido (ej. self.distribucion_ruido_)."
    )
    assert dist.shape == (len(modelo.vocab_),)
    assert np.all(dist >= 0.0)
    assert np.isclose(np.sum(dist), 1.0, atol=1e-6)


def test_perdida_disminuye_entre_epocas():
    """La pérdida promedio por época debe disminuir durante el entrenamiento."""
    modelo = Word2VecPropio(
        dimension=10,
        ventana=2,
        negativas=5,
        tasa=0.05,
        epocas=10,
        frecuencia_minima=1,
        random_state=42,
    )
    modelo.entrenar(CORPUS_PEQUENO)

    assert len(modelo.perdida_) == 10
    assert modelo.perdida_[-1] < modelo.perdida_[0]


def test_reproducibilidad_misma_semilla():
    """Dos entrenamientos con el mismo random_state deben producir los mismos vectores."""
    params = dict(
        dimension=10,
        ventana=2,
        negativas=5,
        tasa=0.05,
        epocas=5,
        frecuencia_minima=1,
        random_state=123,
    )
    m1 = Word2VecPropio(**params).entrenar(CORPUS_PEQUENO)
    m2 = Word2VecPropio(**params).entrenar(CORPUS_PEQUENO)

    assert np.allclose(m1.W_entrada_, m2.W_entrada_)
    assert np.allclose(m1.W_salida_, m2.W_salida_)
    assert np.allclose(m1.vector("estudiante"), m2.vector("estudiante"))
