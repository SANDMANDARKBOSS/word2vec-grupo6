"""Validación reproducible de las cifras que cita el informe.

Recalcula, a partir del corpus y del código del repositorio, los números que
aparecen en el informe (cifras del corpus, conteo de parámetros y efecto del
submuestreo) y los compara con los valores escritos en el documento. Si alguna
cifra no coincide, el script lo indica y termina con código de salida 1.

Uso, desde la raíz del repositorio:

    python scripts/validar_resultados.py

Autor: Neyser Alejandro Villena Ponce (rama alejandro-informe-final).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datos.preprocesar import contar_parametros, preprocesar_corpus, resumen_corpus
from notebooks.ejecutar_experimentos import (
    BASELINE,
    BASELINE_FRACTION,
    SEEDS,
    crear_subconjuntos_anidados,
)
from src.modelo_propio import Word2VecPropio

UMBRAL_SUBMUESTREO = 1e-5  # Mismo valor que Word2VecPropio._submuestrear

# Cifras tal como aparecen en el informe (Tabla tab:corpus_stats,
# Tabla tab:parametros_reales, Sección de experimentos y Discusión).
INFORME = {
    "oraciones": 10_782,
    "palabras_totales": 197_108,
    "longitud_media_oracion": 18.28,
    "vocabulario_min1": 8_258,
    "vocabulario_min3": 4_267,
    "vocabulario_min5": 3_117,
}
PARAMETROS_INFORME = {  # (min_count, d) -> 2 * V * d
    (1, 10): 165_160, (1, 50): 825_800, (1, 100): 1_651_600,
    (3, 10): 85_340, (3, 50): 426_700, (3, 100): 853_400,
    (5, 10): 62_340, (5, 50): 311_700, (5, 100): 623_400,
}
CORTE_25 = {
    "vocabulario_base": 1_941,         # V con min_count = 3 en el 25 %
    "parametros_base": 194_100,        # 2 * 1 941 * 50
    "parametros_d10": 38_820,          # 2 * 1 941 * 10
    "parametros_d100": 388_200,        # 2 * 1 941 * 100
    "tokens_aprox": 49_000,            # "un corte de unas 49 000 palabras"
    "apariciones_de_aprox": 4_800,     # "de aparece alrededor de 4 800 veces"
    "conservacion_de_aprox": 0.01,     # "solo se conserva el 1 % de sus apariciones"
}
# Rango de tokens que sobreviven al submuestreo en la configuración base,
# según la Discusión del informe.
RETENCION_INFORME = (0.09, 0.11)


class Validador:
    """Acumula las comprobaciones y muestra un resumen al final."""

    def __init__(self) -> None:
        self.filas: list[tuple[bool, str, str, str]] = []

    def igual(self, nombre: str, calculado, esperado) -> None:
        self.filas.append((calculado == esperado, nombre, str(calculado), str(esperado)))

    def cerca(self, nombre: str, calculado: float, esperado: float, tolerancia: float) -> None:
        ok = abs(calculado - esperado) <= tolerancia
        texto = f"{calculado:,}" if isinstance(calculado, (int, np.integer)) else f"{calculado:.4f}"
        self.filas.append((ok, nombre, texto, f"{esperado:,} ± {tolerancia:,}"))

    def en_rango(self, nombre: str, calculado: float, rango: tuple[float, float]) -> None:
        ok = rango[0] <= calculado <= rango[1]
        self.filas.append((ok, nombre, f"{calculado:.2%}", f"{rango[0]:.0%} a {rango[1]:.0%}"))

    def reportar(self) -> int:
        ancho = max(len(nombre) for _, nombre, _, _ in self.filas)
        print(f"{'':4} {'Comprobación':<{ancho}}  {'Calculado':>16}  Informe")
        for ok, nombre, calculado, esperado in self.filas:
            print(f"{'OK' if ok else 'FALLA':<5}{nombre:<{ancho}}  {calculado:>16}  {esperado}")
        fallas = sum(not ok for ok, *_ in self.filas)
        print(f"\n{len(self.filas) - fallas} de {len(self.filas)} cifras coinciden con el informe.")
        return 1 if fallas else 0


def retencion_esperada(modelo: Word2VecPropio) -> float:
    """Fracción esperada de tokens que conserva el submuestreo de la clase.

    Usa la misma fórmula que Word2VecPropio._submuestrear:
    P(conservar w) = min(1, sqrt(t / f(w))), con f(w) relativa al total de palabras.
    """
    frecuencias = np.array(list(modelo.frecuencias_.values()), dtype=float)
    relativas = frecuencias / modelo.total_palabras_
    conservar = np.minimum(1.0, np.sqrt(UMBRAL_SUBMUESTREO / relativas))
    return float((conservar * frecuencias).sum() / frecuencias.sum())


def retencion_observada(corpus: list[list[str]], semilla: int) -> float:
    """Fracción de tokens que conserva _submuestrear en una pasada real."""
    modelo = Word2VecPropio(
        frecuencia_minima=BASELINE["frecuencia_minima"],
        submuestreo=True,
        random_state=semilla,
    )
    modelo._construir_vocabulario(corpus)
    filtrado = [[p for p in oracion if p in modelo.vocab_] for oracion in corpus]
    antes = sum(len(oracion) for oracion in filtrado)
    despues = sum(len(modelo._submuestrear(oracion)) for oracion in filtrado)
    return despues / antes


def main() -> int:
    validador = Validador()
    oraciones = preprocesar_corpus()

    # 1. Cifras del corpus completo
    resumen = resumen_corpus(oraciones)
    for clave, esperado in INFORME.items():
        validador.igual(f"Corpus: {clave}", resumen[clave], esperado)

    # 2. Tabla de parámetros reales (2 * V * d) con el vocabulario de la clase
    for (min_count, d), esperado in PARAMETROS_INFORME.items():
        modelo = Word2VecPropio(dimension=d, frecuencia_minima=min_count)
        modelo._construir_vocabulario(oraciones)
        modelo._inicializar_matrices()
        calculado = modelo.W_entrada_.size + modelo.W_salida_.size
        validador.igual(f"Parámetros: min_count={min_count}, d={d}", calculado, esperado)

    # 3. Corte del 25 % usado como configuración base en los experimentos
    corte = crear_subconjuntos_anidados(oraciones)[BASELINE_FRACTION]
    base = Word2VecPropio(frecuencia_minima=BASELINE["frecuencia_minima"])
    base._construir_vocabulario(corte)
    v_base = len(base.vocab_)
    validador.igual("Corte 25 %: vocabulario base (min_count=3)", v_base, CORTE_25["vocabulario_base"])
    validador.igual("Corte 25 %: parámetros base (d=50)",
                    contar_parametros(v_base, BASELINE["dimension"]), CORTE_25["parametros_base"])
    validador.igual("Corte 25 %: parámetros con d=10", contar_parametros(v_base, 10), CORTE_25["parametros_d10"])
    validador.igual("Corte 25 %: parámetros con d=100", contar_parametros(v_base, 100), CORTE_25["parametros_d100"])
    validador.cerca("Corte 25 %: tokens", base.total_palabras_, CORTE_25["tokens_aprox"], 500)
    apariciones_de = base.frecuencias_["de"]
    validador.cerca("Corte 25 %: apariciones de 'de'", apariciones_de, CORTE_25["apariciones_de_aprox"], 100)
    conservacion_de = min(1.0, np.sqrt(UMBRAL_SUBMUESTREO / (apariciones_de / base.total_palabras_)))
    validador.cerca("Corte 25 %: fracción conservada de 'de'", conservacion_de,
                    CORTE_25["conservacion_de_aprox"], 0.005)

    # 4. Tokens que sobreviven al submuestreo en la configuración base
    validador.en_rango("Submuestreo: retención esperada (fórmula)", retencion_esperada(base), RETENCION_INFORME)
    observadas = [retencion_observada(corte, semilla) for semilla in SEEDS]
    validador.en_rango(f"Submuestreo: retención media en semillas {SEEDS}",
                       float(np.mean(observadas)), RETENCION_INFORME)

    return validador.reportar()


if __name__ == "__main__":
    raise SystemExit(main())
