
import numpy as np


class Word2VecPropio:

    def __init__(
        self,
        dimension=50,
        ventana=2,
        negativas=5,
        tasa=0.025,
        epocas=5,
        frecuencia_minima=1,
        submuestreo=False,
        random_state=42
    ):
        # Hiperparametros del modelo
        self.dimension = dimension
        self.ventana = ventana
        self.negativas = negativas
        self.tasa = tasa
        self.epocas = epocas
        self.frecuencia_minima = frecuencia_minima
        self.submuestreo = submuestreo
        self.random_state = random_state

        # Generador de numeros aleatorios
        self.rng = np.random.default_rng(random_state)

        # Atributos aprendidos durante el entrenamiento
        self.vocab_ = {}
        self.W_entrada_ = None
        self.W_salida_ = None
        self.perdida_ = []
        self.historial_ = []
        self.frecuencias_ = {}
        self.total_palabras_ = 0
        self.distribucion_ruido_ = None
        self.acumulada_ruido_ = None

    def _construir_vocabulario(self, corpus):

        # Contar las apariciones de cada palabra
        conteo = {}

        for oracion in corpus:
            for palabra in oracion:
                conteo[palabra] = conteo.get(palabra, 0) + 1

        # Guardar el total de palabras del corpus
        self.total_palabras_ = sum(conteo.values())

        # Filtrar las palabras por frecuencia minima
        self.frecuencias_ = {
            palabra: frecuencia
            for palabra, frecuencia in conteo.items()
            if frecuencia >= self.frecuencia_minima
        }

        # Asignar un indice a cada palabra
        self.vocab_ = {
            palabra: indice
            for indice, palabra in enumerate(self.frecuencias_)
        }

        if not self.vocab_:
            raise ValueError("El vocabulario esta vacio")

        return self.vocab_


    def _inicializar_matrices(self):

        V = len(self.vocab_)
        d = self.dimension

        if V == 0 or d <= 0:
            raise ValueError("Dimensiones no validas")

        limite = 0.5 / d

        # Matriz de entrada con valores aleatorios
        self.W_entrada_ = self.rng.uniform(
            -limite,
            limite,
            size=(V, d)
        )

        # Matriz de salida inicializada en cero
        self.W_salida_ = np.zeros((V, d))

        return self


    def _construir_distribucion_ruido(self):

        frecuencias = np.array(
            [
                self.frecuencias_[palabra]
                for palabra in self.vocab_
            ],
            dtype=float
        )

        # Elevar las frecuencias a 3/4
        pesos = frecuencias ** 0.75

        # Normalizar las probabilidades
        self.distribucion_ruido_ = pesos / pesos.sum()

        # Distribucion acumulada para el muestreo
        self.acumulada_ruido_ = np.cumsum(
            self.distribucion_ruido_
        )

        self.acumulada_ruido_[-1] = 1.0

        return self.distribucion_ruido_

    def _muestreo_negativo(self, indice_positivo):

        if len(self.vocab_) < 2:
            raise ValueError(
                "Se necesitan al menos dos palabras"
            )

        muestras = []

        while len(muestras) < self.negativas:

            numero = self.rng.random()

            indice = np.searchsorted(
                self.acumulada_ruido_,
                numero,
                side="right"
            )

            # Excluir la palabra del contexto positivo
            if indice != indice_positivo:
                muestras.append(indice)

        return np.array(muestras, dtype=int)


    def _sigmoide(self, x):

        # Calculo numericamente estable
        return np.exp(
            -np.logaddexp(0, -np.asarray(x))
        )

    def _calcular_perdida(
        self,
        central,
        positivo,
        negativos
    ):

        # Vector de la palabra central
        v_c = self.W_entrada_[central]

        # Vector del contexto positivo
        u_o = self.W_salida_[positivo]

        # Vectores de las muestras negativas
        u_k = self.W_salida_[negativos]

        # Productos punto
        z_positivo = np.dot(u_o, v_c)
        z_negativos = u_k @ v_c

        # Perdida del ejemplo positivo
        perdida_positiva = np.logaddexp(
            0, -z_positivo
        )

        # Perdida de los ejemplos negativos
        perdida_negativa = np.sum(
            np.logaddexp(0, z_negativos)
        )

        perdida = (
            perdida_positiva
            + perdida_negativa
        )

        return float(perdida)


    def _paso(self, central, positivo, negativos):

        negativos = np.asarray(
            negativos, dtype=int
        )

        # Unir el contexto positivo y los negativos
        indices = np.concatenate(
            ([positivo], negativos)
        )

        # Etiquetas: 1 para positivo y 0 para negativos
        etiquetas = np.zeros(len(indices))
        etiquetas[0] = 1.0

        # Copiar los vectores antes de actualizarlos
        v_c = self.W_entrada_[central].copy()
        U = self.W_salida_[indices].copy()

        # Calcular productos punto
        z = U @ v_c

        # Aplicar la funcion sigmoide
        predicciones = self._sigmoide(z)

        # Calcular la perdida antes de actualizar
        perdida = float(
            np.logaddexp(0, -z[0])
            + np.sum(np.logaddexp(0, z[1:]))
        )

        # Calcular errores
        errores = predicciones - etiquetas

        # Gradiente de la matriz de entrada
        gradiente_entrada = errores @ U

        # Gradientes de la matriz de salida
        gradiente_salida = np.outer(
            errores, v_c
        )

        # Actualizar el vector central
        self.W_entrada_[central] -= (
            self.tasa * gradiente_entrada
        )

        # Actualizar los vectores de salida
        np.add.at(
            self.W_salida_,
            indices,
            -self.tasa * gradiente_salida
        )

        return perdida


    def _submuestrear(self, oracion):

        if not self.submuestreo:
            return oracion

        umbral = 1e-5
        resultado = []

        for palabra in oracion:

            frecuencia = (
                self.frecuencias_[palabra]
                / self.total_palabras_
            )

            probabilidad = min(
                1.0,
                np.sqrt(umbral / frecuencia)
            )

            if self.rng.random() < probabilidad:
                resultado.append(palabra)

        return resultado

    def _generar_pares(self, oracion):

        indices = [
            self.vocab_[palabra]
            for palabra in oracion
        ]

        for i, central in enumerate(indices):

            inicio = max(0, i - self.ventana)

            fin = min(
                len(indices),
                i + self.ventana + 1
            )

            for j in range(inicio, fin):

                if i != j:
                    yield central, indices[j]

    def entrenar(self, corpus):

        # Validar la configuracion
        if min(
            self.dimension,
            self.ventana,
            self.negativas,
            self.epocas,
            self.frecuencia_minima
        ) < 1 or not np.isfinite(self.tasa) or self.tasa <= 0:
            raise ValueError(
                "Hiperparametros no validos"
            )

        # Reiniciar el generador aleatorio
        self.rng = np.random.default_rng(
            self.random_state
        )

        self.perdida_ = []
        self.historial_ = []

        # Preparar el corpus y los pesos
        corpus_preparado = []

        for oracion in corpus:

            if isinstance(oracion, str):
                raise TypeError(
                    "El corpus debe contener "
                    "oraciones tokenizadas"
                )

            palabras = list(oracion)

            if not all(
                isinstance(palabra, str)
                and palabra.strip()
                for palabra in palabras
            ):
                raise ValueError(
                    "Los tokens deben ser textos validos"
                )

            corpus_preparado.append(palabras)

        corpus = corpus_preparado

        self._construir_vocabulario(corpus)

        if len(self.vocab_) < 2:
            raise ValueError(
                "Vocabulario insuficiente"
            )

        self._inicializar_matrices()
        self._construir_distribucion_ruido()

        # Filtrar palabras fuera del vocabulario
        corpus_filtrado = [
            [
                palabra for palabra in oracion
                if palabra in self.vocab_
            ]
            for oracion in corpus
        ]

        # Guardar el estado inicial
        self.historial_.append({
            "epoca": 0,
            "vectores": self.W_entrada_.copy(),
            "perdida": None
        })

        # Entrenamiento por epocas
        for epoca in range(self.epocas):

            perdida_total = 0.0
            cantidad_pares = 0

            for oracion in corpus_filtrado:

                oracion = self._submuestrear(
                    oracion
                )

                for central, positivo in (
                    self._generar_pares(oracion)
                ):

                    negativos = (
                        self._muestreo_negativo(
                            positivo
                        )
                    )

                    perdida_total += self._paso(
                        central,
                        positivo,
                        negativos
                    )

                    cantidad_pares += 1

            if cantidad_pares == 0:
                raise ValueError(
                    "No se generaron pares de "
                    "entrenamiento. Revisar corpus "
                    "o desactivar submuestreo."
                )

            perdida_media = (
                perdida_total / cantidad_pares
            )

            self.perdida_.append(perdida_media)

            # Guardar el estado de cada epoca
            self.historial_.append({
                "epoca": epoca + 1,
                "vectores": self.W_entrada_.copy(),
                "perdida": perdida_media,
                "pares": cantidad_pares
            })

        return self


    def vector(self, palabra):

        if self.W_entrada_ is None:
            raise ValueError(
                "El modelo no ha sido entrenado"
            )

        if palabra not in self.vocab_:
            raise KeyError(
                f"Palabra fuera del vocabulario: {palabra}"
            )

        indice = self.vocab_[palabra]

        return self.W_entrada_[indice].copy()

    def mas_similares(self, palabra, n=5):

        if not isinstance(n, int) or n < 1:
            raise ValueError(
                "n debe ser un entero positivo"
            )

        # Obtener el vector de consulta
        vector = self.vector(palabra)

        # Calcular las normas
        norma_vector = np.linalg.norm(vector)

        normas = np.linalg.norm(
            self.W_entrada_, axis=1
        )

        if norma_vector == 0:
            raise ValueError(
                "El vector tiene norma cero"
            )

        # Calcular los productos punto
        productos = self.W_entrada_ @ vector

        denominadores = normas * norma_vector

        # Calcular la similitud coseno
        similitudes = np.full(
            len(self.vocab_), -np.inf
        )

        np.divide(
            productos,
            denominadores,
            out=similitudes,
            where=denominadores > 0
        )

        # Excluir la palabra consultada
        indice = self.vocab_[palabra]

        similitudes[indice] = -np.inf

        # Ordenar de mayor a menor similitud
        orden = np.argsort(
            -similitudes, kind="stable"
        )

        palabras = list(self.vocab_)

        resultados = []

        for i in orden:

            if not np.isfinite(similitudes[i]):
                continue

            similitud = np.clip(
                similitudes[i], -1.0, 1.0
            )

            resultados.append(
                (palabras[i], float(similitud))
            )

            if len(resultados) == n:
                break

        return resultados
