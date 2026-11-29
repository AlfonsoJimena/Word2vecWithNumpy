# Word2VecWithNumpy - Un modelo pequeño en local

[![Versión](https://img.shields.io/badge/versión-0.1.1-blue)](CHANGELOG.md)
[![NumPy](https://img.shields.io/badge/NumPy-puro-013243)](https://numpy.org/)
[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-green)](LICENSE)
 
Implementación de **CBOW con negative sampling** en NumPy puro, sin frameworks
de deep learning (PyTorch/TensorFlow). El objetivo es comprender el modelo de
principio a fin: desde la extracción de datos para construir el corpus y el
diseño e implementación del algoritmo en Python y NumPy, hasta su verificación
y la evaluación de su rendimiento.

El proyecto surge de un ejercicio planteado en el proceso de selección del ML
Engineering Internship de JetBrains y se desarrolló como proyecto de verano.

## Resultados

Resultados de un entrenamiento con `python main.py` tal cual está en el repo:

- Corpus: 10.000 artículos de la Wikipedia en español (`wikimedia/wikipedia`, `20231101.es`), generado con `corpusextract.py`.
- Hiperparámetros de `main.py`: `MIN_COUNT=10`, `WINDOW_SIZE=5`, `EMBEDDING_DIM=100`, `NEGATIVE_SAMPLES=5`, `LEARNING_RATE=0.025`, `EPOCHS=5`, `SEED=42`.
- Vocabulario: 71.253 palabras; ≈6,5 M tokens tras el subsampling.
- Tiempo de entrenamiento: ≈57 min en CPU (≈11 min por época).

> El subsampling se ejecuta antes de fijar la semilla, así que los números pueden variar ligeramente entre ejecuciones.

### Loss

Loss media por época, tal como la imprime `train()`:

| Época | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Loss media | 2.9543 | 2.6047 | 2.4490 | 2.3102 | 2.1831 |

### Vecinos más cercanos

Top 5 según `most_similar()` de `evaluate.py` (similitud coseno):

| Palabra | Vecinos más cercanos |
|---|---|
| rey | emperador (0.981), germánico (0.973), trono (0.972), sacro (0.971), constantino (0.971) |
| madrid | barcelona (0.962), dedicada (0.910), complutense (0.906), bellas (0.902), fundación (0.880) |
| música | musicales (0.911), musical (0.858), artistas (0.838), folclórica (0.828), intérpretes (0.812) |
| guerra | tras (0.943), campaña (0.942), aliados (0.939), retirada (0.938), tratado (0.932) |
| lunes | jueves (0.997), sábado (0.996), miércoles (0.995), martes (0.995), viernes (0.994) |

### Analogías

Calculadas como `b − a + c` con la misma similitud coseno, excluyendo las tres palabras de la consulta (`evaluate.py` todavía no incluye esta función):

| Analogía | Top 5 | Respuesta esperada |
|---|---|---|
| rey − hombre + mujer | sultán, cónclave, coronado, trono, esmalcalda | reina: posición 21 |
| madrid − españa + francia | parís, turín, milán, pontificia, sepultados | parís: posición 1 |
| madrid − españa + italia | milán, honor, dedicado, bolonia, lieja | roma: posición 1622 |

## Instalación
Clonar el repositorio y acceder a él desde la terminal.

A continuación, ejecutar los siguientes comandos:
 
```bash
# Crear entorno virtual
python -m venv venv

# Activar en Windows
venv\Scripts\activate

# Activar en Linux/MacOS (Todavía no se ha probado en estos SO)
source venv/bin/activate
```
Con el entorno activado, instalar las dependencias:

```bash
pip install -r requirements.txt
```
 
## Uso
 
1. Colocar el corpus de texto en la ruta word2vec_numpy/data/corpus.txt.
(Como alternativa, el script de extracción vuelca datos directamente desde Wikipedia):

```bash
python corpusextract.py
```

2. Ajustar, si se desea, los hiperparámetros en `main.py` (dimensión, ventana, epochs...).
3. Entrenar:
```bash
python main.py
```
 
4. Evaluar los embeddings resultantes:
```bash
python evaluate.py
```
 
## Arquitectura del proyecto
 
El sistema abarca desde la extracción del corpus hasta la evaluación de los
embeddings entrenados, pasando por el módulo `word2vec`, que contiene el
bucle de entrenamiento:
 
![Diagrama de flujo del proyecto](images/diagrama_flujo.png)
 
## Estructura del proyecto
 
```
Word2vecWithNumpy/
├── .github/
├── images/
├── papers/                       # papers usados para el desarrollo
├── word2vec_numpy/
│   ├── data/
│   │   └── corpus.txt
│   ├── embeddings/               # se genera al entrenar el modelo
│   │   ├── .gitkeep
│   │   ├── W_in.npy
│   │   └── word2idx.json
│   ├── tests/                    # se prueban todas las funciones de word2vec/
│   │   ├── __init__.py
│   │   ├── test_model.py
│   │   ├── test_preprocessing.py
│   │   ├── test_sampling.py
│   │   └── test_train.py
│   └── word2vec/                 # motor
│       ├── __init__.py
│       ├── preprocessing.py      # tokenizar, vocabulario, subsampling
│       ├── sampling.py           # pares (contexto, centro) + negative sampling
│       ├── model.py              # inicialización, forward, gradientes (CBOW)
│       └── train.py              # el bucle de entrenamiento (SGD)
├── .gitignore
├── CHANGELOG.md
├── CONTRIBUTING.md
├── corpusextract.py              # archivo para volcar datos de wikipedia para el modelo
├── evaluate.py                   # similitud coseno, vecinos más cercanos
├── LICENSE
├── main.py                       # orquesta todo el sistema
├── README.md
└── requirements.txt
```

### Tests

Los tests de `word2vec_numpy/tests/` se ejecutan con pytest, que no está incluido en `requirements.txt`:

```bash
pip install pytest
python -m pytest
```

## Bucle de entrenamiento
 
Detalle del bucle de entrenamiento (`forward_cbow` → `backward_cbow` →
`sgd_update`) y las formas de los tensores que se pasan entre cada etapa:
 
![Bucle de entrenamiento y esquema de tensores](images/bucle_entrenamiento.png)
 
## Metodología

El desarrollo siguió un enfoque de **ingeniería inversa**: a partir de los papers de referencia (carpeta `papers/`), el modelo se descompuso en sus componentes para reconstruirlo uno a uno. Se utilizaron asistentes de IA como apoyo para la estructura inicial y para entender las derivaciones matemáticas; la implementación y los tests son propios. Los tests sirvieron tanto para verificar cada función como para validar la comprensión de las partes matemáticas.

## Lo aprendido

- Preprocesado del corpus y generación de pares y negativos **(preprocessing.py y sampling.py)**, sobre la base de la formación en Ingeniería y Sistemas de Datos (UPM).
- Las matemáticas del modelo **(model.py y evaluate.py)**: flujo de datos y actualización de pesos, gradientes y matrices durante el entrenamiento, a partir del paper original de Mikolov y de trabajos que lo explican.
- Diseño de tests con una profundidad no abordada en trabajos anteriores.
- La motivación del **negative sampling**: sin él, el coste computacional del entrenamiento sería inasumible.
- Organización, limpieza y presentación de un sistema completo.

## Hoja de ruta

Próximos pasos del proyecto, agrupados por versión. Los cambios de cada versión publicada se detallan en el [CHANGELOG](CHANGELOG.md).

### v0.1.0 — Punto de partida

- [x] Unificar el historial en el `CHANGELOG.md` y publicar la etiqueta `v0.1.0`.

### v0.2.0 — Infraestructura

- [ ] Separar las dependencias de ejecución y de desarrollo (`pytest`, `datasets`...) y fijar versiones mínimas.
- [ ] Pipeline de tests en GitHub Actions sobre Linux, Windows y macOS con varias versiones de Python.
- [ ] Comprobar que la CI detecta fallos alterando hiperparámetros a propósito.
- [ ] Hooks de pre-commit con Black y Ruff.
- [ ] Activar Dependabot para vigilar las dependencias.
- [x] Unificar la ruta del corpus entre el README y `main.py`.

### v0.3.0 — Limpieza del código

- [ ] Migrar nombres de variables, funciones y docstrings a inglés técnico.

### v1.0.0 — Demo

- [ ] CLI interactiva para explorar los embeddings: vecinos más cercanos, similitud, analogías y palabra intrusa.
- [ ] Ajustar hiperparámetros y lanzar el entrenamiento desde la CLI, sin editar `main.py`.
- [ ] README bilingüe (`README.md` en inglés y `README.es.md` en español), con capturas de la CLI, animaciones en los diagramas e instalación para los tres sistemas operativos.

### Más adelante

- [ ] Buscar una utilidad real para el motor (búsqueda o clasificación de apuntes, expansión de búsquedas con sinónimos...).
- [ ] Valorar dockerizar el proyecto.

## Notas
 
- Variante: **CBOW** (varias palabras de contexto predicen la palabra centro).
- Optimización: **negative sampling** en vez de softmax completo (más rápido,
  y evita normalizar sobre todo el vocabulario en cada paso).
- Todo el forward/backward está implementado a mano con NumPy — sin autograd.
- Se han usado los papers de Mikolov junto con otros explicativos y de contexto como referencias.