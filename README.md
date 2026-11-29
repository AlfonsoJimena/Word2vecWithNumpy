# Word2VecWithNumpy - Un pequeñísimo modelo en local

[![Versión](https://img.shields.io/badge/versión-0.1.1-blue)](CHANGELOG.md)
[![NumPy](https://img.shields.io/badge/NumPy-puro-013243)](https://numpy.org/)
[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-green)](LICENSE)
 
Implementación de **CBOW con negative sampling** en NumPy puro, sin frameworks
de deep learning (PyTorch/TensorFlow), como ejercicio para entender de primera
mano todo lo relacionado con el modelo. Desde la extracción de datos para crear
el corpus, pasando por el diseño y desarrollo del algoritmo a puro Python y Numpy,
hasta su comprobación y evaluación del rendimiento del modelo.

Este proyecto nace de una pregunta de una interview para una posición Internship 
en JetBrains (ML Engineering Internship). Al no poder presentarme a dicha entrevista 
por cuestiones de tiempo y responsabilidades universitarias, he decidido desarrollar
este proyecto como un summer side-project. El principal objetivo de este proyecto es
entender todo el sistema Word2Vec y, quizás en un futuro, esta sea la base de otro
proyecto, donde pueda implementar este motor para un caso práctico y todo desde local. 
(con las limitaciones que esto implica, al ser local).

Siendo sincero, y teniendo en cuenta mi background de estudiante de Ingeniería de Datos (Grado en Ingeniería y Sistemas de Datos en la UPM). Parte del sistema ha sido muy difícil de desarrollar y comprender.
- La parte de ingeniería dentro del word2vec **(preprocessing.py y sampling.py)** no me supuso mucho esfuerzo, ya que este tipo de trabajo se ha cubierto muy bien en mi grado con asignaturas y proyectos de asignaturas.
- La parte de matemática pura **(model.py y evaluate.py)** ha sido en su mayoría todo un reto. En la carrera hemos 
profundizado en las matemáticas que hay detrás de un modelo, pero no hasta el punto de entender lo que un graduado en matemáticas entendería :P. Por tanto, ayudándome del paper original de Mikolov, papers que explican el paper de 
Mikolov y herramientas de IA como Gemini, conseguí medio-entender el flujo de los datos y como iban actualizándose los pesos, gradientes y matrices en cada entrenamiento. Aunque este no es mi punto fuerte.
- En este proyecto también aprendí a hacer tests, cosa que no había hecho de forma tan profunda anteriormente.
- Además, he comprendido el por qué del **Negative Sampling y la Teoría de los Grandes Números**, sin estos 2 conceptos el entrenamiento del modelo sería eterno.
- Además de lo dicho anteriormente, he aprendido a organizar, limpiar y dejar muy presentable un sistema.

Mi flujo de trabajo para este proyecto de aprendizaje ha sido básicamente de **ingeniería inversa**, donde iba desmontando poco a poco el modelo para construirlo yo y finalmente entender todo el flujo.

- Primero de todo reuní los papers (están en la carpeta de papers del proyecto) que usaría como referencia.
- No estoy loco, y por eso usé Claude para este proyecto. Teniendo el objetivo de lo que quería hacer claro (desarrollar el algoritmo Word2Vec a mano usando Numpy y sin ninguna otra librería externa y luego probar el algoritmo) le pedí una plantilla. Esta plantilla contenía un esquema de carpetas para organizar el proyecto de forma básica, el nombre de las funciones que tendría que desarrollar junto con una pequeña descripción de que debían hacer junto con sus args y referencias a los papers originales.
- Con este esqueleto comencé a trabajar, me apoyé en mis conocimientos de ingeniería de datos, programación, papers y documentación oficial para desarrollar una base del proyecto. Para las partes más matemáticas use IAs como Gemini para que me explicase paso a paso cómo debería fluir por dentro de las funciones y entre funciones los datos, ya que la matemática detrás es muy extensa y conseguir entender el funcionamiento ya es todo un reto para mi, ya que mi punto fuerte es la ingeniería, no las matemáticas muy avanzadas. 
- Una vez montada la base, me dediqué a montar tests que me sirvieron para 2 cosas principalmente: Primero para comprobar q mis funciones iban bien y luego para entender del todo bien el funcionamiento de las partes más matemáticas del sistema.
- Después de pasar todos los test y comprobar que el modelo funciona mas o menos bien con un corpus extraido de wikipedia, me puse manos a la obra para dejar el proyecto presentable y reproducible.

## Futuras ideas y avances para el proyecto
Aparte de pulir y dejar más profesional este README.md, tengo pensado modificar un poco más el código base, ya que tengo un código en "espaniglish", esto provoca que seguir el código resulta en una tarea algo difícil para alguien aparte de mí, pero por ahora lo dejo disponible ya que funciona sin problema y es reproducible.

Pienso en sacarle alguna utilidad en un futuro a este motor, aunque sea pequeña (análisis de sentimiento, un pequeño ChatBot local...), pero por ahora me queda trabajo, ya que quiero dejar este proyecto totalmente presentable y reproducible tanto en Linux, Windows y MacOS. Me planteo incluso la posibilidad de poder dockerizarlo.

## Instalación
Clona este repositorio en tu máquina y accede a él desde la terminal.

Después, ejecuta los siguientes comandos:
 
```bash
# Crear entorno virtual
python -m venv venv

# Activar en Windows
venv\Scripts\activate

# Activar en Linux/MacOS (Todavía no se ha probado en estos SO)
source venv/bin/activate
```
Una vez activado el entorno, instala las dependencias necesarias:

```bash
pip install -r requirements.txt
```
 
## Uso
 
1. Coloca tu corpus de texto en la ruta word2vec_numpy/data/corpus.txt.
(Alternativamente, puedes ejecutar el script de extracción para volcar datos directamente desde Wikipedia):

```bash
python corpusextract.py
```

2. Ajusta hiperparámetros en `main.py` si quieres usando un editor de código (dimensión, ventana, epochs...).
3. Entrena:
```bash
python main.py
```
 
4. Prueba los embeddings resultantes:
```bash
python evaluate.py
```
 
## Arquitectura del proyecto
 
El sistema completo va desde la extracción del corpus hasta la evaluación de
los embeddings entrenados, pasando por el módulo `word2vec` donde vive el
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
 
## Bucle de entrenamiento / Training loop
 
Detalle del bucle de entrenamiento (`forward_cbow` → `backward_cbow` →
`sgd_update`) y las formas de los tensores que se pasan entre cada etapa:
 
![Bucle de entrenamiento y esquema de tensores](images/bucle_entrenamiento.png)
 
## Results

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

## Hoja de ruta

Próximos pasos del proyecto, agrupados por versión. Los cambios de cada versión publicada se detallan en el [CHANGELOG](CHANGELOG.md).

### v0.1.0 — Punto de partida

- [ ] Unificar el historial en el `CHANGELOG.md` y publicar la etiqueta `v0.1.0`.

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