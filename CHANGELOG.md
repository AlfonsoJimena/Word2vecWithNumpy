# Changelog

Todos los cambios notables del proyecto **Word2VecWithNumpy** se documentarán en este archivo.

El formato se basa en [Keep a Changelog](https://keepachangelog.com/es-ES/1.0.0/) y este proyecto se adhiere al [Versionado Semántico](https://semver.org/lang/es/).

## [Unreleased]

## [0.1.2] - 2026-11-29
### Added
- Sección "Resultados" en el `README.md`: loss media por época, vecinos más cercanos y analogías de un entrenamiento con `main.py`.
- Sección "Tests" en el `README.md` con las instrucciones para ejecutar la batería con pytest.

### Changed
- `README.md` reescrito en un tono técnico y neutro, con las secciones reordenadas: descripción, resultados, instalación y uso, estructura, metodología, lo aprendido y hoja de ruta.
- La sección "Futuras ideas" se integra en la hoja de ruta, que ya recogía su contenido.

### Removed
- `W_in.npy` y `word2idx.json` dejan de estar versionados, ya que son artefactos generados por el entrenamiento.

### Fixed
- Rutas del `README.md`: ruta del corpus (`word2vec_numpy/data/corpus.txt`), nombre del paquete (`word2vec_numpy/`) y árbol de carpetas.
- `.gitignore`: los patrones `embeddings/*.npy` y `embeddings/*.json` quedaban anclados a la raíz del repositorio y no ignoraban `word2vec_numpy/embeddings/`.

## [0.1.1] - 2026-11-19
### Added
- Workflow `vigilar-codeowners.yml` que avisa cuando alguien que no es el propietario modifica `CODEOWNERS`.
- `.github/ISSUE_TEMPLATE/config.yml`: desactiva las issues en blanco y añade un enlace para informar de vulnerabilidades en privado.

### Changed
- `CODEOWNERS` declara explícitamente al propietario de `.github/` y de los workflows.

### Fixed
- La plantilla de issues (`general.md`) no aparecía al crear una issue porque le faltaba la cabecera YAML.

## [0.1.0] - 2026-11-19
### Added
- Primera versión funcional del motor Word2Vec desde cero.
- Implementación algorítmica de la arquitectura CBOW con Negative Sampling usando NumPy puro.
- Script de volcado de corpus masivo desde Wikipedia (`corpusextract.py`).
- Módulos de inicialización, *forward pass*, cálculo de gradientes y *backward pass* optimizados con indexación de tensores.
- Batería de tests inicial para verificar la integridad de las funciones matemáticas.
- Confirmación de reproducibilidad y portabilidad del entorno en múltiples dispositivos Windows.
- Documentación principal (`README.md`) con la arquitectura del sistema y los pasos de instalación.
- Creación del `CHANGELOG.md`.
- Guía de contribución (`CONTRIBUTING.md`) con el flujo de trabajo y:
    - Convención de nombres de ramas
    - Conventional Commits
    - Reglas para Pull Requests
- Carpeta `.github` con los siguientes archivos:
    - `CODEOWNERS`
    - `ISSUE_TEMPLATE/general.md`
    - `PULL_REQUEST_TEMPLATE.md`

[Unreleased]: https://github.com/AlfonsoJimena/Word2vecWithNumpy/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/AlfonsoJimena/Word2vecWithNumpy/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/AlfonsoJimena/Word2vecWithNumpy/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/AlfonsoJimena/Word2vecWithNumpy/releases/tag/v0.1.0
