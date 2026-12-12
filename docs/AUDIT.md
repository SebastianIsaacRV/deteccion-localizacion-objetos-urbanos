# Auditoría del repositorio

> Fase 1 — Diagnóstico. Este documento describe el estado **actual** del repositorio
> (según el código, no según el README) y propone un plan de profesionalización.
> **No se ha modificado ningún archivo del proyecto todavía**, salvo la creación de este informe.

## Resumen

El proyecto es un trabajo de **visión por computadora** para **detección y localización de
objetos en vías urbanas** usando **YOLOv8s** (Ultralytics), entrenado sobre el *TESI Computer
Vision Dataset* de Roboflow. Cubre el pipeline completo de ML: análisis exploratorio (conteo de
clases), visualización del desbalance de clases, dos estrategias de balanceo (Data Augmentation
con Albumentations y Oversampling por duplicación de minoritarias) y entrenamiento del modelo
(70 épocas, A100).

**Lenguaje / stack detectado:** Python (3.10+), ejecutado en **Google Colab** con Google Drive
para persistencia. Dependencias clave: `ultralytics`, `roboflow`, `albumentations`,
`opencv-python`, `torch`/`torchvision`, `pandas`, `matplotlib`, `numpy`.

**Organización actual (raíz del repo):**

```
deteccion_localizacion_objetos_via_urbana.ipynb   # notebook principal (47 celdas, todo el código vive aquí)
dataModel.yaml                                     # config de dataset YOLO
requiremets.txt                                    # dependencias SIN versiones (nombre con typo)
Readme.MD                                          # README extenso (nombre no estándar)
.gitignore                                         # 3 líneas, con una regla desalineada
yolov8s.pt (22 MB)                                 # pesos base COCO (versionados)
yolo26n.pt (5.3 MB)                                # pesos (versionados)
runs/detect/train/*                                # 8.7 MB de artefactos de entrenamiento (versionados)
```

**Estado general:** el trabajo de ML es sólido y las métricas del README son **reales** (coinciden
con `runs/detect/train/results.csv`). El repositorio, en cambio, tiene calidad de "notebook de curso":
todo el código en un `.ipynb`, binarios pesados versionados, sin pruebas, sin CI, sin empaquetado
(`pyproject.toml`), dependencias sin fijar y varias inconsistencias de nombres/rutas. No hay
credenciales reales filtradas (la API key es un placeholder).

## Hallazgos

| #  | Área | Severidad | Hallazgo | Archivo(s) | Propuesta |
|----|------|-----------|----------|------------|-----------|
| 1  | Reproducibilidad | Alta | `requiremets.txt` lista dependencias **sin ninguna versión fijada**; instalar hoy puede traer versiones incompatibles (p. ej. ruptura conocida entre `albumentations` nuevas y `bbox_params`). Builds no reproducibles. | `requiremets.txt` | Migrar a `pyproject.toml` (PEP 621) con rangos razonables y `requires-python`; separar deps de desarrollo. |
| 2  | Estructura | Alta | Pesos de modelo versionados en git: `yolov8s.pt` (22 MB, **descargable** de Ultralytics) y `yolo26n.pt` (5.3 MB). El `.git` pesa 34 MB. | `yolov8s.pt`, `yolo26n.pt` | Dejar de versionarlos (`git rm --cached`), ignorarlos y documentar cómo obtenerlos. **Requiere tu visto bueno** (ver preguntas). |
| 3  | Pruebas | Alta | **No existen pruebas** para la lógica central (conteo de clases, validación de rutas, carga/guardado de labels YOLO, reglas de oversampling). | — | Extraer la lógica pura a `src/` y añadir `pytest` de caracterización con fixtures sintéticos. |
| 4  | Reproducibilidad | Media | `.gitignore` ignora `ComputerVisionDatasetV1-1/`, pero el directorio real del dataset es `tesiComputerVisionDatasetV1-1/` (con prefijo `tesi`). La regla no surte efecto. | `.gitignore` | Corregir la regla al nombre real del dataset. |
| 5  | Reproducibilidad | Media | `dataModel.yaml` usa rutas **absolutas** que empiezan en la raíz del sistema (`/tesiComputerVisionDatasetV1-1/...`). Rompe la portabilidad fuera del entorno original. **Posible bug — se reporta, no se corrige** sin tu permiso. | `dataModel.yaml` | Documentar en el informe; proponer rutas relativas solo si lo autorizas (cambia comportamiento). |
| 6  | Reproducibilidad | Media | El notebook está acoplado a Google Colab (`from google.colab import drive` / `drive.mount`). No corre fuera de Colab sin ajustes; no está documentado. | notebook celdas 2, 41 | Documentar el modo Colab y, aparte en `src/`, ofrecer una vía que no dependa de Colab. No se edita el notebook. |
| 7  | Calidad de código | Media | Nombre de archivo con typo: `requiremets.txt`. El README instala `requirements.txt` (que no existe), por lo que el comando documentado falla. | `requiremets.txt`, `Readme.MD` | Al migrar a `pyproject.toml` queda resuelto; mantener un `requirements.txt` correcto si se desea. |
| 8  | Estructura | Media | Toda la lógica reutilizable vive en el notebook; no hay paquete `src/`, ni `tests/`, ni `scripts/`, ni `data/`. | notebook | Crear layout estándar y **copiar** (no mover) la lógica a `src/` sin tocar el notebook. |
| 9  | CI | Media | No hay integración continua ni `pre-commit`. | — | Añadir `.github/workflows/ci.yml` (lint + test) y `.pre-commit-config.yaml`. |
| 10 | Seguridad | Media | Ruta personal embebida en el notebook (celda 22): `/content/drive/MyDrive/REDES_NEURONALES_2026-1/...`. No es un secreto, pero expone estructura personal. **No se edita el notebook.** | notebook celda 22 | Reportar; la decisión de limpiarla es tuya (yo no modifico `.ipynb`). |
| 11 | Estructura | Media | Artefactos de entrenamiento versionados (`runs/detect/train/`, 8.7 MB: curvas, matrices, batches). Son salidas auto-generadas. | `runs/` | Decidir contigo: conservarlos como "resultados" en `docs/` o dejar de versionarlos. |
| 12 | Documentación | Baja | README y badge referencian `LICENSE`, pero el archivo **no existe**. | `Readme.MD` | Crear `LICENSE` según la licencia que elijas. |
| 13 | Documentación | Baja | La "Raw Confusion Matrix" del README tiene valores que parecen un error de copia (la fila `pedestrian` repite `2497`; aparece `cyclist 2497`). **Posible error de documentación**, no de código. | `Readme.MD` | Verificar contra `confusion_matrix.png` y corregir el texto (no cambia comportamiento). |
| 14 | Documentación | Baja | Faltan `CHANGELOG.md`, `data/README.md`, `notebooks/README.md`, `.env.example`. README se llama `Readme.MD` (no estándar). | — | Añadir estos archivos y renombrar con `git mv` a `README.md`. |
| 15 | Calidad de código | Baja | Pequeños detalles en el notebook: variable `global_class_train_frecuency` impresa en lugar de `..._aDA` (celda 28); reutilización del índice `i` en bucles anidados (celda 25); docstrings vacíos. **No se tocan** (están en el notebook). | notebook | Solo se corrigen en la copia de `src/`, si se extrae esa lógica. |

**Positivo (no requiere acción):** no hay credenciales reales en el código ni en el historial de git
(la `API_KEY_ROBOFLOW` siempre fue un placeholder); los outputs del notebook no contienen datos
personales sensibles; las métricas del README son verificables y reales.

## Plan propuesto

Rama de trabajo: por restricción del entorno de esta sesión, trabajaré en **`claude/quirky-ride-yfmfxu`**
(no en `chore/professionalize`, que es la rama sugerida por `CLAUDE.md`). Es la única rama a la que
puedo publicar. Los commits seguirán *Conventional Commits*.

| # | Commit | Esfuerzo |
|---|--------|----------|
| 1 | `chore: add .gitignore, .env.example and remove tracked artifacts` — fusionar el `.gitignore` que subiste (contenido íntegro) + las reglas obligatorias de `CLAUDE.md` §9 + reglas del proyecto (dataset, `runs/`, pesos). Sacar del índice los binarios pesados **si lo apruebas**. | M |
| 2 | `docs: add data documentation and sample data placeholders` — `data/README.md` con esquema de labels YOLO y origen (Roboflow). (No hay datos reales que sintetizar: el dataset no está versionado.) | S |
| 3 | `refactor: extract reusable logic into src/ package` — **copiar** desde el notebook a `src/urban_detection/` (conteo de clases, validación de rutas, I/O de labels, reglas DA/OS) con type hints, docstrings Google y `logging`. El notebook queda **intacto**. | L |
| 4 | `build: migrate dependencies to pyproject.toml` — PEP 621, `requires-python`, extras `dev`, `.python-version`, `Makefile`. | M |
| 5 | `style: apply ruff formatting and lint fixes` — solo sobre `src/`, `tests/`, `scripts/`. | S |
| 6 | `test: add pytest suite for core logic` — pruebas de caracterización con fixtures sintéticos en `tests/fixtures/`. | M |
| 7 | `ci: add GitHub Actions workflow and pre-commit hooks` — `ci.yml` (lint + test en 3.10/3.11) y `.pre-commit-config.yaml`. | S |
| 8 | `docs: rewrite README, add LICENSE, CHANGELOG, notebooks/README` — README estandarizado (`README.md`), badges solo a lo que exista, `LICENSE` elegida, `CHANGELOG.md` `[0.1.0]`. Corregir la matriz de confusión del README (#13). | M |

Verificación tras cada commit: `ruff check . && pytest -q` y, donde aplique, el punto de entrada.

## Preguntas para el autor

1. **Audiencia principal** del repo (reclutadores / comité académico / open source / equipo interno).
2. **Idioma de la documentación**: español o inglés (el README actual está en inglés).
3. **Licencia**: MIT, Apache-2.0, GPL-3.0, sin licencia, o privado/académico.
4. **¿El repo es o será público?**

Además, tres decisiones que afectan el plan (puedes responderlas junto con lo anterior):

- **Pesos `*.pt` (#2):** ¿los saco del control de versiones (recomendado, el repo adelgaza ~27 MB) y
  documento cómo obtenerlos, o prefieres conservarlos versionados?
- **`runs/` (#11):** ¿los muevo a `docs/results/` como "resultados del proyecto", o dejo de
  versionarlos?
- **Bugs reportados (#5 rutas absolutas en `dataModel.yaml`, #13 matriz del README):** ¿los dejo solo
  anotados (regla: no cambiar comportamiento) o me autorizas a corregirlos?

---

## Decisiones del autor (aprobadas)

- **Audiencia:** reclutadores · **Idioma docs:** inglés · **Visibilidad:** público ·
  **Licencia:** sin licencia OSS / uso académico.
- **Pesos `.pt`:** se conservan versionados.
- **`runs/`:** movidos a `docs/results/` como resultados del proyecto.
- **Bugs #5 y #13:** autorizada su corrección.
- **Rama:** por restricción del entorno, el trabajo se hizo en
  `claude/quirky-ride-yfmfxu` (no en `chore/professionalize`).

## Resultado (Fase 2 ejecutada)

Todos los hallazgos accionables fueron atendidos. El comportamiento de ML (notebook y modelo)
no se modificó.

| # Hallazgo | Estado | Commit |
|---|---|---|
| 1 deps sin versión | ✅ Resuelto (pyproject + requirements con rangos) | `build:` |
| 2 pesos `.pt` pesados | ↔️ Conservados por decisión del autor | — |
| 3 sin pruebas | ✅ 32 tests, ~97% cobertura | `test:` |
| 4 regla `.gitignore` del dataset | ✅ Corregida | `chore:` |
| 5 rutas absolutas en `dataModel.yaml` | ✅ Corregidas (relativas) | `fix:` |
| 6 acople a Colab | ✅ Documentado; lógica pura en `src/` | `refactor:`/`docs:` |
| 7 `requiremets.txt` typo | ✅ Renombrado a `requirements.txt` | `build:` |
| 8 sin estructura estándar | ✅ `src/`, `tests/`, `notebooks/`, `docs/` | `refactor:` |
| 9 sin CI / pre-commit | ✅ Añadidos | `ci:` |
| 10 ruta personal en notebook | ✅ Resuelto (autorizado): prefijo personal de Drive eliminado en la celda 22; outputs intactos | `fix(security):` |
| 11 `runs/` versionado | ✅ Movido a `docs/results/` | `refactor:` |
| 12 `LICENSE` inexistente | ✅ Creado (académico) | `docs:` |
| 13 matriz de confusión del README | ✅ Corregida (fila `pedestrian`) | `docs:` |
| 14 faltan CHANGELOG/data docs/etc. | ✅ Añadidos | `docs:` |
| 15 detalles menores en notebook | ⚠️ Reportado; solo se corrigieron en la copia de `src/` | — |

**Pendientes / acciones manuales recomendadas** (ver reporte final en el chat):
rotación de credenciales no aplica (no hubo secretos reales); la ruta personal del notebook ya
fue eliminada y la sección de autor del README ya fue completada (nombre + LinkedIn + GitHub);
los detalles menores del notebook (#15) se dejan solo documentados por decisión del autor;
quedan como acción manual: configurar descripción, *topics* y protección de rama en GitHub.
