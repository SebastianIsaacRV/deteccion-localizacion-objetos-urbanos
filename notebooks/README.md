# Notebooks

## `deteccion_localizacion_objetos_via_urbana.ipynb`

The main, end-to-end notebook for the project. It is kept as the authoritative
record of the experiment and is **not** modified by the professionalization work
(its cells and outputs are preserved as-is). The reusable, pure logic has been
copied into the `urban_detection` package under `src/` and is covered by tests.

**Objective:** train and evaluate a YOLOv8s detector for five urban road classes,
while explicitly addressing class imbalance.

**Pipeline (by section):**

1. Environment setup and imports.
2. Dataset download from Roboflow.
3. Exploratory analysis: per-image class frequency and imbalance plots.
4. **Data Augmentation** (Albumentations) on minority-only images.
5. Class frequency after augmentation.
6. **Oversampling**: duplication of minority-only images.
7. YOLOv8s training (70 epochs, `imgsz=640`, `batch=16`, `cls=2.0`).
8. Results: metrics, curves and confusion matrices.

**Inputs:**

- `tesiComputerVisionDatasetV1-1/` dataset (downloaded from Roboflow; see
  [`../data/README.md`](../data/README.md)).
- `yolov8s.pt` base weights.
- `dataModel.yaml` dataset configuration.
- `ROBOFLOW_API_KEY` (environment variable) to download the dataset.

**Outputs:**

- A trained model and training artifacts under `runs/` (the published run's
  artifacts are kept in [`../docs/results/`](../docs/results/)).

**Environment:** originally developed on Google Colab with Google Drive. It can
run locally with the full ML stack installed (`pip install -e ".[ml,notebook]"`);
the Colab-specific `drive.mount(...)` cells can be skipped outside Colab.

> Note: the notebook is intentionally left unchanged, so lint/format tools skip
> it. A few minor issues noted during the audit (e.g. a mislabeled print
> variable) live only in the notebook and are documented in
> [`../docs/AUDIT.md`](../docs/AUDIT.md).
