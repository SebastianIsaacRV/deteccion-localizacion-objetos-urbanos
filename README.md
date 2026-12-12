# Urban Road Object Detection and Localization

> Detecting and localizing five classes of urban road objects (bus, construction,
> cyclist, pedestrian, vehicle) with **YOLOv8s**, including an explicit study of
> class imbalance and two rebalancing strategies — **Data Augmentation**
> (Albumentations) and **Oversampling** — on the TESI Computer Vision Dataset.

[![CI](https://github.com/SebastianIsaacRV/deteccion-localizacion-objetos-urbanos/actions/workflows/ci.yml/badge.svg)](https://github.com/SebastianIsaacRV/deteccion-localizacion-objetos-urbanos/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8s-Ultralytics-purple)](https://github.com/ultralytics/ultralytics)
[![Dataset](https://img.shields.io/badge/Dataset-Roboflow%20Universe-orange)](https://universe.roboflow.com/cv-2022-kyjj6/tesi)
[![License](https://img.shields.io/badge/license-Academic-green)](./LICENSE)

---

## Problem / motivation

Reliable detection of road agents (pedestrians, cyclists, vehicles, buses) and
roadworks is a building block for driver-assistance and urban-mobility systems.
Real traffic datasets are **heavily imbalanced** — here `vehicle` outnumbers
`cyclist` by ~12×. This project trains a YOLOv8s detector on such a dataset and
measures whether targeted rebalancing (augmentation + oversampling of minority
classes) helps the model detect the rare but safety-critical classes.

## Highlights

- End-to-end pipeline: EDA → imbalance analysis → rebalancing → training → evaluation.
- Two rebalancing strategies implemented from scratch: **Data Augmentation**
  (Albumentations, minority-only) and **Oversampling** (duplication of
  minority-only images).
- Final model reaches **mAP@50 = 79.9%** / **mAP@50-95 = 50.8%** across 5 classes.
- Reusable, tested Python package (`urban_detection`) with CI, linting and ~97%
  unit-test coverage on the core logic.

## Target classes

| ID | Class          | Description                         |
|----|----------------|-------------------------------------|
| 0  | `bus`          | Buses and public transport          |
| 1  | `construction` | Construction elements / road works  |
| 2  | `cyclist`      | Cyclists                            |
| 3  | `pedestrian`   | Pedestrians                         |
| 4  | `vehicle`      | Vehicles (cars, trucks, vans, etc.) |

## Architecture

```mermaid
flowchart LR
    A[Roboflow<br/>TESI dataset] --> B[EDA &<br/>class-imbalance analysis]
    B --> C1[Data Augmentation<br/>minority-only<br/>Albumentations]
    B --> C2[Oversampling<br/>minority-only<br/>duplication]
    C1 --> D[(Balanced<br/>training set)]
    C2 --> D
    A --> D
    D --> E[YOLOv8s<br/>training - 70 epochs]
    E --> F[Evaluation<br/>mAP, PR curves,<br/>confusion matrix]
```

## Dataset

**Source:** [TESI Computer Vision Dataset — Roboflow Universe](https://universe.roboflow.com/cv-2022-kyjj6/tesi)

Images per class (an image is counted once per class it contains):

| Split      | bus   | construction | cyclist | pedestrian | vehicle | Total      |
|------------|-------|--------------|---------|------------|---------|------------|
| Train      | 797   | 1,781        | 532     | 2,588      | 6,515   | **12,213** |
| Valid      | 217   | 534          | 137     | 760        | 1,868   | **3,516**  |
| Test       | 114   | 254          | 82      | 368        | 922     | **1,740**  |
| **Global** | 1,128 | 2,569        | 751     | 3,716      | 9,305   | **17,469** |

> ⚠️ **Class imbalance:** `vehicle` outnumbers `cyclist` by ~**12.4×**, which
> motivates the rebalancing strategies.

The dataset itself is **not** versioned in this repository. See
[`data/README.md`](./data/README.md) for its schema and how to download it.

## Requirements

- Python 3.10+
- For training/inference: the ML stack in `requirements.txt` (Ultralytics,
  PyTorch, Albumentations, OpenCV, …). A CUDA GPU is recommended — the published
  run used an NVIDIA A100; the project also runs on Google Colab (T4).
- For development only (lint + tests): no heavy dependencies are needed.

## Installation

Development tooling only (lint + tests, lightweight):

```bash
pip install -e ".[dev]"
```

Full stack to run the notebook / train the model:

```bash
pip install -e ".[ml,notebook]"
# or, equivalently, the classic requirements file:
pip install -r requirements.txt
```

To (re)download the dataset you need a Roboflow API key. Copy `.env.example` to
`.env` and fill in `ROBOFLOW_API_KEY` (see [`data/README.md`](./data/README.md)).

## Usage

The full exploratory + training pipeline lives in the notebook
[`notebooks/deteccion_localizacion_objetos_via_urbana.ipynb`](./notebooks/deteccion_localizacion_objetos_via_urbana.ipynb)
(documented in [`notebooks/README.md`](./notebooks/README.md)).

Common tasks are available through the `Makefile`:

```bash
make lint      # ruff check + format check
make test      # run the test suite
make cov       # tests with a coverage report
make run       # train YOLOv8s (requires the ML stack and the dataset)
make notebook  # launch JupyterLab
```

Training (what `make run` executes) reproduces the published configuration:

```bash
yolo detect train model=yolov8s.pt data=dataModel.yaml \
     epochs=70 imgsz=640 batch=16 cls=2.0 project=runs
```

Using the reusable package directly:

```python
from urban_detection import count_class_frequency, CLASS_ID_TO_NAME

counts = count_class_frequency("tesiComputerVisionDatasetV1-1/train/labels", CLASS_ID_TO_NAME)
print(counts)  # -> {'bus': 797, 'construction': 1781, 'cyclist': 532, ...}
```

## Project structure

```
.
├── .github/workflows/ci.yml   # CI: ruff + pytest on 3.10 / 3.11
├── data/README.md             # dataset schema and how to obtain it (data is not versioned)
├── docs/
│   ├── AUDIT.md               # repository audit / professionalization report
│   └── results/               # training outputs (metrics, curves, confusion matrices)
├── notebooks/                 # the main training notebook (+ its README)
├── src/urban_detection/       # reusable, tested package (config, labels, counting, balancing)
├── tests/                     # pytest suite for the core logic
├── dataModel.yaml             # YOLO dataset config (relative paths + classes)
├── requirements.txt           # full ML stack (mirrors the "ml" extra)
├── pyproject.toml             # packaging, ruff, pytest, coverage config
├── Makefile                   # install / lint / test / run / notebook
├── yolov8s.pt                 # YOLOv8s base weights (pretrained on COCO)
└── yolo26n.pt                 # additional weights
```

## Results

> Full set of plots in [`docs/results/`](./docs/results/). Metrics below come
> directly from `docs/results/results.csv` (final epoch).

### Experiment configuration

| Parameter          | Value                         |
|--------------------|-------------------------------|
| Base model         | `yolov8s.pt` (pretrained)     |
| Epochs             | 70                            |
| Image size         | 640 × 640                     |
| Batch size         | 16                            |
| Classification loss weight (`cls`) | 2.0 (raised to help minority classes) |
| Classes            | 5                             |
| Hardware           | NVIDIA A100-SXM4-80GB         |

### Overall metrics (best model)

| Metric      | Value     |
|-------------|-----------|
| Precision   | **81.9%** |
| Recall      | **72.6%** |
| mAP@50      | **79.9%** |
| mAP@50-95   | **50.8%** |

### Per-class metrics (best model)

| Class        | Precision | Recall | mAP@50 | mAP@50-95 |
|--------------|----------:|-------:|-------:|----------:|
| bus          | 82.0%     | 81.5%  | 85.8%  | 65.6%     |
| construction | 76.9%     | 64.6%  | 72.6%  | 37.4%     |
| cyclist      | 75.9%     | 65.7%  | 71.1%  | 46.4%     |
| pedestrian   | 84.2%     | 67.8%  | 78.3%  | 42.0%     |
| vehicle      | 90.6%     | 83.4%  | 91.6%  | 62.5%     |
| **all**      | **81.9%** | **72.6%** | **79.9%** | **50.8%** |

### Training curves and confusion matrix

| Training curves | Confusion matrix (normalized) |
|---|---|
| ![Training results](./docs/results/results.png) | ![Normalized confusion matrix](./docs/results/confusion_matrix_normalized.png) |

Raw confusion matrix counts (rows = predicted, columns = true; source:
`docs/results/confusion_matrix.png`):

| Predicted \ True | bus | construction | cyclist | pedestrian | vehicle | background |
|------------------|:---:|:---:|:---:|:---:|:---:|:---:|
| **bus**          | **228** | 0 | 0 | 0 | 26 | 63 |
| **construction** | 0 | **2026** | 0 | 3 | 8 | 1081 |
| **cyclist**      | 0 | 0 | **151** | 32 | 6 | 45 |
| **pedestrian**   | 0 | 4 | 41 | **2497** | 9 | 793 |
| **vehicle**      | 35 | 1 | 2 | 7 | **16207** | 2807 |
| **background (FN)** | 18 | 606 | 27 | 765 | 2134 | — |

### Observations

- `vehicle` is the best-detected class (mAP@50 = 91.6%), helped by its dominance,
  but the model is "trigger-happy": a large share of background is predicted as
  vehicle (2,134 false positives in the background column).
- `bus` has the highest localization quality (mAP@50-95 = 65.6%) and its main
  confusion is with `vehicle`.
- `construction` has the lowest recall (64.6%); 1,081 instances are lost to
  background, reflecting its visual heterogeneity.
- `cyclist` ↔ `pedestrian` confusion is asymmetric: ~19% of true cyclists are
  predicted as pedestrians, while the reverse is small.

## Limitations and future work

- Rebalancing is applied but the two strategies are **not** compared head-to-head
  with a controlled ablation; a baseline-vs-DA-vs-OS study would quantify their effect.
- No test-set evaluation is reported (metrics are on validation).
- The augmentation/oversampling pipeline still lives in the notebook; only the
  pure helpers were extracted to `src/`. A CLI for the full pipeline is a natural
  next step.
- High background→vehicle false-positive rate suggests revisiting confidence
  thresholds or adding hard-negative mining.

## Author

**Sebastián Isaac Vega Robles**

- LinkedIn: [sebastianisaacvr](https://www.linkedin.com/in/sebastianisaacvr)
- GitHub: [@SebastianIsaacRV](https://github.com/SebastianIsaacRV)
- Developed as part of the **Neural Networks 2026-1** course.

## License

Academic use. See [`LICENSE`](./LICENSE). The original dataset is subject to the
terms of [Roboflow Universe](https://roboflow.com/licensing).
