# Data

The real dataset is **not** versioned in this repository (it is downloaded from
Roboflow at runtime and is git-ignored). This file documents where it comes from
and what it looks like.

## Source

**TESI Computer Vision Dataset** — Roboflow Universe:
<https://universe.roboflow.com/cv-2022-kyjj6/tesi>

## How to download it

1. Create a Roboflow account and get an API key (Settings → API keys).
2. Copy `.env.example` to `.env` and set `ROBOFLOW_API_KEY` (and, if needed, the
   workspace/project/version variables).
3. Run the download cell in
   `notebooks/deteccion_localizacion_objetos_via_urbana.ipynb`, or use the
   Roboflow SDK:

   ```python
   from roboflow import Roboflow

   rf = Roboflow(api_key="...")  # read from the environment in real code
   project = rf.workspace("sebastians-workspace-hr8j3").project("tesicomputervisiondatasetv1")
   project.version(1).download("yolov8")
   ```

This produces the `tesiComputerVisionDatasetV1-1/` directory next to the repo
root, matching the paths in `dataModel.yaml`.

## Layout

```
tesiComputerVisionDatasetV1-1/
├── train/
│   ├── images/        # original training images (.jpg)
│   ├── labels/        # YOLO labels (.txt)
│   ├── images_OS/     # oversampled minority-class images (generated)
│   └── labels_OS/
├── train_DA/
│   ├── images_DA/     # augmented images (Albumentations, generated)
│   └── labels_DA/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

The `*_OS` and `*_DA` directories are produced by the oversampling and
data-augmentation steps in the notebook; they are not part of the original
download.

## Label format (YOLO)

One object per line, with bounding-box coordinates normalized to `[0, 1]`:

```
<class_id> <x_center> <y_center> <width> <height>
```

| class_id | name          |
|----------|---------------|
| 0        | bus           |
| 1        | construction  |
| 2        | cyclist       |
| 3        | pedestrian    |
| 4        | vehicle       |

## Privacy note

The dataset contains street-scene imagery. If you redistribute any sample images,
make sure doing so complies with the Roboflow Universe dataset terms.
