"""Reusable logic for the urban road object-detection project.

This package extracts the pure, testable logic from the training notebook:
class/label configuration, YOLO label I/O, per-image class counting and the
class-balancing decision rules. It intentionally depends only on the standard
library so it can be imported and tested without the heavy ML stack.
"""

from __future__ import annotations

from urban_detection.balancing import is_valid_image, should_duplicate
from urban_detection.class_counts import (
    combine_frequencies,
    count_class_frequency,
    validate_dataset_paths,
)
from urban_detection.config import (
    CLASS_ID_TO_NAME,
    CLASS_NAMES,
    DATASET_DIRNAME,
    DEFAULT_MAJORITY_CLASS_IDS,
    DEFAULT_MINORITY_CLASS_IDS,
    NAME_TO_CLASS_ID,
    DatasetPaths,
)
from urban_detection.labels import (
    get_class_ids_from_label,
    load_yolo_labels,
    save_yolo_labels,
)

__version__ = "0.1.0"

__all__ = [
    "CLASS_ID_TO_NAME",
    "CLASS_NAMES",
    "DATASET_DIRNAME",
    "DEFAULT_MAJORITY_CLASS_IDS",
    "DEFAULT_MINORITY_CLASS_IDS",
    "NAME_TO_CLASS_ID",
    "DatasetPaths",
    "combine_frequencies",
    "count_class_frequency",
    "get_class_ids_from_label",
    "is_valid_image",
    "load_yolo_labels",
    "save_yolo_labels",
    "should_duplicate",
    "validate_dataset_paths",
    "__version__",
]
