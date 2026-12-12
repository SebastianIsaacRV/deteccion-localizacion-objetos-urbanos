"""Centralized configuration: classes, label mappings and dataset paths.

This module holds the constants and small helpers shared across the project so
that class names, class ids and directory layout live in a single place instead
of being hard-coded in every notebook cell or script.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

#: Ordered class names, matching the YOLO class ids used by the dataset.
CLASS_NAMES: tuple[str, ...] = ("bus", "construction", "cyclist", "pedestrian", "vehicle")

#: Mapping from YOLO class id to class name.
CLASS_ID_TO_NAME: dict[int, str] = dict(enumerate(CLASS_NAMES))

#: Mapping from class name to YOLO class id.
NAME_TO_CLASS_ID: dict[str, int] = {name: idx for idx, name in CLASS_ID_TO_NAME.items()}

#: Minority classes targeted by the balancing strategies (bus, construction,
#: cyclist, pedestrian).
DEFAULT_MINORITY_CLASS_IDS: frozenset[int] = frozenset({0, 1, 2, 3})

#: Majority class (vehicle) excluded from augmentation/oversampling.
DEFAULT_MAJORITY_CLASS_IDS: frozenset[int] = frozenset({4})

#: Name of the dataset root directory (downloaded from Roboflow at runtime).
DATASET_DIRNAME: str = "tesiComputerVisionDatasetV1-1"


@dataclass(frozen=True)
class DatasetPaths:
    """Resolved image/label directories for the train, valid and test splits.

    Attributes:
        root: Dataset root directory.
        train_images: Training images directory.
        train_labels: Training labels directory.
        valid_images: Validation images directory.
        valid_labels: Validation labels directory.
        test_images: Test images directory.
        test_labels: Test labels directory.
    """

    root: Path
    train_images: Path
    train_labels: Path
    valid_images: Path
    valid_labels: Path
    test_images: Path
    test_labels: Path

    @classmethod
    def from_root(cls, root: Path | str = DATASET_DIRNAME) -> DatasetPaths:
        """Build the standard dataset layout from a root directory.

        Args:
            root: Dataset root directory. Defaults to :data:`DATASET_DIRNAME`
                resolved relative to the current working directory.

        Returns:
            A :class:`DatasetPaths` with every split directory resolved.
        """
        root_path = Path(root)
        return cls(
            root=root_path,
            train_images=root_path / "train" / "images",
            train_labels=root_path / "train" / "labels",
            valid_images=root_path / "valid" / "images",
            valid_labels=root_path / "valid" / "labels",
            test_images=root_path / "test" / "images",
            test_labels=root_path / "test" / "labels",
        )

    def as_dict(self) -> dict[str, Path]:
        """Return the split directories keyed by a descriptive name.

        Returns:
            Mapping of ``"split/kind"`` to its directory path, suitable for
            :func:`urban_detection.class_counts.validate_dataset_paths`.
        """
        return {
            "train/images": self.train_images,
            "train/labels": self.train_labels,
            "valid/images": self.valid_images,
            "valid/labels": self.valid_labels,
            "test/images": self.test_images,
            "test/labels": self.test_labels,
        }
