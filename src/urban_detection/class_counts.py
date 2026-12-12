"""Per-image class frequency counting and dataset-path validation."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

logger = logging.getLogger(__name__)


def count_class_frequency(
    labels_dir: Path | str,
    class_id_to_name: Mapping[int, str],
) -> dict[str, int]:
    """Count how many images (label files) contain each class.

    Each class is counted at most once per label file, so the result measures
    the number of *images* in which a class appears, not the total number of
    instances.

    Args:
        labels_dir: Directory containing YOLO ``.txt`` label files.
        class_id_to_name: Mapping from class id to class name.

    Returns:
        A dictionary mapping every class name to its image count. Classes that
        never appear are reported with a count of ``0``.
    """
    counts: dict[str, int] = {name: 0 for name in class_id_to_name.values()}

    for label_file in Path(labels_dir).glob("*.txt"):
        found: set[int] = set()
        try:
            with open(label_file, encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    class_id = int(float(line.split()[0]))
                    class_name = class_id_to_name[class_id]
                    if class_id not in found:
                        found.add(class_id)
                        counts[class_name] += 1
        except KeyError:
            logger.warning("Unknown class id in %s; skipping that line", label_file)
        except (OSError, ValueError):
            logger.warning("Could not read label file %s", label_file, exc_info=True)

    return counts


def combine_frequencies(*frequencies: Mapping[str, int]) -> dict[str, int]:
    """Sum several class-frequency dictionaries into one.

    Args:
        *frequencies: Frequency mappings (e.g. per split) to add together.

    Returns:
        A dictionary with the element-wise sum of all inputs.
    """
    total: Counter[str] = Counter()
    for frequency in frequencies:
        total.update(frequency)
    return dict(total)


def validate_dataset_paths(paths: Mapping[str, Path]) -> None:
    """Validate that each dataset path is a directory, creating it if missing.

    Args:
        paths: Mapping of descriptive name to directory path.

    Raises:
        NotADirectoryError: If a path exists but is not a directory.
    """
    for name, path in paths.items():
        if path.exists() and not path.is_dir():
            raise NotADirectoryError(f"'{name}' exists but is not a directory: {path}")
        if path.is_dir():
            logger.info("%s exists", path)
        else:
            path.mkdir(parents=True, exist_ok=True)
            logger.info("%s created", path)
