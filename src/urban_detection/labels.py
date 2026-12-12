"""Reading and writing YOLO-format label files.

A YOLO label file holds one object per line as::

    <class_id> <x_center> <y_center> <width> <height>

with the bounding-box coordinates normalized to ``[0, 1]``. These helpers are
pure (filesystem I/O only) and carry no heavy dependencies.
"""

from __future__ import annotations

from pathlib import Path

#: A single normalized bounding box, ``[x_center, y_center, width, height]``.
BBox = list[float]


def load_yolo_labels(label_path: Path | str) -> tuple[list[BBox], list[int]]:
    """Load bounding boxes and class ids from a YOLO label file.

    Blank lines are ignored. Any non-blank line that does not contain exactly
    five whitespace-separated numbers raises ``ValueError``.

    Args:
        label_path: Path to the ``.txt`` label file.

    Returns:
        A tuple ``(boxes, class_ids)`` where ``boxes`` is a list of
        ``[x, y, w, h]`` float boxes and ``class_ids`` the matching integer
        class ids, in file order.

    Raises:
        FileNotFoundError: If ``label_path`` does not exist.
        ValueError: If a non-blank line is not a valid ``cls x y w h`` row.
    """
    boxes: list[BBox] = []
    class_ids: list[int] = []

    with open(label_path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            cls, x, y, w, h = map(float, line.strip().split())
            class_ids.append(int(cls))
            boxes.append([x, y, w, h])

    return boxes, class_ids


def save_yolo_labels(path: Path | str, boxes: list[BBox], class_ids: list[int]) -> None:
    """Write bounding boxes and class ids to a YOLO label file.

    Args:
        path: Destination ``.txt`` file. It is overwritten if it exists.
        boxes: List of ``[x, y, w, h]`` normalized boxes.
        class_ids: Class id for each box, in the same order as ``boxes``.
    """
    with open(path, "w", encoding="utf-8") as handle:
        for cls, box in zip(class_ids, boxes, strict=False):
            handle.write(f"{cls} {' '.join(map(str, box))}\n")


def get_class_ids_from_label(label_path: Path | str) -> set[int]:
    """Return the distinct class ids present in a YOLO label file.

    Args:
        label_path: Path to the ``.txt`` label file.

    Returns:
        The set of class ids found in the file, or an empty set if the file
        does not exist.
    """
    class_ids: set[int] = set()

    path = Path(label_path)
    if not path.exists():
        return class_ids

    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                class_ids.add(int(float(line.split()[0])))

    return class_ids
