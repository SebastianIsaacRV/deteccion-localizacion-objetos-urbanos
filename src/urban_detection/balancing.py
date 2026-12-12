"""Pure decision rules for the class-balancing strategies.

The dataset is strongly imbalanced (``vehicle`` dominates). Two strategies are
used to rebalance the minority classes:

* **Data augmentation** — only images that contain *exclusively* minority
  classes are augmented (:func:`is_valid_image`).
* **Oversampling** — images that contain at least one minority class and no
  majority class are duplicated (:func:`should_duplicate`).

Both functions are side-effect free so they can be unit-tested in isolation.
"""

from __future__ import annotations

from collections.abc import Iterable


def is_valid_image(
    class_ids: Iterable[int],
    minority_classes: Iterable[int],
    majority_classes: Iterable[int],
) -> bool:
    """Decide whether an image qualifies for data augmentation.

    An image qualifies only when every class it contains is a minority class
    and it contains no majority class. An image with no labels trivially
    satisfies both conditions and is therefore considered valid.

    Args:
        class_ids: Class ids present in the image.
        minority_classes: Class ids treated as minority.
        majority_classes: Class ids treated as majority (dominant).

    Returns:
        ``True`` if the image may be augmented, ``False`` otherwise.
    """
    class_set = set(class_ids)
    minority = set(minority_classes)
    majority = set(majority_classes)

    if not class_set.issubset(minority):
        return False
    if class_set & majority:
        return False
    return True


def should_duplicate(
    class_ids: Iterable[int],
    minority_classes: Iterable[int],
    majority_classes: Iterable[int],
) -> bool:
    """Decide whether an image should be duplicated for oversampling.

    An image is duplicated when it contains at least one minority class and no
    majority class. If either class set is empty the function returns
    ``False``.

    Args:
        class_ids: Class ids present in the image.
        minority_classes: Class ids treated as minority.
        majority_classes: Class ids treated as majority (dominant).

    Returns:
        ``True`` if the image should be duplicated, ``False`` otherwise.
    """
    minority = set(minority_classes)
    majority = set(majority_classes)
    if not minority or not majority:
        return False

    present = set(class_ids)
    has_minority = bool(present & minority)
    has_majority = bool(present & majority)
    return has_minority and not has_majority
