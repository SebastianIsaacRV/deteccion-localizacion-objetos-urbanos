"""Tests for the configuration helpers."""

from pathlib import Path

from urban_detection import (
    CLASS_ID_TO_NAME,
    CLASS_NAMES,
    NAME_TO_CLASS_ID,
    DatasetPaths,
)


def test_class_mappings_are_consistent():
    assert tuple(CLASS_ID_TO_NAME.values()) == CLASS_NAMES
    assert CLASS_ID_TO_NAME == {
        0: "bus",
        1: "construction",
        2: "cyclist",
        3: "pedestrian",
        4: "vehicle",
    }
    for class_id, name in CLASS_ID_TO_NAME.items():
        assert NAME_TO_CLASS_ID[name] == class_id


def test_dataset_paths_from_root_builds_expected_layout():
    paths = DatasetPaths.from_root("ds")

    assert paths.train_images == Path("ds/train/images")
    assert paths.train_labels == Path("ds/train/labels")
    assert paths.valid_images == Path("ds/valid/images")
    assert paths.test_labels == Path("ds/test/labels")


def test_dataset_paths_as_dict_keys():
    paths = DatasetPaths.from_root("ds")
    keys = set(paths.as_dict())

    assert keys == {
        "train/images",
        "train/labels",
        "valid/images",
        "valid/labels",
        "test/images",
        "test/labels",
    }
