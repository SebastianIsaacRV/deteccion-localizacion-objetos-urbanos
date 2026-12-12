"""Tests for YOLO label file I/O."""

import pytest

from urban_detection import (
    get_class_ids_from_label,
    load_yolo_labels,
    save_yolo_labels,
)


def test_load_parses_boxes_and_class_ids(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("0 0.5 0.5 0.2 0.2\n4 0.1 0.1 0.3 0.3\n", encoding="utf-8")

    boxes, class_ids = load_yolo_labels(label)

    assert class_ids == [0, 4]
    assert boxes == [[0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.3, 0.3]]


def test_load_skips_blank_lines(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("\n2 0.5 0.5 0.1 0.1\n\n", encoding="utf-8")

    boxes, class_ids = load_yolo_labels(label)

    assert class_ids == [2]
    assert boxes == [[0.5, 0.5, 0.1, 0.1]]


def test_load_raises_on_malformed_line(tmp_path):
    label = tmp_path / "bad.txt"
    label.write_text("0 0.5 0.5\n", encoding="utf-8")  # only 3 values

    with pytest.raises(ValueError):
        load_yolo_labels(label)


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_yolo_labels(tmp_path / "missing.txt")


def test_save_then_load_roundtrip(tmp_path):
    label = tmp_path / "out.txt"
    boxes = [[0.5, 0.5, 0.2, 0.2], [0.25, 0.25, 0.1, 0.1]]
    class_ids = [1, 3]

    save_yolo_labels(label, boxes, class_ids)
    loaded_boxes, loaded_ids = load_yolo_labels(label)

    assert loaded_ids == class_ids
    assert loaded_boxes == boxes


def test_save_writes_expected_format(tmp_path):
    label = tmp_path / "out.txt"
    save_yolo_labels(label, [[0.5, 0.5, 0.2, 0.2]], [2])

    assert label.read_text(encoding="utf-8") == "2 0.5 0.5 0.2 0.2\n"


def test_get_class_ids_returns_distinct(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("1 0 0 0 0\n1 0 0 0 0\n3 0 0 0 0\n", encoding="utf-8")

    assert get_class_ids_from_label(label) == {1, 3}


def test_get_class_ids_missing_file_returns_empty(tmp_path):
    assert get_class_ids_from_label(tmp_path / "nope.txt") == set()


def test_get_class_ids_skips_blank_lines(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("\n0 0 0 0 0\n\n4 0 0 0 0\n", encoding="utf-8")

    assert get_class_ids_from_label(label) == {0, 4}
