"""Tests for class-frequency counting and dataset-path validation."""

import pytest

from urban_detection import (
    CLASS_ID_TO_NAME,
    combine_frequencies,
    count_class_frequency,
    validate_dataset_paths,
)


def _write(path, text):
    path.write_text(text, encoding="utf-8")


def test_counts_images_not_instances(tmp_path):
    # A class is counted once per file even if it appears multiple times.
    _write(tmp_path / "img1.txt", "0 0 0 0 0\n0 0 0 0 0\n4 0 0 0 0\n")
    _write(tmp_path / "img2.txt", "2 0 0 0 0\n")

    counts = count_class_frequency(tmp_path, CLASS_ID_TO_NAME)

    assert counts == {
        "bus": 1,  # id 0, present in img1 only (once)
        "construction": 0,
        "cyclist": 1,  # id 2, img2
        "pedestrian": 0,
        "vehicle": 1,  # id 4, img1
    }


def test_absent_classes_report_zero(tmp_path):
    _write(tmp_path / "img.txt", "3 0 0 0 0\n")

    counts = count_class_frequency(tmp_path, CLASS_ID_TO_NAME)

    assert counts["pedestrian"] == 1
    assert counts["bus"] == 0
    assert set(counts) == set(CLASS_ID_TO_NAME.values())


def test_empty_directory_all_zero(tmp_path):
    counts = count_class_frequency(tmp_path, CLASS_ID_TO_NAME)
    assert all(value == 0 for value in counts.values())


def test_unknown_class_id_does_not_crash(tmp_path):
    _write(tmp_path / "bad.txt", "9 0 0 0 0\n")
    _write(tmp_path / "ok.txt", "1 0 0 0 0\n")

    counts = count_class_frequency(tmp_path, CLASS_ID_TO_NAME)

    # The unknown id is skipped; the valid file is still counted.
    assert counts["construction"] == 1


def test_malformed_numeric_line_does_not_crash(tmp_path):
    # A non-numeric class token is tolerated (logged) and the file is skipped.
    _write(tmp_path / "bad.txt", "abc 0 0 0 0\n")

    counts = count_class_frequency(tmp_path, CLASS_ID_TO_NAME)

    assert all(value == 0 for value in counts.values())


def test_combine_frequencies_sums():
    a = {"bus": 1, "vehicle": 2}
    b = {"bus": 3, "cyclist": 1}

    assert combine_frequencies(a, b) == {"bus": 4, "vehicle": 2, "cyclist": 1}


def test_validate_creates_missing_directories(tmp_path):
    target = tmp_path / "train" / "images"
    assert not target.exists()

    validate_dataset_paths({"train/images": target})

    assert target.is_dir()


def test_validate_raises_when_path_is_file(tmp_path):
    a_file = tmp_path / "a_file"
    a_file.write_text("not a dir", encoding="utf-8")

    with pytest.raises(NotADirectoryError):
        validate_dataset_paths({"bad": a_file})
