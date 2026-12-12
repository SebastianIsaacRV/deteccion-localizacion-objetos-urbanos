"""Tests for the class-balancing decision rules."""

from urban_detection import (
    DEFAULT_MAJORITY_CLASS_IDS,
    DEFAULT_MINORITY_CLASS_IDS,
    is_valid_image,
    should_duplicate,
)

MINORITY = DEFAULT_MINORITY_CLASS_IDS  # {0, 1, 2, 3}
MAJORITY = DEFAULT_MAJORITY_CLASS_IDS  # {4}


class TestIsValidImage:
    def test_only_minority_classes_is_valid(self):
        assert is_valid_image([1, 2, 3], MINORITY, MAJORITY) is True

    def test_contains_majority_is_invalid(self):
        assert is_valid_image([4], MINORITY, MAJORITY) is False

    def test_mix_of_minority_and_majority_is_invalid(self):
        assert is_valid_image([1, 4], MINORITY, MAJORITY) is False

    def test_empty_labels_is_valid(self):
        # Characterization: an image with no labels trivially qualifies.
        assert is_valid_image([], MINORITY, MAJORITY) is True

    def test_accepts_any_iterable(self):
        assert is_valid_image((2, 2, 3), MINORITY, MAJORITY) is True

    def test_class_outside_both_sets_is_invalid(self):
        # id 9 is not a subset of the minority set.
        assert is_valid_image([9], MINORITY, MAJORITY) is False


class TestShouldDuplicate:
    def test_minority_only_should_duplicate(self):
        assert should_duplicate({1, 2}, MINORITY, MAJORITY) is True

    def test_minority_and_majority_should_not_duplicate(self):
        assert should_duplicate({1, 4}, MINORITY, MAJORITY) is False

    def test_majority_only_should_not_duplicate(self):
        assert should_duplicate({4}, MINORITY, MAJORITY) is False

    def test_empty_class_ids_should_not_duplicate(self):
        assert should_duplicate(set(), MINORITY, MAJORITY) is False

    def test_empty_minority_returns_false(self):
        assert should_duplicate({1}, set(), MAJORITY) is False

    def test_empty_majority_returns_false(self):
        assert should_duplicate({1}, MINORITY, set()) is False
