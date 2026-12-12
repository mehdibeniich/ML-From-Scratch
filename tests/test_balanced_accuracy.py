import unittest

from ml_from_scratch import balanced_accuracy_score


class TestBalancedAccuracyScore(unittest.TestCase):
    def test_gives_each_observed_class_equal_weight(self):
        score = balanced_accuracy_score([0, 0, 0, 1], [0, 0, 0, 0])
        self.assertEqual(score, 0.5)

    def test_supports_string_labels(self):
        score = balanced_accuracy_score(
            ["cat", "cat", "cat", "dog"], ["cat", "cat", "dog", "dog"]
        )
        self.assertAlmostEqual(score, 5 / 6)

    def test_explicit_labels_include_absent_class(self):
        score = balanced_accuracy_score(
            [0, 0, 1, 1], [0, 0, 1, 1], labels=[0, 1, 2]
        )
        self.assertAlmostEqual(score, 2 / 3)

    def test_zero_division_is_configurable(self):
        self.assertEqual(
            balanced_accuracy_score(
                [0, 0, 1], [0, 0, 0], labels=[0, 1, 2], zero_division=1
            ),
            2 / 3,
        )

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            balanced_accuracy_score([], [])
        with self.assertRaises(ValueError):
            balanced_accuracy_score([0, 1], [0])
        with self.assertRaises(ValueError):
            balanced_accuracy_score([0, 1], [0, 1], zero_division=0.5)


if __name__ == "__main__":
    unittest.main()
