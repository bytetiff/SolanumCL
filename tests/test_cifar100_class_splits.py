import unittest

from src.data.cifar100_cil import (
    make_cifar100_class_splits,
    make_cifar100_dense_label_map,
)


def flatten(splits):
    return [class_id for split in splits for class_id in split]


class Cifar100ClassSplitsTest(unittest.TestCase):
    def assert_covers_all_classes_once(self, splits, total_classes=100):
        labels = flatten(splits)
        self.assertEqual(len(labels), total_classes)
        self.assertEqual(sorted(labels), list(range(total_classes)))

    def test_sequential_splits_use_all_classes(self):
        cases = [(10, 10), (5, 20), (20, 5)]
        for n_tasks, classes_per_task in cases:
            with self.subTest(n_tasks=n_tasks):
                splits = make_cifar100_class_splits(n_tasks=n_tasks)
                self.assertEqual(len(splits), n_tasks)
                self.assertTrue(all(len(split) == classes_per_task for split in splits))
                self.assert_covers_all_classes_once(splits)

    def test_sequential_order_is_stable(self):
        splits = make_cifar100_class_splits(n_tasks=10)
        self.assertEqual(splits[0], list(range(10)))
        self.assertEqual(splits[-1], list(range(90, 100)))

    def test_shuffled_order_is_seeded_and_covers_all_classes(self):
        first = make_cifar100_class_splits(
            n_tasks=10,
            class_order='shuffled',
            class_order_seed=7,
        )
        second = make_cifar100_class_splits(
            n_tasks=10,
            class_order='shuffled',
            class_order_seed=7,
        )
        other = make_cifar100_class_splits(
            n_tasks=10,
            class_order='shuffled',
            class_order_seed=8,
        )

        self.assertEqual(first, second)
        self.assertNotEqual(first, other)
        self.assert_covers_all_classes_once(first)
        self.assertNotEqual(first[0], list(range(10)))

    def test_dense_label_map_follows_task_order(self):
        splits = [[82, 3], [10, 7]]
        label_map = make_cifar100_dense_label_map(splits)
        self.assertEqual(label_map, {82: 0, 3: 1, 10: 2, 7: 3})

    def test_invalid_splits_raise_value_error(self):
        for n_tasks in (0, -1, 6):
            with self.subTest(n_tasks=n_tasks):
                with self.assertRaises(ValueError):
                    make_cifar100_class_splits(n_tasks=n_tasks)

    def test_invalid_order_raises_value_error(self):
        with self.assertRaises(ValueError):
            make_cifar100_class_splits(n_tasks=10, class_order='randomish')


if __name__ == '__main__':
    unittest.main()
