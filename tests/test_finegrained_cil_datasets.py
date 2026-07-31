import unittest

from torch.utils.data import DataLoader

import src.data.finegrained_cil as finegrained_cil
from src.data.finegrained_cil import (
    CUB200_ROOT,
    STANFORD_CARS_ROOT,
    get_cub200_tasks,
    get_stanford_cars_tasks,
    load_cub200_records,
    load_stanford_cars_records,
    make_finegrained_class_splits,
)


HAS_TORCHVISION = finegrained_cil.transforms is not None


def flatten(splits):
    return [class_id for split in splits for class_id in split]


class FineGrainedCILDatasetTest(unittest.TestCase):
    def test_cub200_metadata_and_task_split(self):
        records = load_cub200_records(CUB200_ROOT)
        self.assertEqual(len(records["class_names"]), 200)
        self.assertEqual(records["metadata_image_count"], 11788)
        self.assertEqual(len(records["train_records"]), 5994)
        self.assertEqual(len(records["test_records"]), 5794)

        actual_images = [
            p
            for p in (CUB200_ROOT / "images").rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        metadata_paths = {
            r.path for r in records["train_records"] + records["test_records"]
        }
        extra_images = [p for p in actual_images if p not in metadata_paths]
        self.assertEqual(len(extra_images), 8)
        self.assertTrue(all(p.name.endswith("_rgb.jpg") for p in extra_images))

        splits = make_finegrained_class_splits(
            n_tasks=10,
            total_classes=200,
            dataset_name="cub200",
        )
        self.assertEqual(len(splits), 10)
        self.assertTrue(all(len(split) == 20 for split in splits))
        self.assertEqual(
            sorted(flatten(splits)),
            list(range(200)),
        )

    def test_stanford_cars_official_class_folder_split_and_task_split(self):
        records = load_stanford_cars_records(
            STANFORD_CARS_ROOT,
            split_policy="official_class_folders",
        )
        default_records = load_stanford_cars_records(STANFORD_CARS_ROOT)
        self.assertEqual(records["metadata_image_count"], 16185)
        self.assertEqual(len(records["class_names"]), 196)
        self.assertEqual(records["class_names"][0], "AM General Hummer SUV 2000")
        self.assertEqual(records["split_policy"], "official_class_folders")
        self.assertTrue(records["official_test_labels"])
        self.assertEqual(len(records["train_records"]), 8144)
        self.assertEqual(len(records["test_records"]), 8041)
        self.assertEqual(
            [r.path for r in records["train_records"]],
            [r.path for r in default_records["train_records"]],
        )
        self.assertEqual(
            [r.path for r in records["test_records"]],
            [r.path for r in default_records["test_records"]],
        )

        train_paths = {r.path for r in records["train_records"]}
        test_paths = {r.path for r in records["test_records"]}
        self.assertFalse(train_paths & test_paths)
        self.assertEqual({r.raw_label for r in records["train_records"]}, set(range(196)))
        self.assertEqual({r.raw_label for r in records["test_records"]}, set(range(196)))

        splits = make_finegrained_class_splits(
            n_tasks=14,
            total_classes=196,
            dataset_name="stanford_cars",
        )
        self.assertEqual(len(splits), 14)
        self.assertTrue(all(len(split) == 14 for split in splits))
        self.assertEqual(
            sorted(flatten(splits)),
            list(range(196)),
        )

    def test_stanford_cars_rejects_unequal_ten_task_split(self):
        with self.assertRaises(ValueError):
            make_finegrained_class_splits(
                n_tasks=10,
                total_classes=196,
                dataset_name="stanford_cars",
            )

    def test_class_split_helper_rejects_invalid_equal_split(self):
        with self.assertRaises(ValueError):
            make_finegrained_class_splits(
                n_tasks=6,
                total_classes=200,
                dataset_name="cub200",
            )

    @unittest.skipUnless(HAS_TORCHVISION, "torchvision is required for task DataLoader smoke")
    def test_dataloader_smoke_for_cub200_and_stanford_cars(self):
        cases = [
            get_cub200_tasks(n_tasks=10)[0]["train_ds"],
            get_stanford_cars_tasks(n_tasks=14, split_seed=42)[0]["train_ds"],
        ]
        for dataset in cases:
            loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
            imgs, labels = next(iter(loader))
            self.assertEqual(tuple(imgs.shape), (4, 3, 224, 224))
            self.assertEqual(tuple(labels.shape), (4,))
            self.assertTrue(labels.min().item() >= 0)
            self.assertTrue(labels.max().item() < 200)


if __name__ == "__main__":
    unittest.main()
