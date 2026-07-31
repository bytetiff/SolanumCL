from pathlib import Path
import sys
import unittest

import torch
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.trainers.fecam_cifar100_trainer import _extract_features_c100
from src.trainers.sgfr_cifar100_trainer import (
    _adaptive_head_alignment_lr,
    _adaptive_head_alignment_steps,
    _evaluate_head_features_for_gap,
    _validate_head_alignment_gap_source,
    make_sgfr_cifar100_protocol,
)
from src.protocol_fingerprint import fingerprint_config


class DummyFeatureModel(torch.nn.Module):
    def eval(self):
        return self

    def extract_features(self, imgs):
        return imgs.flatten(1)


class DummyHeadModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.classifier = torch.nn.Linear(2, 3)
        with torch.no_grad():
            self.model.classifier.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.0],
                        [0.0, 1.0],
                        [2.0, 0.0],
                    ]
                )
            )
            self.model.classifier.bias.zero_()


class Cifar100BackboneProtocolTest(unittest.TestCase):
    def test_adaptive_head_alignment_step_gate(self):
        steps, scale = _adaptive_head_alignment_steps(
            gap=5.0,
            gap_low=10.0,
            gap_high=35.0,
            max_steps=100,
        )
        self.assertEqual(steps, 0)
        self.assertEqual(scale, 0.0)

        steps, scale = _adaptive_head_alignment_steps(
            gap=35.0,
            gap_low=10.0,
            gap_high=35.0,
            max_steps=100,
        )
        self.assertEqual(steps, 100)
        self.assertEqual(scale, 1.0)

        steps, scale = _adaptive_head_alignment_steps(
            gap=22.5,
            gap_low=10.0,
            gap_high=35.0,
            max_steps=100,
        )
        self.assertEqual(steps, 50)
        self.assertAlmostEqual(scale, 0.5)

        steps, scale = _adaptive_head_alignment_steps(
            gap=22.6,
            gap_low=10.0,
            gap_high=35.0,
            max_steps=100,
        )
        self.assertEqual(steps, 51)
        self.assertAlmostEqual(scale, 0.504)

    def test_adaptive_head_alignment_rejects_invalid_gap_range(self):
        with self.assertRaises(ValueError):
            _adaptive_head_alignment_steps(
                gap=20.0,
                gap_low=35.0,
                gap_high=10.0,
                max_steps=100,
            )

    def test_adaptive_head_alignment_lr_gate(self):
        lr = _adaptive_head_alignment_lr(scale=0.0, lr_low=1e-4, lr_high=3e-4)
        self.assertAlmostEqual(lr, 1e-4)

        lr = _adaptive_head_alignment_lr(scale=0.5, lr_low=1e-4, lr_high=3e-4)
        self.assertAlmostEqual(lr, 2e-4)

        lr = _adaptive_head_alignment_lr(scale=1.0, lr_low=1e-4, lr_high=3e-4)
        self.assertAlmostEqual(lr, 3e-4)

    def test_adaptive_head_alignment_lr_rejects_invalid_range(self):
        with self.assertRaises(ValueError):
            _adaptive_head_alignment_lr(scale=0.5, lr_low=3e-4, lr_high=1e-4)
        with self.assertRaises(ValueError):
            _adaptive_head_alignment_lr(scale=0.5, lr_low=0.0, lr_high=1e-4)

    def test_head_alignment_gap_source_validation(self):
        self.assertEqual(_validate_head_alignment_gap_source("test"), "test")
        self.assertEqual(_validate_head_alignment_gap_source("train"), "train")
        with self.assertRaises(ValueError):
            _validate_head_alignment_gap_source("validation")

    def test_train_feature_gap_evaluator_uses_masked_seen_classes(self):
        model = DummyHeadModel()
        features = torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        )
        labels = torch.tensor([0, 1], dtype=torch.long)

        strict_acc, masked_acc = _evaluate_head_features_for_gap(
            model=model,
            features=features,
            labels=labels,
            allowed_class_ids=[0, 1],
            device="cpu",
            batch_size=2,
        )

        self.assertEqual(strict_acc, 50.0)
        self.assertEqual(masked_acc, 100.0)

    def test_adaptive_head_alignment_protocol_records_mode(self):
        protocol = make_sgfr_cifar100_protocol(
            budget=50,
            n_epochs=20,
            batch_size=64,
            lr=3e-4,
            replay_ratio=0.3,
            lambda_replay=2.0,
            k_star=5,
            strategy="spectral_weighted",
            device="cpu",
            n_tasks=10,
            backbone="convnext_tiny",
            replay_loss_scope="old",
            new_loss_scope="task",
            calibrate_diagonal=True,
            calibration_steps=200,
            calibration_lr=3e-4,
            adaptive_head_alignment=True,
            head_alignment_steps=100,
            head_alignment_gap_source="train",
            head_alignment_gap_low=10.0,
            head_alignment_gap_high=35.0,
        )

        self.assertTrue(protocol["post_task_head_alignment"])
        self.assertTrue(protocol["adaptive_head_alignment"])
        self.assertEqual(protocol["head_alignment_mode"], "adaptive_gap")
        self.assertEqual(protocol["head_alignment_steps"], 100)
        self.assertEqual(protocol["head_alignment_gap_source"], "train")
        self.assertEqual(protocol["head_alignment_gap_low"], 10.0)
        self.assertEqual(protocol["head_alignment_gap_high"], 35.0)

    def test_adaptive_head_alignment_lr_protocol_records_mode(self):
        protocol = make_sgfr_cifar100_protocol(
            budget=50,
            n_epochs=20,
            batch_size=64,
            lr=3e-4,
            replay_ratio=0.3,
            lambda_replay=2.0,
            k_star=5,
            strategy="spectral_weighted",
            device="cpu",
            n_tasks=10,
            backbone="convnext_tiny",
            replay_loss_scope="old",
            new_loss_scope="task",
            calibrate_diagonal=True,
            calibration_steps=200,
            calibration_lr=3e-4,
            adaptive_head_alignment=True,
            head_alignment_steps=100,
            head_alignment_lr=3e-4,
            adaptive_head_alignment_lr=True,
            head_alignment_lr_low=1e-4,
            head_alignment_lr_high=3e-4,
            head_alignment_gap_low=10.0,
            head_alignment_gap_high=35.0,
        )

        self.assertEqual(protocol["head_alignment_mode"], "adaptive_gap_lr")
        self.assertTrue(protocol["adaptive_head_alignment_lr"])
        self.assertEqual(protocol["head_alignment_lr_low"], 1e-4)
        self.assertEqual(protocol["head_alignment_lr_high"], 3e-4)

    def test_head_alignment_gap_source_changes_protocol_fingerprint(self):
        base_kwargs = dict(
            budget=50,
            n_epochs=20,
            batch_size=64,
            lr=3e-4,
            replay_ratio=0.3,
            lambda_replay=2.0,
            k_star=5,
            strategy="spectral_weighted",
            device="cpu",
            n_tasks=10,
            backbone="convnext_tiny",
            replay_loss_scope="old",
            new_loss_scope="task",
            calibrate_diagonal=True,
            calibration_steps=200,
            calibration_lr=3e-4,
            adaptive_head_alignment=True,
            head_alignment_steps=100,
            head_alignment_gap_low=10.0,
            head_alignment_gap_high=35.0,
        )
        test_source = make_sgfr_cifar100_protocol(
            **base_kwargs,
            head_alignment_gap_source="test",
        )
        train_source = make_sgfr_cifar100_protocol(
            **base_kwargs,
            head_alignment_gap_source="train",
        )

        self.assertNotEqual(
            fingerprint_config(test_source),
            fingerprint_config(train_source),
        )

    def test_adaptive_head_alignment_lr_requires_adaptive_steps(self):
        with self.assertRaises(ValueError):
            make_sgfr_cifar100_protocol(
                budget=50,
                n_epochs=20,
                batch_size=64,
                lr=3e-4,
                replay_ratio=0.3,
                lambda_replay=2.0,
                k_star=5,
                strategy="spectral_weighted",
                device="cpu",
                n_tasks=10,
                backbone="convnext_tiny",
                replay_loss_scope="old",
                new_loss_scope="task",
                calibrate_diagonal=True,
                calibration_steps=200,
                calibration_lr=3e-4,
                adaptive_head_alignment_lr=True,
                head_alignment_lr_low=1e-4,
                head_alignment_lr_high=3e-4,
            )

    def test_adaptive_and_fixed_head_alignment_protocols_do_not_match(self):
        base_kwargs = dict(
            budget=50,
            n_epochs=20,
            batch_size=64,
            lr=3e-4,
            replay_ratio=0.3,
            lambda_replay=2.0,
            k_star=5,
            strategy="spectral_weighted",
            device="cpu",
            n_tasks=10,
            backbone="convnext_tiny",
            replay_loss_scope="old",
            new_loss_scope="task",
            calibrate_diagonal=True,
            calibration_steps=200,
            calibration_lr=3e-4,
            post_task_head_alignment=True,
            head_alignment_steps=100,
        )
        fixed = make_sgfr_cifar100_protocol(**base_kwargs)
        adaptive = make_sgfr_cifar100_protocol(
            **base_kwargs,
            adaptive_head_alignment=True,
            head_alignment_gap_low=10.0,
            head_alignment_gap_high=35.0,
        )

        self.assertNotEqual(fixed["head_alignment_mode"], adaptive["head_alignment_mode"])
        self.assertNotEqual(fingerprint_config(fixed), fingerprint_config(adaptive))

    def test_resnet18_protocol_records_feature_dim(self):
        protocol = make_sgfr_cifar100_protocol(
            budget=50,
            n_epochs=20,
            batch_size=64,
            lr=3e-4,
            replay_ratio=0.3,
            lambda_replay=2.0,
            k_star=5,
            strategy="spectral_weighted",
            device="cpu",
            n_tasks=10,
            backbone="resnet18",
            replay_loss_scope="old",
            new_loss_scope="task",
            calibrate_diagonal=True,
            calibration_steps=200,
            calibration_lr=3e-4,
        )

        self.assertEqual(protocol["backbone"], "resnet18")
        self.assertEqual(protocol["feature_dim"], 512)
        self.assertEqual(protocol["pretraining"], "imagenet1k")

    def test_comparable_backbones_record_expected_feature_dims(self):
        expected = {
            "resnet34": 512,
            "resnet50": 2048,
            "swin_t": 768,
        }
        for backbone, feature_dim in expected.items():
            with self.subTest(backbone=backbone):
                protocol = make_sgfr_cifar100_protocol(
                    budget=50,
                    n_epochs=20,
                    batch_size=64,
                    lr=3e-4,
                    replay_ratio=0.3,
                    lambda_replay=2.0,
                    k_star=5,
                    strategy="spectral_weighted",
                    device="cpu",
                    n_tasks=10,
                    backbone=backbone,
                    replay_loss_scope="old",
                    new_loss_scope="task",
                    calibrate_diagonal=True,
                    calibration_steps=200,
                    calibration_lr=3e-4,
                )

                self.assertEqual(protocol["backbone"], backbone)
                self.assertEqual(protocol["feature_dim"], feature_dim)

    def test_feature_extractor_uses_generic_extract_features_interface(self):
        imgs = torch.arange(2 * 3 * 2 * 2, dtype=torch.float32).view(2, 3, 2, 2)
        labels = torch.tensor([0, 1], dtype=torch.long)
        dataset = TensorDataset(imgs, labels)

        feats, lbls = _extract_features_c100(
            DummyFeatureModel(),
            dataset,
            device="cpu",
            batch_size=2,
        )

        self.assertEqual(tuple(feats.shape), (2, 12))
        self.assertTrue(torch.equal(lbls, labels))


if __name__ == "__main__":
    unittest.main()
