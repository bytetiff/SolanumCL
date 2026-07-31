import unittest

from src.protocol_fingerprint import fingerprint_config
from src.trainers.derpp_cifar100_trainer import make_derpp_cifar100_protocol
from src.trainers.er_trainer import make_er_cifar100_protocol


class ERProtocolTests(unittest.TestCase):

    def test_er_protocol_marks_plain_experience_replay(self):
        protocol = make_er_cifar100_protocol(
            n_tasks=10,
            buffer_size=5000,
            n_epochs=30,
            batch_size=64,
            lr=3e-4,
            device="cpu",
        )

        self.assertEqual(protocol["method"], "er_cifar100")
        self.assertEqual(protocol["alpha"], 0.0)
        self.assertEqual(protocol["beta"], 1.0)
        self.assertEqual(protocol["distillation"], "none")
        self.assertFalse(protocol["dark_experience_replay"])
        self.assertEqual(
            protocol["training_objective"],
            "masked_ce_new_task_plus_replay_ce_old_classes",
        )

    def test_er_and_derpp_protocols_do_not_share_fingerprint(self):
        er_protocol = make_er_cifar100_protocol(
            n_tasks=10,
            buffer_size=5000,
            n_epochs=30,
            batch_size=64,
            lr=3e-4,
            device="cpu",
        )
        derpp_protocol = make_derpp_cifar100_protocol(
            n_tasks=10,
            buffer_size=5000,
            n_epochs=30,
            batch_size=64,
            lr=3e-4,
            alpha=0.5,
            beta=0.5,
            device="cpu",
        )

        self.assertNotEqual(
            fingerprint_config(er_protocol),
            fingerprint_config(derpp_protocol),
        )

    def test_er_protocol_keeps_apha_settings_when_enabled(self):
        protocol = make_er_cifar100_protocol(
            n_tasks=10,
            buffer_size=5000,
            n_epochs=30,
            batch_size=64,
            lr=3e-4,
            device="cpu",
            adaptive_head_alignment=True,
            head_alignment_steps=100,
            head_alignment_gap_low=10.0,
            head_alignment_gap_high=35.0,
        )

        self.assertTrue(protocol["post_task_head_alignment"])
        self.assertTrue(protocol["adaptive_head_alignment"])
        self.assertEqual(protocol["head_alignment_mode"], "adaptive_gap_train")
        self.assertEqual(protocol["head_alignment_steps"], 100)

    def test_er_protocol_records_weight_alignment_when_enabled(self):
        protocol = make_er_cifar100_protocol(
            n_tasks=10,
            buffer_size=5000,
            n_epochs=30,
            batch_size=64,
            lr=3e-4,
            device="cpu",
            weight_alignment=True,
        )

        self.assertTrue(protocol["weight_alignment"])
        self.assertEqual(protocol["weight_alignment_method"], "cvpr2020_mean_weight_norm")
        self.assertEqual(protocol["weight_alignment_scope"], "new_class_weights_only")
        self.assertEqual(protocol["weight_alignment_bias"], "unchanged")

    def test_weight_alignment_changes_protocol_fingerprint(self):
        plain = make_er_cifar100_protocol(
            n_tasks=10,
            buffer_size=5000,
            n_epochs=30,
            batch_size=64,
            lr=3e-4,
            device="cpu",
        )
        wa = make_er_cifar100_protocol(
            n_tasks=10,
            buffer_size=5000,
            n_epochs=30,
            batch_size=64,
            lr=3e-4,
            device="cpu",
            weight_alignment=True,
        )

        self.assertNotEqual(fingerprint_config(plain), fingerprint_config(wa))

    def test_er_protocol_records_bias_correction_when_enabled(self):
        protocol = make_er_cifar100_protocol(
            n_tasks=10,
            buffer_size=5000,
            n_epochs=30,
            batch_size=64,
            lr=3e-4,
            device="cpu",
            bias_correction=True,
            bic_val_ratio=0.1,
            bic_epochs=200,
            bic_lr=0.01,
            bic_batch_size=128,
        )

        self.assertTrue(protocol["bias_correction"])
        self.assertEqual(protocol["bias_correction_method"], "cvpr2019_bic")
        self.assertEqual(protocol["bic_val_capacity"], 500)
        self.assertEqual(protocol["replay_capacity_effective"], 4500)
        self.assertEqual(protocol["bic_epochs"], 200)

    def test_bias_correction_changes_protocol_fingerprint(self):
        plain = make_er_cifar100_protocol(
            n_tasks=10,
            buffer_size=5000,
            n_epochs=30,
            batch_size=64,
            lr=3e-4,
            device="cpu",
        )
        bic = make_er_cifar100_protocol(
            n_tasks=10,
            buffer_size=5000,
            n_epochs=30,
            batch_size=64,
            lr=3e-4,
            device="cpu",
            bias_correction=True,
        )

        self.assertNotEqual(fingerprint_config(plain), fingerprint_config(bic))

    def test_bias_correction_rejects_weight_alignment(self):
        with self.assertRaises(ValueError):
            make_derpp_cifar100_protocol(
                n_tasks=10,
                buffer_size=5000,
                n_epochs=30,
                batch_size=64,
                lr=3e-4,
                alpha=0.5,
                beta=0.5,
                device="cpu",
                weight_alignment=True,
                bias_correction=True,
            )


if __name__ == "__main__":
    unittest.main()
