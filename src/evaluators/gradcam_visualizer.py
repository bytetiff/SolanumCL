
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Optional, List, Tuple, Dict
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2
from tqdm import tqdm

from ..utils.gradcam import GradCAM


class GradCAMVisualizer:

    def __init__(
        self,
        model: nn.Module,
        device: str = "xpu",
        target_layer: Optional[nn.Module] = None
    ):
        self.model = model.to(device)
        self.device = torch.device(device)
        self.gradcam = GradCAM(self.model, target_layer)

    def visualize_sample(
        self,
        image: torch.Tensor,
        original_image: np.ndarray,
        true_label: int,
        class_names: List[str],
        save_path: Optional[Path] = None,
        alpha: float = 0.4
    ) -> np.ndarray:
        image = image.unsqueeze(0).to(self.device)

        with torch.enable_grad():
            cam = self.gradcam.generate_cam(image, target_class=true_label)

        with torch.no_grad():
            output = self.model(image)
            pred_class = output.argmax(dim=1).item()
            confidence = torch.softmax(output, dim=1)[0, pred_class].item()

        h, w = original_image.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))

        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        superimposed = heatmap * alpha + original_image * (1 - alpha)
        superimposed = np.uint8(superimposed)

        if save_path or save_path is False:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            axes[0].imshow(original_image.astype(np.uint8))
            axes[0].set_title(f'Original\nTrue: {class_names[true_label]}', fontsize=12)
            axes[0].axis('off')

            # Heatmap
            axes[1].imshow(cam_resized, cmap='jet')
            axes[1].set_title(f'Grad-CAM Heatmap', fontsize=12)
            axes[1].axis('off')

            # Superimposed
            is_correct = pred_class == true_label
            color = 'green' if is_correct else 'red'
            axes[2].imshow(superimposed)
            axes[2].set_title(
                f'Predicted: {class_names[pred_class]}\n'
                f'Confidence: {confidence:.5f}',
                fontsize=12,
                color=color
            )
            axes[2].axis('off')

            plt.tight_layout()

            if save_path:
                save_path.parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
            else:
                plt.show()

        return superimposed

    def visualize_batch(
        self,
        data_loader: DataLoader,
        class_names: List[str],
        save_dir: Path,
        num_samples: int = 16,
        dataset_name: str = "samples"
    ):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        self.model.eval()
        samples_saved = 0

        print(f"\n{'='*60}")
        print(f"GRAD-CAM ВИЗУАЛИЗАЦИЯ: {dataset_name.upper()}")
        print(f"{'='*60}\n")

        for images, labels in tqdm(data_loader, desc="Generating Grad-CAM"):
            for i in range(images.size(0)):
                if samples_saved >= num_samples:
                    break

                # ImageNet mean/std
                mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

                img_tensor = images[i]
                img_denorm = img_tensor * std + mean
                img_denorm = torch.clamp(img_denorm, 0, 1)

                original_img = img_denorm.permute(1, 2, 0).cpu().numpy()
                original_img = (original_img * 255).astype(np.uint8)

                save_path = save_dir / f"{dataset_name}_sample_{samples_saved:03d}.png"
                self.visualize_sample(
                    image=img_tensor,
                    original_image=original_img,
                    true_label=labels[i].item(),
                    class_names=class_names,
                    save_path=save_path
                )

                samples_saved += 1

            if samples_saved >= num_samples:
                break

        print(f"[OK] Сохранено {samples_saved} Grad-CAM визуализаций: {save_dir}\n")

    def compare_stages(
        self,
        model_checkpoints: Dict[str, Path],
        data_loader: DataLoader,
        class_names: List[str],
        save_dir: Path,
        num_samples: int = 8
    ):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"СРАВНЕНИЕ GRAD-CAM МЕЖДУ ЭТАПАМИ")
        print(f"{'='*60}\n")

        samples = []
        for images, labels in data_loader:
            for i in range(images.size(0)):
                if len(samples) >= num_samples:
                    break

                mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

                img_tensor = images[i]
                img_denorm = img_tensor * std + mean
                img_denorm = torch.clamp(img_denorm, 0, 1)
                original_img = img_denorm.permute(1, 2, 0).cpu().numpy()
                original_img = (original_img * 255).astype(np.uint8)

                samples.append({
                    'tensor': img_tensor,
                    'original': original_img,
                    'label': labels[i].item()
                })

            if len(samples) >= num_samples:
                break

        for sample_idx, sample in enumerate(tqdm(samples, desc="Comparing stages")):
            fig, axes = plt.subplots(
                len(model_checkpoints),
                3,
                figsize=(15, 5 * len(model_checkpoints))
            )

            if len(model_checkpoints) == 1:
                axes = axes.reshape(1, -1)

            for stage_idx, (stage_name, checkpoint_path) in enumerate(model_checkpoints.items()):
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model.eval()

                image = sample['tensor'].unsqueeze(0).to(self.device)
                true_label = sample['label']

                with torch.enable_grad():
                    cam = self.gradcam.generate_cam(image, target_class=true_label)

                with torch.no_grad():
                    output = self.model(image)
                    pred_class = output.argmax(dim=1).item()
                    confidence = torch.softmax(output, dim=1)[0, pred_class].item()

                h, w = sample['original'].shape[:2]
                cam_resized = cv2.resize(cam, (w, h))
                heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
                heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
                superimposed = heatmap * 0.4 + sample['original'] * 0.6
                superimposed = np.uint8(superimposed)

                axes[stage_idx, 0].imshow(sample['original'])
                if stage_idx == 0:
                    axes[stage_idx, 0].set_title(
                        f'Original\nTrue: {class_names[true_label]}',
                        fontsize=10
                    )
                axes[stage_idx, 0].axis('off')
                axes[stage_idx, 0].set_ylabel(stage_name, fontsize=12, weight='bold')

                # Heatmap
                axes[stage_idx, 1].imshow(cam_resized, cmap='jet')
                if stage_idx == 0:
                    axes[stage_idx, 1].set_title('Grad-CAM Heatmap', fontsize=10)
                axes[stage_idx, 1].axis('off')

                # Superimposed
                is_correct = pred_class == true_label
                color = 'green' if is_correct else 'red'
                axes[stage_idx, 2].imshow(superimposed)
                if stage_idx == 0:
                    title_base = 'Prediction'
                else:
                    title_base = 'Prediction'
                axes[stage_idx, 2].set_title(
                    f'{title_base}\n{class_names[pred_class]} ({confidence:.5f})',
                    fontsize=10,
                    color=color
                )
                axes[stage_idx, 2].axis('off')

            plt.tight_layout()
            save_path = save_dir / f"stage_comparison_sample_{sample_idx:03d}.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()

            print(f"[OK] Saved comparison: {save_path}")

        print(f"\n[OK] Все сравнения сохранены: {save_dir}\n")
