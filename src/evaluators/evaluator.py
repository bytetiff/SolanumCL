
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
from tqdm import tqdm

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


class Evaluator:

    def __init__(
        self,
        model: nn.Module,
        device: str = "xpu",
        class_names: Optional[List[str]] = None
    ):
        self.model = model
        self.device = torch.device(device)
        self.class_names = class_names
        self.num_classes = len(class_names) if class_names else None

    @torch.no_grad()
    def evaluate(
        self,
        data_loader: DataLoader,
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.bfloat16
    ) -> Dict[str, float]:
        self.model.eval()

        all_preds = []
        all_labels = []
        all_probs = []

        pbar = tqdm(data_loader, desc="Evaluating")

        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Forward pass
            if use_amp:
                with torch.autocast(device_type=self.device.type, dtype=amp_dtype):
                    outputs = self.model(images)
            else:
                outputs = self.model(images)

            probs = torch.softmax(outputs, dim=1)
            _, preds = outputs.max(1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().float().numpy())  # BFloat16 -> Float32 -> numpy

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)

        metrics = self._compute_metrics(all_labels, all_preds)

        return metrics

    def _compute_metrics(self, labels: np.ndarray, preds: np.ndarray) -> Dict[str, float]:
        metrics = {
            'accuracy': accuracy_score(labels, preds),
            'precision_macro': precision_score(labels, preds, average='macro', zero_division=0),
            'precision_weighted': precision_score(labels, preds, average='weighted', zero_division=0),
            'recall_macro': recall_score(labels, preds, average='macro', zero_division=0),
            'recall_weighted': recall_score(labels, preds, average='weighted', zero_division=0),
            'f1_macro': f1_score(labels, preds, average='macro', zero_division=0),
            'f1_weighted': f1_score(labels, preds, average='weighted', zero_division=0)
        }

        return metrics

    def get_confusion_matrix(
        self,
        data_loader: DataLoader,
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.bfloat16
    ) -> np.ndarray:
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in tqdm(data_loader, desc="Computing confusion matrix"):
                images = images.to(self.device)

                if use_amp:
                    with torch.autocast(device_type=self.device.type, dtype=amp_dtype):
                        outputs = self.model(images)
                else:
                    outputs = self.model(images)

                _, preds = outputs.max(1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        present_labels = sorted(np.unique(np.concatenate([all_labels, all_preds])).tolist())
        cm = confusion_matrix(all_labels, all_preds, labels=present_labels)
        self._last_cm_labels = present_labels
        return cm

    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        save_path: Optional[Path] = None,
        figsize: tuple = (12, 10)
    ):
        row_sums = cm.sum(axis=1).astype('float')
        row_sums[row_sums == 0] = 1
        cm_normalized = cm.astype('float') / row_sums[:, np.newaxis]

        if self.class_names and hasattr(self, '_last_cm_labels'):
            tick_labels = [self.class_names[i] for i in self._last_cm_labels]
        elif self.class_names:
            tick_labels = self.class_names
        else:
            tick_labels = list(range(len(cm)))

        n = len(tick_labels)
        figsize = (max(12, n * 0.9), max(10, n * 0.8))
        plt.figure(figsize=figsize)

        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt='.2f',
            cmap='Blues',
            xticklabels=tick_labels,
            yticklabels=tick_labels,
            cbar_kws={'label': 'Normalized Count'}
        )

        plt.title('Confusion Matrix (Normalized)', fontsize=16, pad=20)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[OK] Confusion matrix saved: {save_path}")
        else:
            plt.show()

        plt.close()

    def generate_classification_report(
        self,
        data_loader: DataLoader,
        save_path: Optional[Path] = None,
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.bfloat16
    ) -> str:
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in tqdm(data_loader, desc="Generating report"):
                images = images.to(self.device)

                if use_amp:
                    with torch.autocast(device_type=self.device.type, dtype=amp_dtype):
                        outputs = self.model(images)
                else:
                    outputs = self.model(images)

                _, preds = outputs.max(1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        unique_labels = np.unique(np.concatenate([all_labels, all_preds]))

        if self.class_names:
            valid_labels = [i for i in unique_labels if i < len(self.class_names)]
            target_names = [self.class_names[i] for i in valid_labels]
            labels_param = valid_labels
        else:
            target_names = None
            labels_param = None

        report = classification_report(
            all_labels,
            all_preds,
            labels=labels_param,
            target_names=target_names,
            digits=5,
            zero_division=0
        )

        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"[OK] Classification report saved: {save_path}")

        return report

    def evaluate_and_save(
        self,
        data_loader: DataLoader,
        save_dir: Path,
        dataset_name: str = "test",
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.bfloat16
    ) -> Dict[str, float]:
        print(f"\n{'='*60}")
        print(f"ОЦЕНКА НА {dataset_name.upper()}")
        print(f"{'='*60}\n")

        metrics = self.evaluate(data_loader, use_amp, amp_dtype)

        print("\nМетрики:")
        print(f"  Accuracy:          {metrics['accuracy']:.5f}")
        print(f"  Precision (macro): {metrics['precision_macro']:.5f}")
        print(f"  Recall (macro):    {metrics['recall_macro']:.5f}")
        print(f"  F1-score (macro):  {metrics['f1_macro']:.5f}")
        print(f"  F1-score (weighted): {metrics['f1_weighted']:.5f}")

        # Confusion matrix
        cm = self.get_confusion_matrix(data_loader, use_amp, amp_dtype)
        cm_path = save_dir / f"confusion_matrix_{dataset_name}.png"
        self.plot_confusion_matrix(cm, save_path=cm_path)

        # Classification report
        report_path = save_dir / f"classification_report_{dataset_name}.txt"
        report = self.generate_classification_report(
            data_loader,
            save_path=report_path,
            use_amp=use_amp,
            amp_dtype=amp_dtype
        )
        print(f"\n{report}")

        print(f"\n{'='*60}\n")

        return metrics
