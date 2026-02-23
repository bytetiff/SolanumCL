"""
Trainer для обучения модели с поддержкой Intel Extension for PyTorch.

Особенности:
- BF16 mixed precision (БЕЗ GradScaler для Intel Arc B580!)
- IPEX оптимизации
- Cosine Annealing LR с Warmup
- TensorBoard logging
- Checkpoint management
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from pathlib import Path
from typing import Dict, Optional, Tuple
import time
from tqdm import tqdm

try:
    import intel_extension_for_pytorch as ipex
    IPEX_AVAILABLE = True
except ImportError:
    IPEX_AVAILABLE = False
    print("⚠️  Intel Extension for PyTorch не найден. Продолжаем без IPEX.")

from torch.utils.tensorboard import SummaryWriter
import pandas as pd


class Trainer:
    """
    Trainer для обучения модели классификации.

    Поддерживает Intel XPU с BF16 без GradScaler.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: Optimizer,
        scheduler: _LRScheduler,
        device: str = "xpu",
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.bfloat16,
        use_ipex: bool = True,
        grad_clip_norm: Optional[float] = None,
        checkpoint_dir: str = "checkpoints",
        log_dir: str = "logs",
        experiment_name: str = "experiment"
    ):
        """
        Args:
            model: Модель для обучения
            train_loader: DataLoader для обучения
            val_loader: DataLoader для валидации
            criterion: Loss function
            optimizer: Оптимизатор
            scheduler: LR scheduler
            device: Устройство ("xpu", "cuda", "cpu")
            use_amp: Использовать ли mixed precision
            amp_dtype: Тип для AMP (torch.bfloat16 или torch.float16)
            use_ipex: Использовать ли IPEX оптимизации
            grad_clip_norm: Gradient clipping norm
            checkpoint_dir: Директория для чекпоинтов
            log_dir: Директория для логов
            experiment_name: Название эксперимента
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = torch.device(device)
        self.use_amp = use_amp
        self.amp_dtype = amp_dtype
        self.grad_clip_norm = grad_clip_norm

        # Директории
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Логирование
        self.experiment_name = experiment_name
        self.writer = SummaryWriter(log_dir=self.log_dir / "tensorboard" / experiment_name)
        self.csv_log_path = self.log_dir / "csv" / f"{experiment_name}.csv"
        self.csv_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.train_history = []

        # Статистика
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_metric = 0.0
        self.best_epoch = 0

        # IPEX оптимизация
        if use_ipex and IPEX_AVAILABLE:
            print("\n🔧 Применение IPEX оптимизаций...")
            self.model, self.optimizer = ipex.optimize(
                self.model,
                optimizer=self.optimizer,
                dtype=self.amp_dtype if self.use_amp else torch.float32
            )
            print("[OK] IPEX оптимизации применены")
        elif use_ipex and not IPEX_AVAILABLE:
            print("⚠️  IPEX недоступен, продолжаем без оптимизаций")

        print(f"\n[OK] Trainer инициализирован:")
        print(f"  - Device: {self.device}")
        print(f"  - AMP: {self.use_amp} (dtype: {self.amp_dtype})")
        print(f"  - IPEX: {use_ipex and IPEX_AVAILABLE}")
        print(f"  - Grad clip: {self.grad_clip_norm}")

    def train_epoch(self) -> Dict[str, float]:
        """
        Обучение одной эпохи.

        Returns:
            Словарь с метриками эпохи
        """
        self.model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1} [Train]")

        for batch_idx, (images, labels) in enumerate(pbar):
            # Переносим на устройство
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Обнуляем градиенты
            self.optimizer.zero_grad()

            # Forward pass с autocast (БЕЗ GradScaler!)
            if self.use_amp:
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            # Backward pass (БЕЗ scaling для Arc B580!)
            loss.backward()

            # Gradient clipping
            if self.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)

            # Optimizer step
            self.optimizer.step()

            # Статистика
            epoch_loss += loss.item()
            _, predicted = outputs.max(1)
            epoch_total += labels.size(0)
            epoch_correct += predicted.eq(labels).sum().item()

            # Обновляем progress bar
            current_acc = 100.0 * epoch_correct / epoch_total
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{current_acc:.2f}%'
            })

            # TensorBoard logging
            if batch_idx % 10 == 0:
                self.writer.add_scalar('Train/BatchLoss', loss.item(), self.global_step)
                self.writer.add_scalar('Train/LR', self.optimizer.param_groups[0]['lr'], self.global_step)

            self.global_step += 1

        # Метрики эпохи
        avg_loss = epoch_loss / len(self.train_loader)
        accuracy = 100.0 * epoch_correct / epoch_total

        return {
            'loss': avg_loss,
            'accuracy': accuracy
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Валидация модели.

        Returns:
            Словарь с метриками валидации
        """
        self.model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch + 1} [Val]")

        for images, labels in pbar:
            # Переносим на устройство
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Forward pass с autocast
            if self.use_amp:
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            # Статистика
            val_loss += loss.item()
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()

            # Обновляем progress bar
            current_acc = 100.0 * val_correct / val_total
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{current_acc:.2f}%'
            })

        # Метрики валидации
        avg_loss = val_loss / len(self.val_loader)
        accuracy = 100.0 * val_correct / val_total

        return {
            'loss': avg_loss,
            'accuracy': accuracy
        }

    def train(self, num_epochs: int, save_best_only: bool = True) -> Dict[str, list]:
        """
        Основной цикл обучения.

        Args:
            num_epochs: Количество эпох
            save_best_only: Сохранять только лучшую модель

        Returns:
            История обучения
        """
        print(f"\n{'='*60}")
        print(f"НАЧАЛО ОБУЧЕНИЯ: {self.experiment_name}")
        print(f"{'='*60}\n")

        for epoch in range(num_epochs):
            self.current_epoch = epoch
            epoch_start_time = time.time()

            # Обучение
            train_metrics = self.train_epoch()

            # Валидация
            val_metrics = self.validate()

            # Scheduler step
            self.scheduler.step()

            # Время эпохи
            epoch_time = time.time() - epoch_start_time

            # Логирование
            log_entry = {
                'epoch': epoch + 1,
                'train_loss': train_metrics['loss'],
                'train_acc': train_metrics['accuracy'],
                'val_loss': val_metrics['loss'],
                'val_acc': val_metrics['accuracy'],
                'lr': self.optimizer.param_groups[0]['lr'],
                'time': epoch_time
            }
            self.train_history.append(log_entry)

            # TensorBoard
            self.writer.add_scalar('Epoch/TrainLoss', train_metrics['loss'], epoch)
            self.writer.add_scalar('Epoch/TrainAcc', train_metrics['accuracy'], epoch)
            self.writer.add_scalar('Epoch/ValLoss', val_metrics['loss'], epoch)
            self.writer.add_scalar('Epoch/ValAcc', val_metrics['accuracy'], epoch)
            self.writer.add_scalar('Epoch/LR', self.optimizer.param_groups[0]['lr'], epoch)

            # Вывод
            print(f"\nEpoch {epoch + 1}/{num_epochs} ({epoch_time:.1f}s):")
            print(f"  Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.2f}%")
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.2f}%")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")

            # Сохранение чекпоинта
            is_best = val_metrics['accuracy'] > self.best_val_metric
            if is_best:
                self.best_val_metric = val_metrics['accuracy']
                self.best_epoch = epoch + 1
                print(f"  [OK] New best validation accuracy: {self.best_val_metric:.2f}%")

            if is_best or not save_best_only:
                self.save_checkpoint(
                    epoch=epoch + 1,
                    metrics=val_metrics,
                    is_best=is_best
                )

        # Сохраняем CSV лог
        self.save_csv_log()

        print(f"\n{'='*60}")
        print(f"ОБУЧЕНИЕ ЗАВЕРШЕНО")
        print(f"{'='*60}")
        print(f"Best Val Accuracy: {self.best_val_metric:.2f}% (Epoch {self.best_epoch})")
        print(f"Logs: {self.log_dir}")
        print(f"Checkpoints: {self.checkpoint_dir}\n")

        self.writer.close()

        return {'train_history': self.train_history}

    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        """
        Сохраняет чекпоинт модели.

        Args:
            epoch: Номер эпохи
            metrics: Метрики валидации
            is_best: Является ли лучшей моделью
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_metric': self.best_val_metric,
            'metrics': metrics
        }

        # Сохраняем последний чекпоинт
        last_path = self.checkpoint_dir / f"{self.experiment_name}_last.pth"
        torch.save(checkpoint, last_path)

        # Сохраняем лучший чекпоинт
        if is_best:
            best_path = self.checkpoint_dir / f"{self.experiment_name}_best.pth"
            torch.save(checkpoint, best_path)
            print(f"  [OK] Saved best checkpoint: {best_path}")

    def save_csv_log(self):
        """Сохраняет историю обучения в CSV"""
        df = pd.DataFrame(self.train_history)
        df.to_csv(self.csv_log_path, index=False)
        print(f"[OK] Training log saved: {self.csv_log_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """
        Загружает чекпоинт.

        Args:
            checkpoint_path: Путь к чекпоинту
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_metric = checkpoint['best_val_metric']
        self.current_epoch = checkpoint['epoch']

        print(f"[OK] Checkpoint loaded from epoch {self.current_epoch}")
        print(f"  Best val metric: {self.best_val_metric:.2f}%")
