# Leakage-free adaptive head alignment

## Цель

Проверить, может ли adaptive post-task head alignment работать как метод, а не только как диагностический протокол. Для этого управляющий gap

$$
G_j = R^{masked}_{j,j} - R_{j,j}
$$

нужно считать не на test split, а на train features текущей задачи после обучения и до replay-only alignment.

## Изменение протокола

Добавлен источник gap:

```text
--head-alignment-gap-source test
--head-alignment-gap-source train
```

Режим `test` оставлен как диагностический baseline. Режим `train` является leakage-free вариантом для метода: он использует только признаки текущей обучающей задачи, уже доступные перед записью в replay buffer.

## Протокол ConvNeXt-Tiny

```text
dataset=CIFAR-100
backbone=convnext_tiny
strategy=spectral_weighted
runs=5
budget=50
epochs=20
replay_loss_scope=old
new_loss_scope=task
calibrate_diagonal=true
calibration_steps=200
adaptive_head_alignment=true
head_alignment_steps=100
adaptive_head_alignment_lr=true
head_alignment_lr_low=1e-4
head_alignment_lr_high=3e-4
head_alignment_gap_low=10
head_alignment_gap_high=35
```

## Результаты

| Режим | Gap source | Avg Acc | BWT | FM | D | BWT cal | Net crossing | Mean K |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| no head alignment | n/a | 69.20 ± 0.17 | +12.64 ± 0.45 | 9.04 ± 0.30 | 21.05 | -8.40 | n/a | n/a |
| adaptive K+LR | test | 69.89 ± 0.28 | -5.81 ± 0.55 | 9.00 ± 0.24 | 4.71 | -10.40 | 4.50 | 77.7 |
| adaptive K+LR | train | 70.06 ± 0.27 | -5.88 ± 0.12 | 9.28 ± 0.24 | 4.59 | -10.51 | 4.34 | 77.9 |

## Интерпретация

Leakage-free train-gap контроллер не разрушил результат. По сравнению с test-gap вариантом он даёт практически тот же уровень очищения диагонали:

$$
D_{test}=4.71,\qquad D_{train}=4.59.
$$

Среднее число шагов почти совпадает:

$$
\bar K_{test}=77.7,\qquad \bar K_{train}=77.9.
$$

Итоговая accuracy у train-gap варианта немного выше, но forgetting также немного выше:

```text
Avg Acc: 69.89 -> 70.06
FM:       9.00 ->  9.28
```

Вывод: для ConvNeXt-Tiny adaptive head alignment можно формулировать как метод без обращения к test split. Test-gap режим лучше оставить только как диагностическую верхнюю проверку, а основной методический режим должен использовать `head_alignment_gap_source=train`.

## Ограничение

Этот вывод пока установлен только для ConvNeXt-Tiny. Для claims уровня статьи нужно повторить leakage-free вариант на Swin-T и ResNet-50, потому что ранее архитектуры показали разную реакцию на head alignment и boundary-aware selection.
