# Post-task head alignment

Связанные заметки:

[[00_Карта_эксперимента]]

[[02_Очищенная_диагональ_R_cal]]

[[03_Глобальный_отступ_и_переходы]]

[[07_Диагностически_управляемый_метод]]

[[99_Термины_и_обозначения]]

## Идея

Короткая донастройка головы изначально использовалась только для диагностики $R^{cal}_{i,i}$. В диагностическом режиме голова клонируется, донастраивается на replay buffer, измеряется $R^{cal}$, а затем исходные веса головы восстанавливаются.

Post-task head alignment делает другой шаг:

```text
после каждой задачи replay-only донастройка линейной головы применяется реально,
то есть меняет основную траекторию обучения.
```

Backbone остается замороженным. Меняются только параметры линейной головы:

$$
s_c(z)=w_c^\top z+b_c.
$$

## Чем отличается от R_cal

Диагностический $R^{cal}$:

```text
clone head
-> replay-only head update
-> measure R_cal
-> restore head
```

Post-task head alignment:

```text
train task
-> update replay buffer
-> replay-only head update
-> keep updated head
-> continue to next task
```

Поэтому $R^{cal}$ отвечает на вопрос:

```text
насколько диагональ была занижена?
```

А post-task head alignment отвечает на вопрос:

```text
можно ли использовать это исправление как часть метода?
```

## Проверенный фиксированный вариант

Проверенный режим:

```text
strategy = spectral_weighted
post_task_head_alignment = true
head_alignment_steps = 200
replay_loss_scope = old
new_loss_scope = task
calibrate_diagonal = true
calibration_steps = 200
```

Команда задается через:

```text
--post-task-head-alignment --head-alignment-steps 200
```

## Результаты

| Backbone | Method | Avg Acc | BWT | FM | D | BWT_cal | Net crossing |
|---|---:|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny | spectral_weighted | 69.20 +/- 0.17 | +12.64 +/- 0.45 | 9.04 +/- 0.30 | +21.04 | -8.40 | +20.71 |
| ConvNeXt-Tiny | spectral_weighted + head alignment | 69.71 +/- 0.22 | -9.98 +/- 0.54 | 10.58 +/- 0.48 | +1.26 | -11.24 | +1.22 |
| ResNet-50 | spectral_weighted | 49.66 +/- 0.51 | -31.94 +/- 1.27 | 31.95 +/- 1.27 | -0.79 | -31.15 | -3.38 |
| ResNet-50 | spectral_weighted + head alignment | 62.81 +/- 0.26 | -14.24 +/- 0.58 | 14.99 +/- 0.52 | +1.57 | -15.80 | +1.79 |
| Swin-T | spectral_weighted | 67.31 +/- 0.53 | +9.51 +/- 1.28 | 11.12 +/- 0.45 | +20.74 | -11.24 | +19.97 |
| Swin-T | spectral_weighted + head alignment | 67.90 +/- 0.25 | -12.47 +/- 0.52 | 12.69 +/- 0.43 | +0.56 | -13.02 | +0.76 |

## Интерпретация

На ConvNeXt-Tiny и Swin-T post-task alignment почти полностью убирает $D$:

```text
ConvNeXt-Tiny: D 21.04 -> 1.26
Swin-T:        D 20.74 -> 0.56
```

Это подтверждает, что прежний положительный BWT был в основном артефактом заниженной диагонали.

Но как метод на этих backbone результат смешанный:

```text
Avg Acc немного растет,
FM ухудшается,
обычный BWT становится отрицательным, потому что диагональ больше не занижена.
```

На ResNet-50 результат другой:

```text
Avg Acc 49.66 -> 62.81
FM      31.95 -> 14.99
BWT_cal -31.15 -> -15.80
```

Здесь post-task head alignment является сильной методической интервенцией.

## Главный вывод

Существуют как минимум два режима:

```text
ConvNeXt-Tiny и Swin-T:
alignment в основном убирает BWT-артефакт.

ResNet-50:
alignment реально улучшает удержание и итоговую точность.
```

## Почему нужен adaptive optimizer

Фиксированные 200 шагов слишком грубы. На сильных backbone они почти полностью убирают $D$, но могут ухудшать forgetting.

Поэтому следующий метод должен адаптировать силу alignment по диагностике:

$$
G_i = R^{masked}_{i,i} - R_{i,i}.
$$

Мягкая сила:

$$
a_i =
\operatorname{clip}
\left(
\frac{G_i-\tau_{low}}
{\tau_{high}-\tau_{low}},
0,
1
\right).
$$

Число шагов:

$$
K_i = \lceil a_i K_{max} \rceil.
$$

Learning rate:

$$
\eta_i = a_i \eta_{max}.
$$

Проверяемые значения:

```text
tau_low = 10 pp
tau_high = 35 pp
K_max = 200
eta_max = 3e-4
```

## Следующий sweep

Для проверки силы вмешательства запущен или подготовлен sweep:

```text
head_alignment_steps = 25, 50, 100, 200
```

Отчет:

```text
reports/sgfr-bwt-analysis/post_task_head_alignment_sweep.md
```

Цель:

```text
найти режим, где D уменьшается,
но FM не ухудшается относительно baseline.
```
