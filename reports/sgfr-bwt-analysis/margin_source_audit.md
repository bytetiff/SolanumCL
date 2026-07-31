# Margin Source Audit

Источник: `reports\runs\sgfr_cifar100_rcal_old\sgfr_cifar100_rcal200_results.json`.
Запуски: 5.

В этих JSON нет поля `diagonal_margin_source`.

Нужно заново запустить SGFR после обновления тренера. Новые результаты будут сохранять источник сильнейшего конкурента для каждого отрицательного глобального отступа.
