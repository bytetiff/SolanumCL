# Fine-grained replay R_cal audit

Protocol: frozen ConvNeXt-Tiny features, Class-IL, `R_cal=200`.
Replay-selection rows use `budget=25` per class (CUB-200: 5000 final exemplars; Stanford Cars: about 4900).
DER++ rows use `buffer_size=5000`.

| Dataset | Method | Avg Acc | BWT | FM | Gap | D | BWT_cal | Net crossing |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cub200 | derpp | 54.56 +/- 0.12 | +29.92 +/- 0.38 | 2.81 +/- 0.32 | 48.12 +/- 0.39 | +28.56 +/- 1.02 | +3.37 +/- 0.71 | +28.56 +/- 1.02 |
| cub200 | random | 39.91 +/- 0.74 | +21.36 +/- 0.74 | 1.51 +/- 0.42 | 52.11 +/- 0.61 | +27.14 +/- 0.70 | -5.56 +/- 1.16 | +26.88 +/- 0.73 |
| cub200 | spectral_weighted | 40.01 +/- 0.20 | +21.93 +/- 0.61 | 1.68 +/- 0.63 | 52.55 +/- 0.78 | +27.62 +/- 0.89 | -5.15 +/- 0.40 | +27.33 +/- 0.87 |
| stanford_cars | derpp | 32.62 +/- 0.27 | +23.89 +/- 0.33 | 3.94 +/- 0.34 | 52.68 +/- 0.22 | +14.26 +/- 0.69 | +9.09 +/- 0.29 | +14.26 +/- 0.69 |
| stanford_cars | random | 13.40 +/- 0.40 | -7.83 +/- 0.59 | 13.48 +/- 1.25 | 36.63 +/- 1.01 | -0.35 +/- 1.22 | -10.69 +/- 1.01 | -0.35 +/- 1.23 |
| stanford_cars | spectral_weighted | 13.15 +/- 0.34 | -7.04 +/- 0.51 | 13.04 +/- 0.86 | 37.64 +/- 0.83 | +0.61 +/- 0.71 | -10.88 +/- 0.72 | +0.62 +/- 0.64 |

Reading rule:

- `D` is the calibrated diagonal correction.
- `BWT_cal` is the residual backward transfer after cleaning the diagonal.
- `Net crossing` should track `D` when the calibration gain is explained by global-margin boundary crossings.
- Stanford Cars uses an internal stratified split from labeled train images (`split_seed=42`).

Source summaries:

- `cub200 / derpp`: `C:\projects\tomato-ml-v2\reports\runs\derpp_cub200_diag\derpp_cub200_rcal200_results.json`
- `cub200 / random`: `C:\projects\tomato-ml-v2\reports\runs\finegrained_replay_rcal_cub200_random_b25\sgfr_cub200_random_rcal200_results.json`
- `cub200 / spectral_weighted`: `C:\projects\tomato-ml-v2\reports\runs\finegrained_replay_rcal_cub200_spectral_weighted_b25\sgfr_cub200_rcal200_results.json`
- `stanford_cars / derpp`: `C:\projects\tomato-ml-v2\reports\runs\derpp_stanford_cars_diag\derpp_stanford_cars_rcal200_results.json`
- `stanford_cars / random`: `C:\projects\tomato-ml-v2\reports\runs\finegrained_replay_rcal_stanford_cars_random_b25\sgfr_stanford_cars_random_rcal200_results.json`
- `stanford_cars / spectral_weighted`: `C:\projects\tomato-ml-v2\reports\runs\finegrained_replay_rcal_stanford_cars_spectral_weighted_b25\sgfr_stanford_cars_rcal200_results.json`
