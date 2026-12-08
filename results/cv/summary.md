# Cross-validation results (refits at reduced sampling)

Sampling for every refit: tune=500, draws=500, chains=4, target_accept=0.9, seed=42, `log_likelihood=True`; model = original `scripts/fit_models.py::build_model`; features standardised with fold-train mean/sd; metrics on posterior-mean probabilities. Full traces NOT saved.

Fits completed: 31 of 31 planned (grouped5: 15/15, forward: 6/6, loso: 10/10).

## grouped5 — Match-grouped 5-fold CV on train seasons only (GroupKFold on match_id; 15 fits planned)

| model | fold | auc | log_loss | brier | accuracy | ece | n | rhat_max | ess_bulk_min | divergences | runtime_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | fold0 | 0.8838 | 0.4142 | 0.1374 | 0.7866 | 0.0330 | 3149 | 1.0020 | 643 | 0 | 209.4000 |
| M0 | fold1 | 0.8989 | 0.3969 | 0.1293 | 0.8130 | 0.0434 | 3145 | 1.0050 | 954 | 0 | 214.2000 |
| M0 | fold2 | 0.8708 | 0.4413 | 0.1485 | 0.7748 | 0.0485 | 3149 | 1.0030 | 926 | 0 | 190.8000 |
| M0 | fold3 | 0.8646 | 0.4460 | 0.1508 | 0.7649 | 0.0448 | 3144 | 1.0040 | 883 | 0 | 207.3000 |
| M0 | fold4 | 0.9029 | 0.3999 | 0.1293 | 0.8104 | 0.0455 | 3144 | 1.0060 | 936 | 0 | 206.3000 |
| M1 | fold0 | 0.8915 | 0.4015 | 0.1320 | 0.8022 | 0.0379 | 3149 | 1.0180 | 333 | 0 | 346.0000 |
| M1 | fold1 | 0.9080 | 0.3800 | 0.1249 | 0.8143 | 0.0446 | 3145 | 1.0140 | 285 | 0 | 304.4000 |
| M1 | fold2 | 0.8742 | 0.4329 | 0.1450 | 0.7796 | 0.0491 | 3149 | 1.0130 | 281 | 0 | 330.3000 |
| M1 | fold3 | 0.8632 | 0.4484 | 0.1505 | 0.7780 | 0.0509 | 3144 | 1.0170 | 266 | 0 | 317.7000 |
| M1 | fold4 | 0.9025 | 0.3965 | 0.1287 | 0.8095 | 0.0331 | 3144 | 1.0110 | 379 | 0 | 350.3000 |
| M2 | fold0 | 0.8766 | 0.4403 | 0.1375 | 0.7968 | 0.0532 | 3149 | 1.0110 | 422 | 0 | 696.6000 |
| M2 | fold1 | 0.9058 | 0.3825 | 0.1261 | 0.8172 | 0.0312 | 3145 | 1.0100 | 376 | 0 | 526.8000 |
| M2 | fold2 | 0.8569 | 0.4636 | 0.1561 | 0.7656 | 0.0665 | 3149 | 1.0120 | 395 | 0 | 567.8000 |
| M2 | fold3 | 0.8639 | 0.4558 | 0.1508 | 0.7774 | 0.0550 | 3144 | 1.0140 | 521 | 0 | 621.1000 |
| M2 | fold4 | 0.8971 | 0.4027 | 0.1311 | 0.8104 | 0.0256 | 3144 | 1.0130 | 510 | 0 | 500.7000 |

Per-model mean (std) over completed folds:

| model | auc_mean | auc_std | log_loss_mean | log_loss_std | brier_mean | brier_std | accuracy_mean | accuracy_std | ece_mean | ece_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 0.8842 | 0.0168 | 0.4197 | 0.0229 | 0.1391 | 0.0102 | 0.7900 | 0.0213 | 0.0430 | 0.0059 |
| M1 | 0.8879 | 0.0189 | 0.4118 | 0.0280 | 0.1362 | 0.0110 | 0.7967 | 0.0169 | 0.0431 | 0.0075 |
| M2 | 0.8801 | 0.0210 | 0.4290 | 0.0350 | 0.1403 | 0.0128 | 0.7935 | 0.0218 | 0.0463 | 0.0172 |

## forward — Forward chaining, expanding windows (<=2018->2019, <=2019->2020, <=2020->2021; 6 fits planned)

| model | fold | auc | log_loss | brier | accuracy | ece | n | rhat_max | ess_bulk_min | divergences | runtime_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | test2019 | 0.8716 | 0.4303 | 0.1472 | 0.7571 | 0.0747 | 1091 | 1.0050 | 948 | 0 | 97.3000 |
| M0 | test2020 | 0.9109 | 0.3747 | 0.1212 | 0.8230 | 0.0503 | 1062 | 1.0050 | 928 | 0 | 478.7000 |
| M0 | test2021 | 0.8736 | 0.4276 | 0.1370 | 0.8054 | 0.0208 | 1105 | 1.0030 | 891 | 0 | 374.5000 |
| M2 | test2019 | 0.8549 | 0.4576 | 0.1587 | 0.7397 | 0.0848 | 1091 | 1.0070 | 515 | 0 | 1162.3000 |
| M2 | test2020 | 0.9077 | 0.3810 | 0.1233 | 0.8202 | 0.0557 | 1062 | 1.0130 | 395 | 0 | 1205.2000 |
| M2 | test2021 | 0.8742 | 0.4268 | 0.1383 | 0.8036 | 0.0262 | 1105 | 1.0150 | 372 | 0 | 1353.9000 |

Per-model mean (std) over completed folds:

| model | auc_mean | auc_std | log_loss_mean | log_loss_std | brier_mean | brier_std | accuracy_mean | accuracy_std | ece_mean | ece_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 0.8854 | 0.0221 | 0.4109 | 0.0314 | 0.1351 | 0.0131 | 0.7952 | 0.0341 | 0.0486 | 0.0270 |
| M2 | 0.8789 | 0.0267 | 0.4218 | 0.0385 | 0.1401 | 0.0178 | 0.7878 | 0.0425 | 0.0556 | 0.0293 |

## loso — Leave-one-season-out over test seasons 2022-2026 (train = all other seasons; season-heterogeneity check, NOT a forecasting evaluation; 10 fits planned)

| model | fold | auc | log_loss | brier | accuracy | ece | n | rhat_max | ess_bulk_min | divergences | runtime_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | hold2022 | 0.8925 | 0.4161 | 0.1347 | 0.8040 | 0.0338 | 1398 | 1.0050 | 1058 | 0 | 662.6000 |
| M0 | hold2023 | 0.8384 | 0.5026 | 0.1678 | 0.7565 | 0.0769 | 1376 | 1.0130 | 995 | 0 | 283.5000 |
| M0 | hold2024 | 0.9226 | 0.3586 | 0.1150 | 0.8246 | 0.0525 | 1300 | 1.0050 | 892 | 0 | 275.9000 |
| M0 | hold2025 | 0.8969 | 0.4007 | 0.1314 | 0.7997 | 0.0378 | 1283 | 1.0040 | 952 | 0 | 315.0000 |
| M0 | hold2026 | 0.9521 | 0.3676 | 0.1188 | 0.8213 | 0.1442 | 1293 | 1.0030 | 942 | 0 | 180.5000 |
| M2 | hold2022 | 0.8942 | 0.4115 | 0.1338 | 0.8069 | 0.0359 | 1398 | 1.0140 | 377 | 0 | 1319.9000 |
| M2 | hold2023 | 0.8400 | 0.5135 | 0.1711 | 0.7478 | 0.0920 | 1376 | 1.0180 | 373 | 0 | 973.4000 |
| M2 | hold2024 | 0.9270 | 0.3473 | 0.1106 | 0.8385 | 0.0317 | 1300 | 1.0200 | 431 | 0 | 923.6000 |
| M2 | hold2025 | 0.8779 | 0.4457 | 0.1437 | 0.7911 | 0.0500 | 1283 | 1.0110 | 505 | 0 | 583.4000 |
| M2 | hold2026 | 0.9315 | 0.4100 | 0.1352 | 0.7981 | 0.1484 | 1293 | 1.0100 | 354 | 0 | 523.4000 |

Per-model mean (std) over completed folds:

| model | auc_mean | auc_std | log_loss_mean | log_loss_std | brier_mean | brier_std | accuracy_mean | accuracy_std | ece_mean | ece_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 0.9005 | 0.0421 | 0.4091 | 0.0573 | 0.1335 | 0.0209 | 0.8012 | 0.0272 | 0.0690 | 0.0453 |
| M2 | 0.8941 | 0.0376 | 0.4256 | 0.0606 | 0.1389 | 0.0218 | 0.7965 | 0.0327 | 0.0716 | 0.0491 |

## Notes

- Compare models only on identical folds/splits. The season holdout (M0 0.897 / M1 0.891 / M2 0.886 AUC) remains the headline evaluation; CV is a second opinion, not a replacement.
- Reduced sampling (500 draws) gives noisier diagnostics than the full fits: ESS minima of a few hundred and R-hat up to ~1.02 are expected and do not invalidate the fold metrics, which average over thousands of rows.
- `loso` trains on seasons after the held-out season: it measures season heterogeneity, not forecasting ability.
