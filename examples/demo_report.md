# Scorecard validation report

> Synthetic loan book (`--demo`), not real data.

| Metric | Value |
|---|---|
| gini_train | 0.388 |
| gini_test | 0.346 |
| ks_test | 0.276 |
| psi_train_vs_test | 0.0042 |

## Information Value

| Feature | IV | Kept |
|---|---|---|
| income | 0.019 | no |
| debt_ratio | 0.15 | yes |
| age | 0.072 | yes |
| late_payments_12m | 0.118 | yes |
| tenure_years | 0.065 | yes |
| purpose | 0.074 | yes |

## Calibration (test set, deciles)

|   bucket |   predicted |   observed |   n |
|---------:|------------:|-----------:|----:|
|        0 |      0.0583 |     0.0592 | 152 |
|        1 |      0.0853 |     0.1007 | 149 |
|        2 |      0.1072 |     0.1307 | 153 |
|        3 |      0.1275 |     0.1164 | 146 |
|        4 |      0.1502 |     0.1589 | 151 |
|        5 |      0.1768 |     0.1645 | 152 |
|        6 |      0.2062 |     0.2585 | 147 |
|        7 |      0.2416 |     0.2267 | 150 |
|        8 |      0.2975 |     0.2318 | 151 |
|        9 |      0.4317 |     0.4295 | 149 |

## Points table

| feature           | bin            |    woe |   points |
|:------------------|:---------------|-------:|---------:|
| debt_ratio        | (-inf, 0.173]  |  0.509 |    122.4 |
| debt_ratio        | (0.173, 0.272] |  0.417 |    119.4 |
| debt_ratio        | (0.272, 0.372] |  0.013 |    106.3 |
| debt_ratio        | (0.372, 0.505] | -0.164 |    100.6 |
| debt_ratio        | (0.505, inf]   | -0.546 |     88.2 |
| age               | (-inf, 30.0]   | -0.344 |     95.7 |
| age               | (30.0, 40.0]   | -0.075 |    103.7 |
| age               | (40.0, 50.0]   | -0.035 |    104.9 |
| age               | (50.0, 60.0]   |  0.127 |    109.7 |
| age               | (60.0, inf]    |  0.503 |    120.9 |
| late_payments_12m | (-inf, 1.0]    |  0.108 |    109.2 |
| late_payments_12m | (1.0, inf]     | -1.103 |     72.3 |
| tenure_years      | (-inf, 5.0]    | -0.364 |     94.7 |
| tenure_years      | (10.0, 14.0]   |  0.06  |    107.7 |
| tenure_years      | (14.0, 20.0]   |  0.211 |    112.4 |
| tenure_years      | (20.0, inf]    |  0.368 |    117.2 |
| tenure_years      | (5.0, 10.0]    | -0.075 |    103.6 |
| purpose           | business       | -0.469 |     90.5 |
| purpose           | car            |  0.118 |    109.8 |
| purpose           | education      | -0.149 |    101   |
| purpose           | home           |  0.386 |    118.5 |
| purpose           | other          | -0.189 |     99.7 |
