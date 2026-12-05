# Econometric Modeling of the U.S. Unemployment Rate

### From Classical Autoregressive Models to Exogenous and Machine-Learning Approaches

![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![Models](https://img.shields.io/badge/Forecasting_models-11-245A81)
![Horizons](https://img.shields.io/badge/Horizons-1%2C_3%2C_6%2C_12_months-245A81)

[Research manuscript](paper/manuscript.pdf) · [Forecast results](results/original_tables/forecast_metrics.csv) · [Statistical tests](results/original_tables/DM_CW_tests.csv) · [Excel workbook](results/reference/US_Unemployment_Results.xlsx)

## Research question

Do macroeconomic predictors and nonlinear learning improve unemployment forecasts beyond the persistence captured by simple autoregressive models? This study compares eleven specifications under a common expanding-window forecasting design, distinguishing performance across forecast horizons, loss functions and economic regimes.

| Study design | Specification |
|---|---|
| Estimation sample | January 1967 – July 2026; 714 observed unemployment months |
| Evaluation | Pseudo-out-of-sample from 2000 |
| Forecast horizons | 1, 3, 6 and 12 months |
| Information set | Unemployment dynamics, estimated noncyclical rate, seven macro predictors |
| Original forecast records | 13,684 (13,640 scored; 44 missing actuals) |
| Evaluation | RMSE, MAE, Diebold–Mariano and Clark–West tests |

## Data and economic context

The gap between observed unemployment and the CBO noncyclical rate motivates mean-reverting gap specifications. The unprecedented 2020 disruption provides a demanding test of model stability.

![US unemployment and noncyclical unemployment rate](figures/01_unemployment_and_nrou.png)

Initial claims are scaled by the civilian labor force to measure claims per 1,000 participants. The 2020 spike illustrates the structural break facing the forecasting models.

![Monthly initial claims intensity](figures/02_claims_intensity.png)

The frozen data snapshot combines FRED-MD, BLS CPS participation, CBO noncyclical unemployment and NBER recession chronology. The latter is used retrospectively for evaluation, not as a predictive feature.

| Predictor | Transformation |
|---|---|
| Payroll employment | Monthly log growth × 100 |
| Initial claims | Log claims per 1,000 labor-force participants |
| Industrial production | Monthly log growth × 100 |
| Manufacturing hours | Monthly difference |
| Participation rate | Monthly percentage-point change |
| Treasury term spread | 10-year yield minus 3-month bill rate |
| Inflation | Twelve-month CPI log change × 100 |

See [data dictionary](results/original_tables/data_sources.csv) and [download provenance](results/original_tables/download_provenance.csv).

## Forecasting methodology

For horizon $h$, each direct model estimates cumulative unemployment change:

$$y_{t,h}=u_{t+h}-u_t,\qquad \widehat{u}_{t+h\mid t}=u_t+\widehat{y}_{t,h}.$$

The unemployment gap is $g_t=u_t-u_t^*$, where $u_t^*$ denotes estimated noncyclical unemployment.

| Family | Models |
|---|---|
| Persistence | Naive no-change |
| Classical autoregression | AR(1), AR(2), BIC-selected AR (orders 1–12) |
| Gap-based | Gap-AR(2), Gap-ECM |
| Macro-augmented | ARX, Gap-ARX |
| Machine learning | Elastic Net, Random Forest, XGBoost |

At each origin, the expanding estimation sample includes only historical labels satisfying $s+h\leq t$. The seven macro predictors enter with three monthly lags beginning at $t-1$. ARX and the ML models share the same predictor set. The original study used three chronological 24-month validation folds, annual hyperparameter retuning and a fixed random seed of 42.

```mermaid
flowchart TD
    A[Monthly macroeconomic data] --> B[Transformations and lagged predictors]
    B --> C[Expanding estimation sample]
    C --> D[Direct horizon-specific forecasts]
    D --> E[Common-sample forecast errors]
    E --> F[Regime evaluation and HAC inference]
```

## Empirical results

### Full-period RMSE

All values are in percentage points. Bold indicates the lowest error at each horizon.

| Model | 1m | 3m | 6m | 12m |
|---|---:|---:|---:|---:|
| Naive | 0.642 | 1.087 | 1.398 | 1.753 |
| AR1 | **0.638** | **1.072** | **1.360** | **1.634** |
| AR2 | 0.773 | 1.197 | 1.730 | 2.101 |
| AR_BIC | 0.803 | 1.347 | 1.833 | 2.148 |
| Gap_AR2 | 0.770 | 1.187 | 1.703 | 2.044 |
| Gap_ECM | 0.771 | 1.188 | 1.709 | 2.058 |
| ARX | 0.813 | 1.404 | 1.881 | 2.243 |
| Gap_ARX | 0.812 | 1.410 | 1.891 | 2.261 |
| ElasticNet | 0.806 | 1.208 | 1.651 | 1.820 |
| RandomForest | 0.642 | 1.115 | 1.388 | 1.852 |
| XGBoost | 0.672 | 1.149 | 1.564 | 1.779 |

### Full-period MAE


| Model | 1m | 3m | 6m | 12m |
|---|---:|---:|---:|---:|
| Naive | **0.175** | **0.373** | 0.614 | 1.017 |
| AR1 | 0.180 | 0.393 | 0.647 | 1.041 |
| AR2 | 0.200 | 0.401 | 0.630 | 1.006 |
| AR_BIC | 0.208 | 0.435 | 0.667 | 1.003 |
| Gap_AR2 | 0.197 | 0.385 | 0.594 | 0.924 |
| Gap_ECM | 0.197 | 0.384 | **0.591** | **0.921** |
| ARX | 0.224 | 0.481 | 0.793 | 1.323 |
| Gap_ARX | 0.222 | 0.477 | 0.787 | 1.306 |
| ElasticNet | 0.201 | 0.381 | 0.629 | 1.002 |
| RandomForest | 0.179 | 0.399 | 0.624 | 1.086 |
| XGBoost | 0.217 | 0.436 | 0.701 | 1.043 |


AR(1) minimizes full-period RMSE at all horizons. Under MAE, the naive benchmark wins at one and three months; Gap-ECM wins at six and twelve months. Model complexity is not a reliable substitute for robustness.

![One-month RMSE comparison](figures/rmse_comparison_h1.png)

<details>
<summary>RMSE comparisons at 3, 6 and 12 months</summary>

![Three-month RMSE](figures/rmse_comparison_h3.png)
![Six-month RMSE](figures/rmse_comparison_h6.png)
![Twelve-month RMSE](figures/rmse_comparison_h12.png)

</details>

### Performance across economic regimes

| Period | Best RMSE (1m / 3m / 6m / 12m) | Best MAE (1m / 3m / 6m / 12m) |
|---|---|---|
| Pre-2020 | ARX / BIC-AR / BIC-AR / BIC-AR | ARX / XGBoost / XGBoost / XGBoost |
| COVID (2020–2021) | AR(1) at all horizons | RF / XGBoost / XGBoost / XGBoost |
| Post-2021 | Naive / Naive / Naive / Gap-ECM | Naive / Naive / Naive / Elastic Net |

The pandemic dominates squared forecast losses, whereas pre-pandemic performance highlights the incremental value of richer predictors at selected horizons. After 2021, the naive forecast is especially competitive.

### Forecast paths

Forecasts and observations are aligned by **target month**, not the date the prediction was issued. The charts illustrate delayed responses and overshooting during structural disruption.

![One-month direct forecasts](figures/forecast_paths_h1.png)
![Twelve-month direct forecasts](figures/forecast_paths_h12.png)

<details>
<summary>Intermediate horizons</summary>

![Three-month forecasts](figures/forecast_paths_h3.png)
![Six-month forecasts](figures/forecast_paths_h6.png)

</details>

### Cumulative forecast-loss savings

The cumulative squared-error difference is measured against AR(2), not AR(1). Positive values indicate lower accumulated squared loss than AR(2); they do not establish superiority to every benchmark.

![Six-month cumulative squared-error savings](figures/cumulative_loss_savings_h6.png)

<details>
<summary>Loss savings at 1, 3 and 12 months</summary>

![One-month cumulative loss savings](figures/cumulative_loss_savings_h1.png)
![Three-month cumulative loss savings](figures/cumulative_loss_savings_h3.png)
![Twelve-month cumulative loss savings](figures/cumulative_loss_savings_h12.png)

</details>

### Statistical inference

The 28 forecast-comparison tests use Bartlett/Newey–West HAC variance, the Harvey–Leybourne–Newbold adjustment for two-sided DM inference, one-sided Clark–West inference for nested models and Holm correction within test families. Inference uses the longest contiguous matched target block. No comparison remains significant at conventional levels after Holm adjustment.

## Reproduction

The results and figures above come from the original research export, not a newly generated backtest. The original notebook was unavailable; the Python implementation was reconstructed using the manuscript, archived tuning decisions and supplied data.

| Validation | Outcome |
|---|---|
| Transformed data / feature matrix | 739 raw calendar rows and 35 features matched |
| Original forecast metrics | 176 RMSE/MAE rows matched to floating-point precision |
| DM / CW inference | All 28 statistics and adjusted p-values matched to floating-point precision |
| Full classical refit | 9,952 forecast keys; maximum forecast deviation 0.00404 pp |
| Elastic Net / Random Forest | First twelve origins per horizon matched to floating-point precision |
| XGBoost | Original predictions preserved; new fitting not execution-tested |
| Automated tests | 4 passed |

The raw calendar includes pre-study history and the missing October 2025 observation. The experiment uses the 1967 start and preserves missing values rather than interpolating.

### Run locally

Python 3.12 recommended. From the repository root on Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/prepare.py
.\.venv\Scripts\python.exe src/evaluate.py
.\.venv\Scripts\python.exe src/inference.py
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

On macOS/Linux use `python3 -m venv .venv` and replace the executable with `.venv/bin/python`.

Refit on the first twelve origins (all models), or run full expanding-window estimation:

```powershell
.\.venv\Scripts\python.exe src/forecast.py
.\.venv\Scripts\python.exe src/forecast.py --full
```

Use `--linear-only` for a fast classical run, or `--skip-xgboost` to fit the other ten models. Refits are saved separately from the original outputs. The archived run took approximately 56 minutes; full refitting runtime depends on hardware.

## Repository structure

| Path | Contents |
|---|---|
| [paper/](paper/) | Original manuscript |
| [figures/](figures/) | Fourteen original supplied charts, converted to PNG |
| [data/raw/](data/raw/) | Frozen source datasets |
| [data/processed/](data/processed/) | Monthly observations, transformed data and lag matrix |
| [src/](src/) | Preparation, forecasting, evaluation and inference |
| [archive/](archive/) | Original checkpoints, tuning history, run manifest and checksums |
| [results/original_tables/](results/original_tables/) | Original diagnostics, forecasts, performance and statistical tests |
| [results/reference/](results/reference/) | Original workbook and exported sheets |
| [tests/](tests/) | Automated replication and smoke checks |

## Limitations and attribution

- Current-vintage data and approximate publication delays do not replicate historical real-time information sets.
- Missing observations and unavailable origins are audited; no synthetic observations are inserted.
- Noncyclical unemployment is estimated, not directly observed.
- Original hyperparameter choices are reused; the reconstruction does not rerun the search or independently regenerate every diagnostic table.
- Forecast comparisons are predictive, not causal; structural breaks and multiple testing limit inference.

Research authorship and original empirical results belong to the manuscript author(s). Repository reconstruction and maintenance are distinct from research authorship. Confirm author attribution and data redistribution rights before public release.
