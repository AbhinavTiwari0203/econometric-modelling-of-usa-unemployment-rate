# Econometric Modeling of the U.S. Unemployment Rate

**From Classical Autoregressive Models to Exogenous and Machine-Learning Approaches**

This repository accompanies a research manuscript comparing eleven forecasting models using monthly U.S. macroeconomic data from January 1967 through July 2026. Forecasts begin in 2000 and use an expanding estimation window at 1-, 3-, 6- and 12-month horizons.

## Findings

The original experiment recorded the following full-period AR(1) errors (percentage points):

| Horizon | RMSE | MAE |
|---|---:|---:|
| 1 month | 0.6382 | 0.1795 |
| 3 months | 1.0725 | 0.3931 |
| 6 months | 1.3605 | 0.6468 |
| 12 months | 1.6338 | 1.0414 |

AR(1) had the lowest pooled RMSE at every horizon. Rankings differed under absolute loss and across pre-pandemic, pandemic and post-pandemic periods. The manuscript reports limited statistical evidence of superiority after Holm adjustment.

## Repository layout

- `paper/manuscript.pdf` — research manuscript.
- `data/raw/` — supplied FRED-MD snapshot, BLS participation series and enriched master dataset.
- `data/processed/` — original monthly, transformed and lagged feature matrices.
- `archive/` — original run manifest, checkpoints, dependency versions and checksum inventory.
- `results/reference/` — original Excel workbook and its sheets exported as CSV.
- `src/evaluate.py` — reconstructs and verifies archived forecast metrics.
- `src/forecast.py` — independent implementation of the manuscript's forecasting specifications using supplied features and archived tuning decisions.
- `tests/` — archive consistency and expanding-window smoke tests.

## Reproduce the archived results

Use Python 3.11 or 3.12. From the repository root on Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/evaluate.py
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

On macOS/Linux, use `python3 -m venv .venv` and replace the Windows Python executable with `.venv/bin/python`.

The verification script reads the original JSON checkpoints, audits chronological label maturity and recomputes RMSE and MAE for the full, pre-2020, COVID and post-2021 samples. It checks all 176 metric rows against the workbook and writes results to `results/reproduced/`.

## Refit the models

```powershell
.\.venv\Scripts\python.exe src/forecast.py --linear-only
.\.venv\Scripts\python.exe src/forecast.py
.\.venv\Scripts\python.exe src/forecast.py --full
```

The default run uses the first twelve forecast origins for each horizon; `--full` expands through June 2026. Forecasts and metrics are written to `results/reconstructed/`. The full run may take considerable time.

The direct target is the change in unemployment over the forecast horizon. The models use only training labels that have matured at the forecast origin. Macro features have the one-month reporting lag already encoded in the supplied feature matrix. Gap AR uses historical gap changes and freezes the natural rate for the forecast. No random train/test split is used.

The original research notebook was not among the supplied files. This refit implementation is a reconstruction, not the original notebook: it uses the published model specifications and the archived hyperparameter schedule, rather than rerunning hyperparameter search. Exact agreement with the original individual fitted forecasts is not guaranteed. The workbook retains the authors' original stationarity, coefficient, diagnostic, DM/CW and quarterly tables; the refit does not regenerate those tables. The checksum inventory describes the original export, including files not supplied in this repository.

## Sources and limitations

Sources and variable units are documented in `results/reference/sources.csv`. Data are current-vintage, not real-time historical vintages. Approximate publication delays do not eliminate revision bias. Missing observations are not interpolated. Performance is predictive, not causal, and the natural rate is an estimated quantity.

The manuscript and original empirical results belong to the research author(s). Repository maintenance and reconstruction are distinct from research authorship. Confirm authorship credit and redistribution rights for the manuscript and third-party data before public release.

## Additional replication checks

The original CSV tables and validation audit supplied separately are preserved in `results/original_tables/` and `archive/tuning_and_validation_audit.json`.

```powershell
.\.venv\Scripts\python.exe src/prepare.py
.\.venv\Scripts\python.exe src/inference.py
.\.venv\Scripts\python.exe src/forecast.py --skip-xgboost
```

The preparation script reconstructs the transformed series and all 35 features from the monthly raw data and checks against the original matrices. The inference script recomputes the original DM and Clark–West tests from archived forecasts using Bartlett HAC, the DM finite-sample correction and Holm adjustment.

Validation of this reconstruction: 739 monthly rows and 35 features matched; the 176 original headline metric rows and DM/CW statistics and probabilities matched to floating-point precision. Full classical refitting recovered all 9,952 forecast keys with maximum absolute difference of 0.00404 percentage points. The ten-model smoke run (excluding XGBoost) produced 480 forecasts; XGBoost requires installation and was not executed in the validation environment. Archived XGBoost forecasts and evaluation results remain included.
