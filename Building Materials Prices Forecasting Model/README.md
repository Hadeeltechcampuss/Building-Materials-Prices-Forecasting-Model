# Building Materials Prices Forecasting Model

Forecasting the monthly prices of 38 construction materials in Saudi Arabia with a Global LSTM, a Global GRU and
ARIMA, one, two and three months ahead. This folder contains the code, data and settings used for the model
comparison in the master's thesis *Building Materials Prices Forecasting Model Using LSTM Toward the Achievement of
Saudi Arabia's Vision 2030*.

## Method in brief

| | Global LSTM | Global GRU | ARIMA |
|---|---|---|---|
| Model per | all 38 materials together | all 38 materials together | each material separately |
| Target | monthly log return | monthly log return | log price |
| Inputs | 12 months of returns, changes of Brent oil, gold, TASI and the Fed funds rate, missing-value indicator | same as LSTM | the material's own price history |
| Size | 1 layer, 32 hidden units, MLP decoder (32 units, ReLU); 6,209 parameters | 1 layer, 37 hidden units, same decoder; 6,244 parameters | p, q from 0 to 3, d from KPSS tests, trend by AICc |
| Training | Adam, learning rate 0.001, 300 steps, 16 series x 128 windows per batch, MAE loss, no validation set or early stopping | same as LSTM | maximum likelihood |
| Seeds | 11 to 15; the five price forecasts are averaged | 11 to 15; averaged | - |

- **Evaluation design:** 14 quarterly forecast origins from May 2022 to August 2025, targets June 2022 to November
  2025. That gives 1,596 evaluation rows: 38 materials x 3 horizons x 14 origins.
- **Expanding window:** at every origin each model is trained again from scratch on all data up to that origin.
- **Hyperparameters:** the settings were selected on the tuning period (February 2018 to February 2022), not on the
  evaluation period.
- **Metrics:** MAE, RMSE and MAPE are computed for each material and then averaged over the 38 materials with equal
  weight. MAPE is the main metric.
- **Missing prices:** missing monthly material prices are never filled in. The LSTM and GRU receive a missing-value
  indicator and an availability mask instead.

## Folder structure

```text
Building Materials Prices Forecasting Model/
├── data/
│   ├── raw/                         original source files (material prices and economic indicators)
│   ├── corrections/                 six documented GASTAT values missing from the price workbook
│   ├── processed/                   tables built from the raw files by data_processing.py
│   ├── processed_checksums.sha256   SHA-256 of the processed data used in the thesis
│   ├── evaluation_grid.csv          the 1,596 evaluation rows (material, origin, horizon, target)
│   └── thesis_forecasts.csv         the forecasts saved from the thesis runs (reference)
├── models/
│   ├── recurrent.py                 code shared by the LSTM and GRU (scaling, training, forecasting)
│   ├── lstm.py                      Global LSTM
│   ├── gru.py                       Global GRU
│   └── arima.py                     ARIMA
├── config.py                        all settings: paths, periods, seeds, model settings
├── data_processing.py               reading, cleaning and preparing the data and the model inputs
├── evaluation.py                    metrics, model comparison and Chapter 4 tables
├── visualization.py                 Chapter 4 figures
├── main.py                          entry point
├── results/
│   ├── predictions/                 forecasts and the evaluation table
│   ├── metrics/                     metric tables and Chapter 4 tables
│   └── plots/                       Chapter 4 figures (appendix/ holds one figure per material)
├── requirements.txt
└── README.md
```

## Installation

Python 3.10 is required. The versions in `requirements.txt` are the ones used for the thesis.

```bash
cd "Building Materials Prices Forecasting Model"
python3.10 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

Run every command from the project folder.

| Command | What it does | Time |
|---|---|---|
| `python main.py data` | Rebuilds `data/processed` from the raw files and checks it against the thesis data | < 1 min |
| `python main.py evaluate` | Computes all metrics and Chapter 4 tables from the thesis forecasts | < 1 min |
| `python main.py plots` | Draws the Chapter 4 figures (run `evaluate` first) | 1 to 2 min |
| `python main.py check` | Retrains LSTM, GRU and ARIMA at one origin and compares with the thesis forecasts | about 3 min |
| `python main.py forecast LSTM GRU ARIMA` | Retrains all models at all 14 origins and saves the forecasts | about 1 hour |
| `python main.py evaluate --forecasts new` | Metrics from the newly computed forecasts instead of the thesis forecasts | < 1 min |
| `python main.py all` | `data`, `forecast` for all models, `evaluate --forecasts new` and `plots` | about 1 hour |

Times are for a 4-core laptop CPU. Most of the forecasting time is ARIMA, which searches 16 to 32 candidate models
for each material at each origin. One LSTM or GRU training takes about 3 to 4 seconds.

`forecast` and `check` accept a subset of models, origins and seeds, for example:

```bash
python main.py forecast GRU --origins 2022-05 2022-08 --seeds 11
python main.py check LSTM GRU --origins 2025-08 --seeds 11 12 13 14 15
```

## Reproducing the thesis results

The thesis numbers can be reproduced without retraining:

```bash
python main.py evaluate
python main.py plots
```

The expected main result (`results/metrics/metrics_overall.csv`):

| Model | MAPE (%) | MAE | RMSE |
|---|---:|---:|---:|
| Global LSTM | 1.902 | 27.662 | 47.395 |
| Global GRU | 1.934 | 28.515 | 51.063 |
| ARIMA | 1.942 | 28.529 | 46.159 |

These are descriptive error measures. Differences of this size between the models should not be read as evidence that
one model is better.

To confirm that the code still produces the thesis forecasts, run `python main.py check`. It retrains the models at
one origin and writes the comparison to `results/metrics/reference_check.csv`.

### Numerical precision

A retrained model reproduces the thesis forecasts up to the last digit of a double-precision number. The largest
relative difference is about 3e-16, which comes from rounding when the forecasts are written to and read from CSV
files. At the precision reported in the thesis, all metrics are identical.

This holds because `main.py` always runs with Python hash seed 1 (`PYTHONHASHSEED=1`), restarting itself once to set
it if needed. The hash seed changes the order of some internal operations during neural network training.

With a different hash seed, LSTM and GRU forecasts can differ from the thesis forecasts:
- most differ by about 1e-7 (relative);
- some GRU forecasts differ by up to about 1e-3.

ARIMA does not depend on the hash seed.

Results on another CPU, operating system or library version can differ slightly, because PyTorch does not guarantee
bit-identical results across platforms.

## Data

| File | Content | Source |
|---|---|---|
| `raw/target/construction material price index.xlsx` | monthly average prices of construction materials | General Authority for Statistics (GASTAT), Saudi Arabia |
| `raw/target/type names.xlsx` | the 38 material names | derived from the GASTAT data |
| `raw/features/Brent Oil Futures Historical Data.xlsx` | monthly Brent oil price, US dollars | monthly historical price data |
| `raw/features/Gold Futures Historical Data.csv` | monthly gold price, US dollars | monthly historical price data |
| `raw/features/Tadawul All Share Historical Data.csv` | monthly Tadawul All Share Index (TASI) | monthly historical price data |
| `raw/features/FEDFUNDS.xlsx` | monthly Federal Funds Effective Rate | FRED, Federal Reserve Bank of St. Louis (series FEDFUNDS) |
| `corrections/historical_corrections_v1.csv` | six GASTAT values absent from the workbook, with their published source | GASTAT monthly reports |

Data handling:
- Prices in US dollars are converted to Saudi riyals at 3.75.
- The data cover January 2013 to November 2025.
- `python main.py data` stops if any processed file differs from the data used in the thesis.

## Data leakage safeguards

- **Training data:** the training data of every model is cut at the forecast origin before the model sees it, and
  every series must end at the origin.
- **Prices:** the neural models receive only one price level, P(origin), used to turn predicted returns into prices.
  ARIMA receives only the price history up to the origin.
- **Publication dates:** every input month must be published by the forecast date. That date is the publication date
  of the material prices of the origin month, at most 42 days after the end of the month.
- **Scaling:** the statistics of the neural models are computed from the input part of each training window only.
- **Forecast rows:** every forecast must match the fixed evaluation rows of its origin. No target lies after November
  2025, and no target lies at or before its origin.
- **Model settings:** after training, the model settings are compared with `config.py`.
