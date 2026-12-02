"""Settings for the Global LSTM, Global GRU and ARIMA forecasting models.

All paths are relative to the project folder, so the project can be moved or copied to another computer.
"""

import os

import pandas as pd

# ---------------------------------------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

RAW_DIR = os.path.join(DATA_DIR, "raw")
MATERIAL_WORKBOOK = os.path.join(RAW_DIR, "target", "construction material price index.xlsx")
MATERIAL_SHEET = "Pricce_index"                    # sheet name as spelled in the GASTAT workbook
NAMES_WORKBOOK = os.path.join(RAW_DIR, "target", "type names.xlsx")
BRENT_FILE = os.path.join(RAW_DIR, "features", "Brent Oil Futures Historical Data.xlsx")
GOLD_FILE = os.path.join(RAW_DIR, "features", "Gold Futures Historical Data.csv")
TASI_FILE = os.path.join(RAW_DIR, "features", "Tadawul All Share Historical Data.csv")
FED_FILE = os.path.join(RAW_DIR, "features", "FEDFUNDS.xlsx")
CORRECTIONS_FILE = os.path.join(DATA_DIR, "corrections", "historical_corrections_v1.csv")

PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
PROCESSED_CHECKSUMS = os.path.join(DATA_DIR, "processed_checksums.sha256")
EVALUATION_GRID_FILE = os.path.join(DATA_DIR, "evaluation_grid.csv")
THESIS_FORECASTS_FILE = os.path.join(DATA_DIR, "thesis_forecasts.csv")

PREDICTIONS_DIR = os.path.join(RESULTS_DIR, "predictions")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")

# ---------------------------------------------------------------------------------------------------------------------
# Calendar and evaluation design
# ---------------------------------------------------------------------------------------------------------------------
START = pd.Timestamp("2013-01-01")                 # first month of the monthly calendar
CUT = pd.Timestamp("2025-11-01")                   # last month used
HORIZON = 3                                        # forecasts 1, 2 and 3 months ahead

# 14 quarterly forecast origins. Quarterly spacing means 3-month forecasts from different origins never share a target.
ORIGINS = list(pd.date_range("2022-05-01", "2025-08-01", freq="3MS"))
N_MATERIALS = 38
N_EVALUATION_ROWS = N_MATERIALS * HORIZON * len(ORIGINS)          # 1,596

# A material price of month m is published at most 42 days after the end of m (rolled to a Saudi working day).
# A forecast from origin M is issued on that date, and every input must be available by then.
PRICE_PUBLICATION_LAG_DAYS = 42

# ---------------------------------------------------------------------------------------------------------------------
# Economic indicators (inputs of the LSTM and GRU only)
# ---------------------------------------------------------------------------------------------------------------------
USD_TO_SAR = 3.75
EXOG = ["brent_oil_price", "gold_price", "tasi_price", "fed_rate"]
LOG_EXOG = ["brent_oil_price", "gold_price", "tasi_price"]       # log change; the Fed rate uses a plain difference
MISSING_INDICATOR = "y_missing"

# ---------------------------------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------------------------------
MODELS = ["LSTM", "GRU", "ARIMA"]
NEURAL_MODELS = ["LSTM", "GRU"]
SEEDS = [11, 12, 13, 14, 15]                       # each neural model is trained with five seeds; the forecasts are averaged
TORCH_THREADS = 2

# Final settings, selected on the hyperparameter tuning period (Feb 2018 to Feb 2022).
# The GRU has 37 hidden units so that its size stays close to the LSTM (6,244 and 6,209 parameters).
LSTM_SETTINGS = dict(input_size=12, encoder_hidden_size=32, encoder_n_layers=1, encoder_dropout=0.0,
                     decoder_hidden_size=32, decoder_layers=1, learning_rate=0.001, max_steps=300,
                     batch_size=16, windows_batch_size=128)
GRU_SETTINGS = dict(input_size=12, encoder_hidden_size=37, encoder_n_layers=1, encoder_dropout=0.0,
                    decoder_hidden_size=32, decoder_layers=1, learning_rate=0.001, max_steps=300,
                    batch_size=16, windows_batch_size=128)

# ARIMA: differencing order from repeated KPSS tests, then p, q and the trend term by the lowest AICc.
ARIMA_MAX_D = 2
ARIMA_KPSS_ALPHA = 0.05
ARIMA_P_Q = [0, 1, 2, 3]
ARIMA_TRENDS = {0: ["c"], 1: ["n", "t"], 2: ["n"]}
ARIMA_MAX_ITER = 200

# ---------------------------------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------------------------------
# High-volatility rows: the absolute monthly log change of the target month is above the material's 80th percentile,
# with the percentile computed on months before the evaluation period only.
HIGH_VOLATILITY_BEFORE = pd.Timestamp("2022-06-01")
HIGH_VOLATILITY_QUANTILE = 0.8

# Material groups used in the Chapter 4 tables and figures: family -> (group label, file name part)
GROUPS = {"Reinforcing iron": ("Reinforcing iron", "rebar"),
          "Copper cables/wires": ("Wires and cables", "cables"),
          "Ready-mix concrete": ("Concrete, cement and block", "concrete_cement_block"),
          "Cement": ("Concrete, cement and block", "concrete_cement_block"),
          "Concrete blocks": ("Concrete, cement and block", "concrete_cement_block"),
          "Wood": ("Wood", "wood"), "Sand": ("Sand", "sand"), "Other": ("Other", "other")}
GROUP_ORDER = ["Reinforcing iron", "Wires and cables", "Concrete, cement and block", "Wood", "Sand", "Other"]
