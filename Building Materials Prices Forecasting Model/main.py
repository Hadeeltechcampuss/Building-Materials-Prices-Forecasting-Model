"""Entry point of the project.

    python main.py data                      rebuild data/processed from the raw files and check it against the thesis data
    python main.py forecast LSTM GRU ARIMA   train the models at every origin and save the forecasts in results/predictions
    python main.py evaluate                  metrics and Chapter 4 tables from the thesis forecasts (data/thesis_forecasts.csv)
    python main.py evaluate --forecasts new  the same from the forecasts in results/predictions
    python main.py plots                     Chapter 4 figures (run evaluate first)
    python main.py check                     short reference test: retrain at one origin and compare with the thesis forecasts
    python main.py all                       data, forecasts of all models, evaluation and figures (about 1 hour)

--origins and --seeds limit `forecast` and `check` to some origins (YYYY-MM) and seeds.
"""

import os
import subprocess
import sys

# Python's hash seed changes the order of some internal operations during neural network training, and with it the
# last digits of some forecasts. Hash seed 1 reproduces the thesis forecasts. It can only be set when Python starts,
# so the script restarts itself once with it.
if os.environ.get("PYTHONHASHSEED") != "1":
    os.environ["PYTHONHASHSEED"] = "1"
    sys.exit(subprocess.call([sys.executable] + sys.argv))

# Thread settings used in the thesis runs. They must be set before numpy and torch are imported.
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import logging
import time
import warnings

import numpy as np
import pandas as pd

import config
import data_processing
import evaluation
import visualization
from models import arima, gru, lstm

NEURAL = {"LSTM": lstm, "GRU": gru}


def quiet_training_output():
    for name in ("lightning.pytorch", "pytorch_lightning", "lightning.fabric", "lightning_fabric"):
        logging.getLogger(name).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=UserWarning, module="lightning")
    warnings.filterwarnings("ignore", category=UserWarning, module="pytorch_lightning")


def selected_origins(values):
    if not values:
        return config.ORIGINS
    origins = [pd.Timestamp(f"{value}-01") for value in values]
    unknown = [o for o in origins if o not in config.ORIGINS]
    if unknown:
        raise SystemExit(f"not a forecast origin of the thesis: {[f'{o:%Y-%m}' for o in unknown]}")
    return origins


def selected_seeds(values):
    seeds = values or config.SEEDS
    unknown = [s for s in seeds if s not in config.SEEDS]
    if unknown:
        raise SystemExit(f"not a seed of the thesis: {unknown}")
    return seeds


def run_forecasts(model_names, origins, seeds):
    """Yield (model, seed, origin, forecast) for every requested task. Every model is trained again at every origin."""
    quiet_training_output()
    prices = data_processing.load_prices()
    grid = data_processing.load_evaluation_grid()
    panel = data_processing.load_neural_panel() if set(model_names) & set(NEURAL) else None
    for model_name in model_names:
        for origin in origins:
            data_processing.check_availability(origin)
            if model_name == "ARIMA":
                started = time.time()
                forecast = arima.forecast(data_processing.arima_price_series(prices, origin), origin)
                evaluation.check_forecast_keys(forecast, grid, origin)
                print(f"ARIMA {origin:%Y-%m}: {time.time() - started:.0f} s", flush=True)
                yield model_name, None, origin, forecast
                continue
            training_rows = data_processing.neural_training_rows(panel, origin)
            prices_at_origin = data_processing.origin_prices(prices, origin)
            for seed in seeds:
                started = time.time()
                forecast = NEURAL[model_name].forecast(seed, origin, training_rows, prices_at_origin)
                evaluation.check_forecast_keys(forecast, grid, origin)
                print(f"{model_name} seed {seed} {origin:%Y-%m}: {time.time() - started:.1f} s", flush=True)
                yield model_name, seed, origin, forecast


def forecast_command(model_names, origins, seeds):
    os.makedirs(config.PREDICTIONS_DIR, exist_ok=True)
    for model_name, seed, origin, forecast in run_forecasts(model_names, origins, seeds):
        name = f"ARIMA_{origin:%Y-%m}.csv" if seed is None else f"{model_name}_seed{seed}_{origin:%Y-%m}.csv"
        forecast.to_csv(os.path.join(config.PREDICTIONS_DIR, name), index=False, date_format="%Y-%m-%d")


def check_command(model_names, origins, seeds):
    """Retrain the requested tasks and compare each forecast with the forecast saved from the thesis runs."""
    thesis = evaluation.load_thesis_forecasts()
    keys = ["unique_id", "origin", "h", "target"]
    rows = []
    for model_name, seed, origin, forecast in run_forecasts(model_names, origins, seeds):
        saved = thesis[(thesis["model"] == model_name) & (thesis["origin"] == origin)]
        saved = saved[saved["seed"].isna()] if seed is None else saved[saved["seed"] == seed]
        merged = saved.merge(forecast[keys + ["Predicted"]], on=keys, suffixes=("_thesis", "_new"), validate="one_to_one")
        if len(merged) != len(forecast) or len(merged) != config.N_MATERIALS * config.HORIZON:
            raise SystemExit(f"{model_name} {origin:%Y-%m}: forecast rows differ from the thesis forecast")
        relative = np.abs(merged["Predicted_new"] / merged["Predicted_thesis"] - 1)
        rows.append({"model": model_name, "seed": seed, "origin": f"{origin:%Y-%m}", "rows": len(merged),
                     "identical_rows": int((merged["Predicted_new"] == merged["Predicted_thesis"]).sum()),
                     "max_relative_difference": float(relative.max())})
    report = pd.DataFrame(rows)
    os.makedirs(config.METRICS_DIR, exist_ok=True)
    report.to_csv(os.path.join(config.METRICS_DIR, "reference_check.csv"), index=False)
    print(report.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Construction material price forecasting with Global LSTM, Global GRU and ARIMA.")
    parser.add_argument("command", choices=["data", "forecast", "evaluate", "plots", "check", "all"])
    parser.add_argument("models", nargs="*", help="LSTM, GRU and/or ARIMA for forecast and check (default: all three)")
    parser.add_argument("--origins", nargs="+", help="forecast origins as YYYY-MM (default: all 14)")
    parser.add_argument("--seeds", nargs="+", type=int, help="seeds of the neural models (default: all 5)")
    parser.add_argument("--forecasts", choices=["thesis", "new"], default="thesis", help="forecasts to evaluate")
    args = parser.parse_args()
    model_names = args.models or config.MODELS
    if set(model_names) - set(config.MODELS):
        parser.error(f"unknown model: {sorted(set(model_names) - set(config.MODELS))}; choose from {config.MODELS}")

    if args.command == "data":
        data_processing.write_processed_data()
    elif args.command == "forecast":
        forecast_command(model_names, selected_origins(args.origins), selected_seeds(args.seeds))
    elif args.command == "evaluate":
        forecasts = evaluation.load_thesis_forecasts() if args.forecasts == "thesis" else evaluation.load_new_forecasts()
        evaluation.evaluate(forecasts)
    elif args.command == "plots":
        visualization.make_plots()
    elif args.command == "check":
        origins = selected_origins(args.origins or ["2023-11"])
        check_command(model_names, origins, selected_seeds(args.seeds or [config.SEEDS[0]]))
    elif args.command == "all":
        data_processing.write_processed_data()
        forecast_command(config.MODELS, config.ORIGINS, config.SEEDS)
        evaluation.evaluate(evaluation.load_new_forecasts())
        visualization.make_plots()


if __name__ == "__main__":
    main()
