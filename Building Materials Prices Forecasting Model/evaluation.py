"""Evaluation of the LSTM, GRU and ARIMA forecasts.

Metrics are computed per material and then averaged over the 38 materials with equal weight. MAPE is the main metric
because it has no unit, so it can be averaged over materials with different units. The LSTM and GRU forecast of each
row is the mean of the price forecasts of the five seeds.
"""

import glob
import os
import re

import numpy as np
import pandas as pd

import config
import data_processing

KEYS = ["unique_id", "origin", "h", "target"]
MODELS = config.MODELS


# =====================================================================================================================
# Loading forecasts
# =====================================================================================================================

def load_thesis_forecasts():
    """The forecasts saved from the thesis runs: five seeds for LSTM and GRU, one forecast for ARIMA."""
    return pd.read_csv(config.THESIS_FORECASTS_FILE, parse_dates=["origin", "target"], float_precision="round_trip")


def load_new_forecasts(folder=config.PREDICTIONS_DIR):
    """The forecasts written by `python main.py forecast`. All models, seeds and origins must be present."""
    frames = []
    for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        match = re.fullmatch(r"(LSTM|GRU)_seed(\d+)_\d{4}-\d{2}\.csv|(ARIMA)_\d{4}-\d{2}\.csv", os.path.basename(path))
        if not match:
            continue
        model = match.group(1) or match.group(3)
        seed = int(match.group(2)) if match.group(2) else pd.NA
        frame = pd.read_csv(path, parse_dates=["origin", "target"], float_precision="round_trip")
        frames.append(frame[KEYS + ["Predicted"]].assign(model=model, seed=seed))
    if not frames:
        raise SystemExit(f"no forecast files in {folder}; run `python main.py forecast` first")
    forecasts = pd.concat(frames, ignore_index=True)
    expected = {m: len(config.SEEDS) * config.N_EVALUATION_ROWS for m in config.NEURAL_MODELS} | {"ARIMA": config.N_EVALUATION_ROWS}
    found = forecasts["model"].value_counts().to_dict()
    if found != expected:
        raise SystemExit(f"incomplete forecasts in {folder}: found {found}, expected {expected}")
    return forecasts[["model", "seed"] + KEYS + ["Predicted"]]


def check_forecast_keys(forecast, grid, origin):
    """A forecast from one origin must be finite and cover exactly the evaluation rows of that origin."""
    rows = config.N_MATERIALS * config.HORIZON
    if len(forecast) != rows or not np.isfinite(forecast["Predicted"]).all() or (forecast["Predicted"] <= 0).any():
        raise RuntimeError("non-finite or incomplete forecast")
    if forecast["target"].max() > config.CUT or forecast["target"].min() <= origin:
        raise RuntimeError("forecast target outside the allowed period")
    expected = grid[grid["origin"] == origin]
    merged = expected.merge(forecast, left_on=["material", "origin", "h", "target"], right_on=KEYS, how="outer", indicator=True)
    if not (merged["_merge"] == "both").all() or len(merged) != rows:
        raise RuntimeError("forecast rows do not match the evaluation grid")


# =====================================================================================================================
# Evaluation table
# =====================================================================================================================

def assemble(forecasts, grid, prices):
    """One row per evaluation key with the forecast of each model and the actual price."""
    actual = prices.set_index(["material", "month"])["price"]
    keys = grid[["material", "origin", "h", "target"]].rename(columns={"material": "unique_id"})
    seed_rows = forecasts[forecasts["model"].isin(config.NEURAL_MODELS)]
    ensemble = seed_rows.groupby(["model"] + KEYS, as_index=False)["Predicted"].mean()
    others = forecasts[~forecasts["model"].isin(config.NEURAL_MODELS)][["model"] + KEYS + ["Predicted"]]
    combined = pd.concat([ensemble, others], ignore_index=True)
    wide = combined.pivot_table(index=KEYS, columns="model", values="Predicted").reset_index()
    table = keys.merge(wide, on=KEYS, how="outer", indicator=True)
    if not (table["_merge"] == "both").all() or len(table) != config.N_EVALUATION_ROWS or not np.isfinite(table[MODELS].to_numpy(float)).all():
        raise SystemExit("the models do not cover the same 1,596 evaluation rows")
    table = table.drop(columns="_merge")
    table["Actual"] = [actual[(material, target)] for material, target in zip(table["unique_id"], table["target"])]
    return table, seed_rows


def check_evaluation_table(table):
    """Materials, origins, horizons and number of rows of the evaluation design."""
    assert len(table) == config.N_EVALUATION_ROWS and table["unique_id"].nunique() == config.N_MATERIALS
    assert sorted(table["origin"].unique()) == [o.to_datetime64() for o in config.ORIGINS]
    assert (table.groupby("unique_id").size() == config.HORIZON * len(config.ORIGINS)).all()
    assert table[MODELS + ["Actual"]].notna().all().all()
    assert not table.duplicated(["unique_id", "target"]).any()      # one forecast per material and target month
    months_ahead = (table["target"].dt.year - table["origin"].dt.year) * 12 + table["target"].dt.month - table["origin"].dt.month
    assert (months_ahead == table["h"]).all()
    assert (table.groupby(["unique_id", "origin"])["h"].apply(sorted).map(tuple) == (1, 2, 3)).all()


def high_volatility_flags(table, prices):
    wide = prices.pivot(index="month", columns="material", values="price").sort_index()
    absolute_change = np.log(wide).diff().abs()
    threshold = absolute_change[absolute_change.index < config.HIGH_VOLATILITY_BEFORE].quantile(config.HIGH_VOLATILITY_QUANTILE)
    realised = [absolute_change.loc[target, material] for material, target in zip(table["unique_id"], table["target"])]
    return np.array(realised) > table["unique_id"].map(threshold).to_numpy(), threshold


# =====================================================================================================================
# Metrics
# =====================================================================================================================

def per_material(frame):
    """MAE, RMSE and MAPE (%) of each material over its rows."""
    error = frame["Actual"] - frame["Predicted"]
    grouped = frame.assign(abs_e=error.abs(), sq_e=error ** 2, ape=100 * error.abs() / frame["Actual"]).groupby("unique_id")
    return pd.DataFrame({"MAE": grouped["abs_e"].mean(), "RMSE": np.sqrt(grouped["sq_e"].mean()),
                         "MAPE": grouped["ape"].mean(), "n": grouped.size()})


def summary(frame):
    """Mean over materials of each material's MAE, RMSE and MAPE."""
    material_metrics = per_material(frame)
    return {"MAE": float(material_metrics["MAE"].mean()), "RMSE": float(material_metrics["RMSE"].mean()),
            "MAPE": float(material_metrics["MAPE"].mean()), "materials": int(len(material_metrics)), "rows": int(len(frame))}


def model_summary(table, model, mask=None):
    rows = table if mask is None else table[mask]
    return summary(rows[["unique_id", "Actual"]].assign(Predicted=rows[model]))


def metric_tables(table, family_of, high_volatility):
    counts = {"materials": int, "rows": int}
    columns = ["MAPE", "MAE", "RMSE", "materials", "rows"]
    overall = pd.DataFrame({m: model_summary(table, m) for m in MODELS}).T[columns]
    by_horizon = pd.concat([pd.DataFrame({m: model_summary(table, m, table["h"] == h) for m in MODELS}).T.assign(h=h)
                            for h in (1, 2, 3)]).rename_axis("model").reset_index()
    by_material = pd.concat([per_material(table[["unique_id", "Actual"]].assign(Predicted=table[m])).assign(model=m)
                             for m in MODELS]).rename_axis("material").reset_index()
    by_material["family"] = by_material["material"].map(family_of)
    by_family = by_material.groupby(["family", "model"])[["MAPE", "MAE", "RMSE"]].mean().reset_index()
    by_family["materials"] = by_family["family"].map(pd.Series(family_of).value_counts())
    origin_tables = []
    for model in MODELS:
        error = table[model] - table["Actual"]
        rows = table.assign(ape=100 * error.abs() / table["Actual"], ae=error.abs(), se=error ** 2)
        grouped = rows.groupby(["origin", "unique_id"]).agg(ape=("ape", "mean"), ae=("ae", "mean"), se=("se", "mean"))
        grouped["rse"] = np.sqrt(grouped["se"])
        origin_means = grouped.groupby("origin")[["ape", "ae", "rse"]].mean().rename(columns={"ape": "MAPE", "ae": "MAE", "rse": "RMSE"})
        origin_tables.append(origin_means.assign(model=model).reset_index())
    high_vol = pd.DataFrame({m: model_summary(table, m, high_volatility) for m in MODELS}).T[columns]
    return (overall.astype(counts), by_horizon.astype(counts | {"h": int}), by_material, by_family,
            pd.concat(origin_tables), high_vol.astype(counts))


def seed_variability(seed_rows, table):
    """Spread of the five seeds of each neural model. Seeds show training randomness; they are not extra observations."""
    actual = table.set_index(["unique_id", "origin", "h"])["Actual"]
    rows = []
    for (model, seed), frame in seed_rows.groupby(["model", "seed"]):
        frame = frame.assign(Actual=[actual[key] for key in zip(frame["unique_id"], frame["origin"], frame["h"])])
        overall = summary(frame[["unique_id", "Actual", "Predicted"]])
        horizons = {f"MAPE_h{h}": summary(frame[frame["h"] == h][["unique_id", "Actual", "Predicted"]])["MAPE"] for h in (1, 2, 3)}
        rows.append({"model": model, "seed": seed, **{k: overall[k] for k in ("MAPE", "MAE", "RMSE")}, **horizons})
    per_seed = pd.DataFrame(rows).astype({"seed": int})
    aggregated = per_seed.groupby("model")[["MAPE", "MAE", "RMSE"]].agg(["mean", "std", "min", "max"])
    aggregated.columns = [f"{name}_{stat}" for name, stat in aggregated.columns]
    aggregated["MAPE_5seed_ensemble"] = pd.Series({m: model_summary(table, m)["MAPE"] for m in config.NEURAL_MODELS})
    return per_seed, aggregated.reset_index()


# =====================================================================================================================
# Chapter 4 tables
# =====================================================================================================================
# Group mean = equal weight per material. Std = sample standard deviation across the 38 materials.
# The best model and ties use the unrounded MAPE values; a tie means exactly equal values.

def natural_key(name):
    size = re.match(r"([\d.]+)", name)
    return (0, float(size.group(1)), name.lower()) if size else (1, 0.0, name.lower())


def material_groups(materials):
    """Group label of each material, and the materials in table order (by group, then by size)."""
    group_of = {m: config.GROUPS[f][0] for m, f in materials.set_index("material")["family"].items()}
    ordered = sorted(group_of, key=lambda m: (config.GROUP_ORDER.index(group_of[m]), natural_key(m)))
    return group_of, ordered


def best_label(row):
    values = row[MODELS].astype(float)
    return " = ".join(m for m in MODELS if values[m] == values.min())


def per_material_table(table, materials):
    """Table B.1: MAE, RMSE and MAPE of each model for each material, with the group and the best model."""
    group_of, ordered = material_groups(materials)
    rows = []
    for material, frame in table.groupby("unique_id"):
        row = {"Material": material, "Group": group_of[material]}
        for m in MODELS:
            error = frame[m] - frame["Actual"]
            row |= {f"{m}_MAE": error.abs().mean(), f"{m}_RMSE": np.sqrt((error ** 2).mean()),
                    f"{m}_MAPE": (100 * error.abs() / frame["Actual"]).mean()}
        rows.append(row)
    per_material_frame = pd.DataFrame(rows).set_index("Material").loc[ordered].reset_index()
    mape = per_material_frame.set_index("Material")[[f"{m}_MAPE" for m in MODELS]].rename(columns=lambda c: c[:-5])
    per_material_frame["Best_model"] = mape.apply(best_label, axis=1).to_numpy()
    return per_material_frame, mape


def mape_table(rows):
    """Mean over materials of each material's MAPE, for one slice of the evaluation rows."""
    return pd.Series({m: rows.assign(ape=100 * (rows[m] - rows["Actual"]).abs() / rows["Actual"]).groupby("unique_id")["ape"].mean().mean()
                      for m in MODELS})


def chapter4_tables(table, materials):
    per_material_frame, mape = per_material_table(table, materials)
    n = config.N_MATERIALS
    tables = {}
    tables["tab4_1_overall"] = pd.DataFrame([{"Model": m, "Mean_MAPE": mape[m].mean(), "Median_MAPE": mape[m].median(),
                                              "Std_MAPE": mape[m].std(ddof=1), "Min_MAPE": mape[m].min(), "Min_material": mape[m].idxmin(),
                                              "Max_MAPE": mape[m].max(), "Max_material": mape[m].idxmax()} for m in MODELS])

    lowest = {m: int((per_material_frame["Best_model"] == m).sum()) for m in MODELS}
    tied = per_material_frame.loc[per_material_frame["Best_model"].str.contains("="), "Best_model"].value_counts()
    improvement = pd.DataFrame({"Material": mape.index, "Group": per_material_frame["Group"].to_numpy()})
    for m in config.NEURAL_MODELS:
        improvement[f"{m}_improvement_vs_ARIMA_pct"] = ((mape["ARIMA"] - mape[m]) / mape["ARIMA"] * 100).to_numpy()
    tables["tab4_2_improvement_by_material"] = improvement
    wins = pd.DataFrame([{"Model": m, "Wins_MAPE": lowest[m], "Share_pct": 100 * lowest[m] / n, "Mean_MAPE": mape[m].mean(),
                          "Improvement_vs_ARIMA_pct": 100 * (mape["ARIMA"].mean() - mape[m].mean()) / mape["ARIMA"].mean() if m != "ARIMA" else np.nan,
                          "Median_material_improvement_pct": improvement[f"{m}_improvement_vs_ARIMA_pct"].median() if m != "ARIMA" else np.nan,
                          "Tied_models": ""} for m in MODELS])
    wins = pd.concat([wins, pd.DataFrame([{"Model": "Tie", "Wins_MAPE": int(tied.sum()), "Share_pct": 100 * tied.sum() / n,
                                           "Tied_models": "; ".join(f"{k}: {v}" for k, v in tied.items())}])], ignore_index=True)
    assert wins["Wins_MAPE"].sum() == n
    tables["tab4_2_wins"] = wins

    by_group = per_material_frame.groupby("Group")[[f"{m}_MAPE" for m in MODELS]].mean().loc[config.GROUP_ORDER].reset_index()
    by_group.insert(1, "Materials", [int((per_material_frame["Group"] == g).sum()) for g in config.GROUP_ORDER])
    tables["tab4_3_by_group"] = by_group
    tables["tab4_4_by_horizon"] = pd.DataFrame({h: mape_table(table[table["h"] == h]) for h in (1, 2, 3)}).T.rename_axis("Horizon_months").reset_index()
    by_origin = pd.DataFrame({o: mape_table(table[table["origin"] == o]) for o in sorted(table["origin"].unique())}).T.rename_axis("Origin").reset_index()
    tables["tab4_5_by_origin"] = by_origin.assign(Origin=by_origin["Origin"].dt.strftime("%Y-%m"))
    tables["tabB_1_per_material"] = per_material_frame
    return tables


# =====================================================================================================================
# Run
# =====================================================================================================================

def evaluate(forecasts, output_dir=config.METRICS_DIR, table_path=os.path.join(config.PREDICTIONS_DIR, "predictions_three_models.csv")):
    """Score the forecasts and write the metric tables. Returns the evaluation table."""
    os.makedirs(output_dir, exist_ok=True)
    grid = data_processing.load_evaluation_grid()
    prices = data_processing.load_prices()
    materials = data_processing.load_materials()
    family_of = dict(zip(materials["material"], materials["family"]))

    table, seed_rows = assemble(forecasts, grid, prices)
    check_evaluation_table(table)
    high_volatility, threshold = high_volatility_flags(table, prices)
    table["high_vol"] = high_volatility
    overall, by_horizon, by_material, by_family, by_origin, high_vol = metric_tables(table, family_of, high_volatility)
    per_seed, seed_summary = seed_variability(seed_rows, table)

    def path(name):
        return os.path.join(output_dir, name)

    os.makedirs(os.path.dirname(table_path), exist_ok=True)
    table.to_csv(table_path, index=False, date_format="%Y-%m-%d")
    overall.rename_axis("model").reset_index().to_csv(path("metrics_overall.csv"), index=False)
    by_horizon.to_csv(path("metrics_by_horizon.csv"), index=False)
    by_material.to_csv(path("metrics_by_material.csv"), index=False)
    by_family.to_csv(path("metrics_by_family.csv"), index=False)
    by_origin.to_csv(path("metrics_by_origin.csv"), index=False, date_format="%Y-%m")
    high_vol.rename_axis("model").reset_index().to_csv(path("metrics_high_volatility.csv"), index=False)
    threshold.rename("q80_abs_dlogP_before_2022-06").rename_axis("material").reset_index().to_csv(path("high_vol_thresholds.csv"), index=False)
    per_seed.to_csv(path("neural_seed_metrics.csv"), index=False)
    seed_summary.to_csv(path("neural_seed_variability.csv"), index=False)
    for name, frame in chapter4_tables(table, materials).items():
        frame.round(3).to_csv(path(f"{name}.csv"), index=False)
    print(overall[["MAPE", "MAE", "RMSE"]].round(3).to_string())
    return table
