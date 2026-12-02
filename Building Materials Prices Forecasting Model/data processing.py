"""Data reading, cleaning and preparation.

1. Read the raw GASTAT material prices and the four economic indicators.
2. Add the six documented GASTAT values that are missing from the workbook.
3. Build the monthly price table, the monthly log returns and the indicator changes.
4. Build the panel used by the LSTM and GRU.
5. Prepare the inputs of each model at a forecast origin, using only data up to that origin.

Nothing is filled forward or backward. A missing month stays missing, and the models handle it explicitly.
"""

import hashlib
import os

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

import config

PROCESSED_FILES = ["materials", "prices", "missing", "returns", "exog_levels", "exog_features",
                   "duplicates_merged", "corrections_applied", "neural_panel"]
NEURAL_PANEL_COLUMNS = ["unique_id", "ds", "y"] + config.EXOG + [config.MISSING_INDICATOR, "available_mask"]
SAUDI_WORKING_DAY = pd.offsets.CustomBusinessDay(weekmask="Sun Mon Tue Wed Thu")


# =====================================================================================================================
# Raw files
# =====================================================================================================================

def _to_number(values):
    return pd.to_numeric(values.astype(str).str.replace(",", "").str.replace("%", ""), errors="coerce")


def read_material_names():
    names = pd.read_excel(config.NAMES_WORKBOOK)
    return names.iloc[:, 0].dropna().astype(str).str.strip().tolist()


def read_material_prices():
    """Long table of the workbook rows. Duplicate rows are kept here and checked later."""
    source = pd.read_excel(config.MATERIAL_WORKBOOK, sheet_name=config.MATERIAL_SHEET)
    return pd.DataFrame({
        "key": source["Material_EN"].astype(str).str.strip().str.lower(),
        "unit_raw": source["Unit"],
        "month": pd.to_datetime(source["Date"]).dt.to_period("M").dt.to_timestamp(),
        "day": pd.to_datetime(source["Date"]).dt.day,
        "price": pd.to_numeric(source["Price"], errors="coerce"),
    })


def read_brent():
    source = pd.read_excel(config.BRENT_FILE)
    stored = pd.to_datetime(source["Date"])
    # The workbook stores the month in the day field. Reading the date as stored would shift prices in time.
    month = pd.to_datetime(dict(year=stored.dt.year, month=stored.dt.day, day=1))
    series = pd.Series(_to_number(source["Price"]).to_numpy(float) * config.USD_TO_SAR, index=month, name="brent_oil_price")
    if series.index.duplicated().any():
        raise ValueError("Brent: duplicated month")
    return series.sort_index()


def _read_monthly_csv(path, name, factor):
    source = pd.read_csv(path)
    dates = pd.to_datetime(source["Date"], format="%m/%d/%Y")
    if (dates.dt.day != 1).any():
        raise ValueError(f"{name}: monthly values dated on the first day of the month expected")
    series = pd.Series(_to_number(source["Price"]).to_numpy(float) * factor,
                       index=dates.dt.to_period("M").dt.to_timestamp(), name=name)
    if series.index.duplicated().any():
        raise ValueError(f"{name}: duplicated month")
    return series.sort_index()


def read_gold():
    return _read_monthly_csv(config.GOLD_FILE, "gold_price", config.USD_TO_SAR)


def read_tasi():
    return _read_monthly_csv(config.TASI_FILE, "tasi_price", 1.0)


def read_fed_rate():
    source = pd.read_excel(config.FED_FILE)
    source.columns = ["date", "fed_rate"]
    months = pd.to_datetime(source["date"]).dt.to_period("M").dt.to_timestamp()
    return pd.Series(source["fed_rate"].to_numpy(float), index=months, name="fed_rate").sort_index()


def read_indicator_levels():
    """Monthly levels of the four indicators (Brent and gold in SAR). A missing month stops the build."""
    levels = pd.concat([read_brent(), read_gold(), read_tasi(), read_fed_rate()], axis=1)
    levels = levels.reindex(pd.date_range(config.START, config.CUT, freq="MS"))
    if levels.isna().any().any():
        raise ValueError(f"indicator value missing: {levels[levels.isna().any(axis=1)].index.tolist()}")
    levels.index.name = "month"
    return levels


def apply_corrections(source, names):
    """Add the six documented GASTAT values that are absent from the workbook. A correction never overwrites a price."""
    corrections = pd.read_csv(config.CORRECTIONS_FILE, parse_dates=["month"])
    known = {name.strip().lower(): name for name in names}
    added = []
    for row in corrections.itertuples():
        key = row.material.strip().lower()
        if key not in known or known[key] != row.material:
            raise ValueError(f"{row.correction_id}: unknown material '{row.material}'")
        rows = source[source["key"] == key]
        if ((rows["month"] == row.month) & rows["price"].notna()).any():
            raise ValueError(f"{row.correction_id}: {row.material} {row.month:%Y-%m} is already observed")
        units = {str(unit).replace(" ", "").lower() for unit in rows["unit_raw"].dropna()}
        if units != {str(row.unit).replace(" ", "").lower()}:
            raise ValueError(f"{row.correction_id}: unit differs from the source")
        added.append({"key": key, "unit_raw": row.unit, "month": row.month, "day": 1, "price": float(row.price)})
    return pd.concat([source, pd.DataFrame(added)], ignore_index=True), corrections


# =====================================================================================================================
# Processed tables
# =====================================================================================================================

def material_family(name):
    """Fixed material families, assigned from the material name only."""
    if "Reinforcing Iron" in name:
        return "Reinforcing iron"
    if "Electrical cables" in name or "lectrical wires" in name:
        return "Copper cables/wires"
    if "Concrete" in name:
        return "Ready-mix concrete"
    if "Cement" in name:
        return "Cement"
    if "Block" in name:
        return "Concrete blocks"
    if "Wood" in name:
        return "Wood"
    if "Sand" in name:
        return "Sand"
    return "Other"


def _normalise_unit(unit):
    return str(unit).replace(" ", "").lower() if pd.notna(unit) else np.nan


def material_tables(source, names, calendar):
    """Material list, monthly price table on a full calendar, and a record of merged duplicate rows."""
    materials, prices, duplicates = [], [], []
    for name in names:
        key = name.strip().lower()
        rows = source[source["key"] == key]
        if rows.empty:
            raise ValueError(f"{name}: not in the source workbook")
        by_month = rows.groupby("month")["price"]
        conflicts = by_month.nunique()[by_month.nunique() > 1]
        if len(conflicts):
            raise ValueError(f"{name}: conflicting duplicate months {conflicts.index.tolist()}")
        for month, count in by_month.size()[by_month.size() > 1].items():
            duplicates.append({"material": name, "month": month, "rows": int(count), "value": float(by_month.first()[month])})
        price = by_month.first().reindex(calendar)
        if (price.dropna() <= 0).any():
            raise ValueError(f"{name}: non-positive price")
        units = sorted({_normalise_unit(unit) for unit in rows["unit_raw"] if pd.notna(unit)})
        if len(units) != 1:
            raise ValueError(f"{name}: unit changes {units}")
        materials.append({"material": name, "key": key, "unit": units[0],
                          "unit_labels_raw": "; ".join(sorted({str(unit) for unit in rows["unit_raw"]})),
                          "family": material_family(name), "first_month": price.first_valid_index(),
                          "last_month": price.last_valid_index(), "observed_months": int(price.notna().sum()),
                          "calendar_months": len(calendar)})
        prices.append(pd.DataFrame({"material": name, "month": calendar, "price": price.to_numpy(float),
                                    "observed": price.notna().to_numpy()}))
    return pd.DataFrame(materials), pd.concat(prices, ignore_index=True), pd.DataFrame(duplicates)


def monthly_returns(prices):
    """Monthly log return, defined only when both adjacent calendar months are observed."""
    tables = []
    for name, group in prices.groupby("material", sort=False):
        price = group.set_index("month")["price"]
        previous = price.shift(1, freq="MS").reindex(price.index)
        log_return = np.log(price) - np.log(previous)
        reason = np.where(price.isna(), "price of month missing",
                          np.where(previous.isna() & (price.index > config.START), "price of previous month missing",
                                   np.where(price.index == config.START, "first month", "")))
        tables.append(pd.DataFrame({"material": name, "month": price.index, "log_return": log_return.to_numpy(float),
                                    "defined": log_return.notna().to_numpy(), "undefined_reason": reason}))
    return pd.concat(tables, ignore_index=True)


def indicator_changes(levels):
    """Monthly change of each indicator: log change for Brent, gold and TASI, plain difference for the Fed rate."""
    changes = pd.DataFrame(index=levels.index)
    for name in config.EXOG:
        previous = levels[name].shift(1, freq="MS").reindex(levels.index)
        changes[name] = (np.log(levels[name]) - np.log(previous)) if name in config.LOG_EXOG else (levels[name] - previous)
    return changes


def neural_panel(returns, changes):
    """Panel for the LSTM and GRU: one row per material and month from Feb 2013.

    y is the monthly log return. When the return is undefined (missing price), y is a placeholder 0,
    available_mask is 0 and the missing-value indicator is 1.
    """
    returns = returns[(returns["month"] > config.START) & (returns["month"] <= config.CUT)]
    changes = changes.rename(columns={"month": "ds"})
    panel = pd.DataFrame({"unique_id": returns["material"].to_numpy(), "ds": returns["month"].to_numpy(),
                          "y": np.where(returns["defined"], returns["log_return"], 0.0),
                          "available_mask": returns["defined"].astype(float).to_numpy(),
                          config.MISSING_INDICATOR: (~returns["defined"]).astype(float).to_numpy()})
    panel = panel.merge(changes, on="ds", how="left", validate="many_to_one")
    if panel[["y"] + config.EXOG].isna().any().any():
        raise ValueError("the panel must be finite")
    return panel.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def build_dataset():
    names = read_material_names()
    source = read_material_prices()
    source = source[source["month"] <= config.CUT]
    source, corrections = apply_corrections(source, names)
    calendar = pd.date_range(config.START, config.CUT, freq="MS")
    materials, prices, duplicates = material_tables(source, names, calendar)
    levels = read_indicator_levels()
    returns = monthly_returns(prices)
    changes = indicator_changes(levels).reset_index()
    return {"materials": materials, "prices": prices,
            "missing": prices[~prices["observed"]][["material", "month"]].reset_index(drop=True),
            "returns": returns, "exog_levels": levels.reset_index(), "exog_features": changes,
            "duplicates_merged": duplicates, "corrections_applied": corrections,
            "neural_panel": neural_panel(returns, changes)}


def _sha256(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def verify_processed_data(folder=config.PROCESSED_DIR):
    """Compare the processed files with the checksums of the data used in the thesis."""
    with open(config.PROCESSED_CHECKSUMS) as handle:
        recorded = {name: digest for digest, name in (line.split() for line in handle if line.strip())}
    different = [name for name, digest in recorded.items() if _sha256(os.path.join(folder, name)) != digest]
    if different:
        raise SystemExit(f"processed data differs from the thesis data: {different}")
    return len(recorded)


def write_processed_data(folder=config.PROCESSED_DIR):
    os.makedirs(folder, exist_ok=True)
    tables = build_dataset()
    for name in PROCESSED_FILES:
        tables[name].to_csv(os.path.join(folder, f"{name}.csv"), index=False, date_format="%Y-%m-%d", float_format="%.12g")
    checked = verify_processed_data(folder)
    print(f"{len(tables['materials'])} materials, {len(tables['neural_panel'])} panel rows; "
          f"{checked} files identical to the thesis data")


# =====================================================================================================================
# Loading the processed data
# =====================================================================================================================

def load_prices():
    return pd.read_csv(os.path.join(config.PROCESSED_DIR, "prices.csv"), parse_dates=["month"])


def load_materials():
    return pd.read_csv(os.path.join(config.PROCESSED_DIR, "materials.csv"))


def load_neural_panel():
    return pd.read_csv(os.path.join(config.PROCESSED_DIR, "neural_panel.csv"), parse_dates=["ds"])


def load_evaluation_grid():
    grid = pd.read_csv(config.EVALUATION_GRID_FILE, parse_dates=["origin", "target"])
    if len(grid) != config.N_EVALUATION_ROWS or not grid["valid"].all() or grid["target"].max() > config.CUT:
        raise ValueError("unexpected evaluation grid")
    return grid


# =====================================================================================================================
# Model inputs at a forecast origin
# =====================================================================================================================

def check_availability(origin):
    """Every input month up to origin M must be published by the forecast date, the publication date of P(M)."""
    first_day_after = origin + pd.DateOffset(months=1)
    end_of_month = first_day_after - pd.Timedelta(days=1)
    forecast_date = SAUDI_WORKING_DAY.rollforward(end_of_month + pd.Timedelta(days=config.PRICE_PUBLICATION_LAG_DAYS))
    published = {"brent_oil_price": first_day_after, "gold_price": first_day_after, "tasi_price": first_day_after,
                 "fed_rate": first_day_after + BDay(0), "Price": forecast_date}
    late = [name for name, date in published.items() if date > forecast_date]
    if late:
        raise RuntimeError(f"data leakage: {late} of {origin:%Y-%m} not published by {forecast_date:%Y-%m-%d}")
    return forecast_date


def origin_prices(prices, origin):
    """P(origin) of every material: the only price level the neural models receive."""
    values = prices[prices["month"] == origin].set_index("material")["price"].to_dict()
    if len(values) != config.N_MATERIALS:
        raise ValueError("origin prices incomplete")
    return values


def neural_training_rows(panel, origin):
    """Panel rows up to the origin (expanding window). Every series must end at the origin."""
    rows = panel[panel["ds"] <= origin][NEURAL_PANEL_COLUMNS].copy()
    last_month = rows.groupby("unique_id")["ds"].max()
    if not (last_month == origin).all():
        raise ValueError(f"series not ending at the origin: {last_month[last_month != origin].to_dict()}")
    return rows


def arima_price_series(prices, origin):
    """For each material, its monthly price history up to the origin, on a full monthly calendar.

    Later values are removed before anything else, so they cannot affect any step of the ARIMA model.
    """
    series = {}
    for material, rows in prices[prices["month"] <= origin].groupby("material"):
        price = rows.set_index("month")["price"].sort_index()
        if price.index.max() != origin or pd.isna(price.iloc[-1]):
            raise ValueError(f"{material}: the price at the forecast origin is missing")
        history = price[price.index <= origin]
        series[material] = history.reindex(pd.date_range(history.index.min(), origin, freq="MS"))
    return series
