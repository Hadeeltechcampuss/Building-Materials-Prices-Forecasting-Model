"""ARIMA: a separate non-seasonal ARIMA for each material, estimated again at every forecast origin.

ARIMA uses only the material's own log price up to the origin, not the economic indicators. The statsmodels SARIMAX
class is used as the estimator with no seasonal part and no exogenous inputs, so the model is a plain ARIMA.
"""

import itertools
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import kpss

import config


def choose_d(log_price):
    """Differencing order from repeated KPSS tests, up to d = 2."""
    d, series = 0, log_price.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while d < config.ARIMA_MAX_D:
            values = series.dropna().to_numpy(float)
            if len(values) <= 12 or kpss(values, regression="c", nlags="auto")[1] >= config.ARIMA_KPSS_ALPHA:
                break
            series, d = series - series.shift(1), d + 1
    return d


def fit(log_price, order, trend):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(log_price, exog=None, order=order, seasonal_order=(0, 0, 0, 0), trend=trend,
                        enforce_stationarity=True, enforce_invertibility=True, simple_differencing=False)
        return model.fit(disp=False, maxiter=config.ARIMA_MAX_ITER)


def aicc(result, log_price):
    """Corrected Akaike information criterion."""
    k = result.params.shape[0]
    n = int(np.isfinite(np.asarray(log_price, float)).sum() - result.loglikelihood_burn)
    return float(-2 * result.llf + 2 * k + 2 * k * (k + 1) / max(n - k - 1, 1))


def select_model(log_price, d):
    """Choose p, q (0 to 3) and the trend with the lowest AICc. Orders that fail to estimate are skipped."""
    best = None
    for p, q, trend in itertools.product(config.ARIMA_P_Q, config.ARIMA_P_Q, config.ARIMA_TRENDS[d]):
        try:
            result = fit(log_price, (p, d, q), trend)
            score = aicc(result, log_price)
        except Exception:
            continue
        if np.isfinite(score) and (best is None or score < best[0]):
            best = (score, (p, d, q), trend, result)
    if best is None:
        raise RuntimeError("no ARIMA model could be estimated")
    return best


def forecast_material(history, origin):
    """Three-month forecast for one material, transformed back from log prices."""
    log_price = np.log(history)
    score, order, trend, result = select_model(log_price.to_numpy(float), choose_d(log_price))
    horizons = range(1, config.HORIZON + 1)
    return pd.DataFrame({"h": horizons, "target": [origin + pd.DateOffset(months=h) for h in horizons],
                         "Predicted": np.exp(np.asarray(result.forecast(config.HORIZON))),
                         "order": str(order), "trend": trend, "AICc": score})


def forecast(price_series, origin):
    """ARIMA forecasts for all materials at one origin. price_series: material -> price history up to the origin."""
    tables = [forecast_material(history, origin).assign(unique_id=material, origin=origin)
              for material, history in price_series.items()]
    columns = ["unique_id", "origin", "h", "target", "Predicted", "order", "trend", "AICc"]
    return pd.concat(tables, ignore_index=True)[columns]
