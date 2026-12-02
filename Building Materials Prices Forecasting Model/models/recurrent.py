"""Code shared by the Global LSTM and the Global GRU.

Both are global models: one set of weights is learned across the 38 materials. They are built on NeuralForecast 3.0.2
with an MLP decoder. The target is the monthly log return; the inputs are 12-month windows of the return, the four
indicator changes and the missing-value indicator.
"""

import numpy as np
import torch
from neuralforecast import NeuralForecast

import config


class MissingAwareNormalization:
    """Robust scaling of each training window that takes missing material prices into account.

    The scaling statistics use the input rows of the window only, so no future value enters them.
    The material return and the missing-value indicator are scaled over months with an observed price.
    The economic indicators keep their real values even in months where the material price is missing.
    After scaling, an imputed input return is set to zero.
    """

    def _normalization(self, windows, y_idx):
        temporal = windows["temporal"]                                 # [windows, time steps, channels, series]
        columns = windows["temporal_cols"]
        exog_columns = self._get_temporal_exogenous_cols(temporal_cols=columns)
        channels = np.append(y_idx, [columns.get_loc(c) for c in exog_columns])
        indicator = columns.get_loc(config.MISSING_INDICATOR)

        available = temporal[:, :, columns.get_loc("available_mask")].clone()
        imputed = temporal[:, :, indicator].clone() > 0.5
        observed_exog = torch.clamp(available + imputed.float(), max=1.0)
        if self.h > 0:                                                 # forecast rows never enter the statistics
            available[:, -self.h:] = 0.0
            observed_exog[:, -self.h:] = 0.0

        masks = [available if channel in (y_idx, indicator) else observed_exog for channel in channels]
        mask = torch.stack(masks, dim=2)
        temporal[:, :, channels] = self.scaler.transform(x=temporal[:, :, channels], mask=mask)

        inputs = temporal[:, : self.input_size, y_idx]
        temporal[:, : self.input_size, y_idx] = torch.where(imputed[:, : self.input_size], torch.zeros_like(inputs), inputs)
        windows["temporal"] = temporal
        return windows


def build_model(base_class, settings, seed):
    """No validation set and no early stopping: every model trains for the fixed 300 steps."""
    model_class = type(f"MissingAware{base_class.__name__}", (MissingAwareNormalization, base_class), {})
    model = model_class(h=config.HORIZON, hist_exog_list=config.EXOG + [config.MISSING_INDICATOR], scaler_type="robust",
                        random_seed=seed, alias="Model", enable_progress_bar=False, enable_model_summary=False,
                        logger=False, **settings)
    if model.hist_encoder.input_size != 1 + len(model.hist_exog_list):
        raise TypeError("unexpected encoder input size")
    return model


def check_settings(model, settings, seed):
    """The trained model must use exactly the configured settings."""
    different = {name: (getattr(model, name), value) for name, value in settings.items() if getattr(model, name) != value}
    if different or model.random_seed != seed or model.early_stop_patience_steps != -1 or model.num_lr_decays != -1:
        raise RuntimeError(f"model settings differ from the configuration: {different}")


def fit_and_forecast(base_class, settings, seed, origin, training_rows, origin_prices):
    """Train a new model on all rows up to the origin and forecast the next three months.

    A price forecast is the origin price multiplied by exp(cumulative predicted log return).
    """
    torch.set_num_threads(config.TORCH_THREADS)
    forecaster = NeuralForecast(models=[build_model(base_class, settings, seed)], freq="MS")
    forecaster.fit(df=training_rows, val_size=0)
    check_settings(forecaster.models[0], settings, seed)
    forecast = forecaster.predict()
    forecast = forecast.reset_index() if "unique_id" not in forecast.columns else forecast
    forecast = forecast.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    if not np.isfinite(forecast["Model"]).all():
        raise ValueError("non-finite forecast")

    forecast["h"] = (forecast["ds"].dt.year - origin.year) * 12 + forecast["ds"].dt.month - origin.month
    forecast["cum_return"] = forecast.groupby("unique_id")["Model"].cumsum()
    forecast["P_origin"] = forecast["unique_id"].map(origin_prices)
    forecast["Predicted"] = forecast["P_origin"] * np.exp(forecast["cum_return"])
    forecast["origin"] = origin
    forecast = forecast.rename(columns={"Model": "pred_return", "ds": "target"})
    return forecast[["unique_id", "origin", "h", "target", "pred_return", "cum_return", "P_origin", "Predicted"]]
