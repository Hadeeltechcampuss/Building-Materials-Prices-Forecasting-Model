"""Global LSTM: one LSTM network trained on all 38 materials at once (32 hidden units, 6,209 parameters)."""

from neuralforecast.models import LSTM

import config
from models import recurrent


def build_model(seed):
    return recurrent.build_model(LSTM, config.LSTM_SETTINGS, seed)


def forecast(seed, origin, training_rows, origin_prices):
    """Train a new LSTM with this seed on all data up to the origin and forecast 1 to 3 months ahead."""
    return recurrent.fit_and_forecast(LSTM, config.LSTM_SETTINGS, seed, origin, training_rows, origin_prices)
