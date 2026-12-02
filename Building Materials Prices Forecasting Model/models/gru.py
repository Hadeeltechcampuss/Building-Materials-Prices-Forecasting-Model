"""Global GRU: one GRU network trained on all 38 materials at once (37 hidden units, 6,244 parameters)."""

from neuralforecast.models import GRU

import config
from models import recurrent


def build_model(seed):
    return recurrent.build_model(GRU, config.GRU_SETTINGS, seed)


def forecast(seed, origin, training_rows, origin_prices):
    """Train a new GRU with this seed on all data up to the origin and forecast 1 to 3 months ahead."""
    return recurrent.fit_and_forecast(GRU, config.GRU_SETTINGS, seed, origin, training_rows, origin_prices)
