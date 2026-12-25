"""Vectorized intermittent-demand forecasting baselines."""

import numpy as np

from src.forecasting.baseline_engine import validate_matrix


def generate_intermittent_forecasts(
    history,
    horizon=28,
    alpha=0.1,
    beta=0.1,
):
    history = validate_matrix(history, "history")

    if type(horizon) is not int or horizon <= 0:
        raise ValueError("Invalid forecast horizon")

    if not 0 < alpha <= 1 or not 0 < beta <= 1:
        raise ValueError("Invalid smoothing parameters")

    n = history.shape[0]

    size = np.zeros(n)
    interval = np.ones(n)
    elapsed = np.zeros(n)

    probability = np.zeros(n)
    tsb_size = np.zeros(n)

    initialized = np.zeros(n, dtype=bool)

    for day in range(history.shape[1]):

        actual = history[:, day]

        occurred = actual > 0

        elapsed += 1

        first_event = occurred & ~initialized
        subsequent = occurred & initialized

        size[first_event] = actual[first_event]
        interval[first_event] = elapsed[first_event]

        size[subsequent] += alpha * (
            actual[subsequent] - size[subsequent]
        )

        interval[subsequent] += alpha * (
            elapsed[subsequent] - interval[subsequent]
        )

        tsb_size[first_event] = actual[first_event]

        probability[first_event] = (
            1.0 / elapsed[first_event]
        )

        probability[initialized] += beta * (
            occurred[initialized].astype(float)
            - probability[initialized]
        )

        tsb_size[subsequent] += alpha * (
            actual[subsequent] - tsb_size[subsequent]
        )

        initialized |= occurred

        elapsed[occurred] = 0

    sba = (1 - alpha / 2) * size / interval

    tsb = probability * tsb_size

    return {
        "croston_sba": np.repeat(
            sba[:, None], horizon, axis=1
        ),
        "tsb": np.repeat(
            tsb[:, None], horizon, axis=1
        ),
    }
