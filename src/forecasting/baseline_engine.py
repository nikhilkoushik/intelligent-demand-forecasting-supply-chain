"""Deterministic multi-horizon demand forecasting baselines."""

from dataclasses import dataclass
from math import isfinite

import numpy as np


def validate_matrix(values, name):
    matrix = np.asarray(values, dtype=np.float64)

    if matrix.ndim != 2 or min(matrix.shape) == 0:
        raise ValueError(f"{name} must be a nonempty 2D matrix")

    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains nonfinite values")

    if (matrix < 0).any():
        raise ValueError(f"{name} contains negative values")

    return matrix


def generate_baselines(history, horizon=28):
    """Generate forecasts using only historical observations."""

    history = validate_matrix(history, "history")

    if type(horizon) is not int or horizon <= 0:
        raise ValueError("Horizon must be a positive integer")

    if history.shape[1] < 56:
        raise ValueError("At least 56 historical days are required")

    series_count = history.shape[0]

    def repeat_week(pattern):
        repetitions = (horizon + 6) // 7

        return np.tile(
            pattern,
            (1, repetitions),
        )[:, :horizon]

    return {
        "zero": np.zeros((series_count, horizon)),

        "seasonal_naive_7": repeat_week(
            history[:, -7:]
        ),

        "mean_28": np.repeat(
            history[:, -28:].mean(axis=1)[:, None],
            horizon,
            axis=1,
        ),

        "mean_56": np.repeat(
            history[:, -56:].mean(axis=1)[:, None],
            horizon,
            axis=1,
        ),

        "weekday_mean_4weeks": repeat_week(
            history[:, -28:]
            .reshape(-1, 4, 7)
            .mean(axis=1)
        ),
    }


@dataclass(frozen=True)
class ForecastMetrics:
    actual_units: float
    absolute_error: float
    signed_error: float
    horizon_absolute_error: float
    observations: int

    @property
    def daily_wape_pct(self):
        if self.actual_units == 0:
            return None

        return 100 * self.absolute_error / self.actual_units

    @property
    def horizon_wape_pct(self):
        if self.actual_units == 0:
            return None

        return (
            100
            * self.horizon_absolute_error
            / self.actual_units
        )

    @property
    def bias_pct(self):
        if self.actual_units == 0:
            return None

        return 100 * self.signed_error / self.actual_units

    @property
    def daily_mae(self):
        return self.absolute_error / self.observations

    def __add__(self, other):
        if not isinstance(other, ForecastMetrics):
            return NotImplemented

        return ForecastMetrics(
            actual_units=self.actual_units + other.actual_units,
            absolute_error=self.absolute_error + other.absolute_error,
            signed_error=self.signed_error + other.signed_error,
            horizon_absolute_error=(
                self.horizon_absolute_error
                + other.horizon_absolute_error
            ),
            observations=self.observations + other.observations,
        )


def evaluate_forecast(actual, predicted):
    actual = validate_matrix(actual, "actual")
    predicted = validate_matrix(predicted, "predicted")

    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted shapes must match")

    errors = predicted - actual

    result = ForecastMetrics(
        actual_units=float(actual.sum()),
        absolute_error=float(np.abs(errors).sum()),
        signed_error=float(errors.sum()),
        horizon_absolute_error=float(
            np.abs(errors.sum(axis=1)).sum()
        ),
        observations=actual.size,
    )

    values = (
        result.actual_units,
        result.absolute_error,
        result.signed_error,
        result.horizon_absolute_error,
    )

    if not all(isfinite(value) for value in values):
        raise ValueError("Nonfinite evaluation result")

    return result
