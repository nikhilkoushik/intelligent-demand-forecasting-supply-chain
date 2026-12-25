"""Empirical cumulative-sales prediction intervals."""

import numpy as np
import pandas as pd

from src.forecasting.baseline_engine import validate_matrix


HORIZONS = (7, 14, 28)
MIN_CALIBRATION_SERIES = 100


def calibrate_intervals(
    actual,
    predicted,
    segments,
    review,
):

    actual = validate_matrix(actual, "actual")
    predicted = validate_matrix(predicted, "predicted")

    if actual.shape != predicted.shape:
        raise ValueError("Calibration shape mismatch")

    if actual.shape[1] != 28:
        raise ValueError("Expected 28-day forecasts")

    segments = np.asarray(segments)
    review = np.asarray(review)

    if (
        segments.shape != (len(actual),)
        or review.shape != (len(actual),)
        or review.dtype != np.bool_
    ):
        raise ValueError("Invalid calibration metadata")

    rows = []

    for segment in np.unique(segments):

        mask = (
            (segments == segment)
            & ~review
        )

        count = int(mask.sum())

        if count < MIN_CALIBRATION_SERIES:
            continue

        for horizon in HORIZONS:

            observed = actual[
                mask, :horizon
            ].sum(axis=1)

            expected = predicted[
                mask, :horizon
            ].sum(axis=1)

            scale = np.maximum(expected, 1.0)

            residual = (
                observed - expected
            ) / scale

            low, high = np.quantile(
                residual,
                [0.05, 0.95],
            )

            rows.append({
                "segment": segment,
                "horizon": horizon,
                "calibration_series": count,
                "lower_residual": min(float(low), 0),
                "upper_residual": max(float(high), 0),
            })

    return pd.DataFrame(rows)


def apply_interval(point, lower_residual, upper_residual):

    point = np.asarray(point, dtype=float)

    if not np.isfinite(point).all() or (point < 0).any():
        raise ValueError("Invalid point forecast")

    if (
        not np.isfinite(lower_residual)
        or not np.isfinite(upper_residual)
        or lower_residual > 0
        or upper_residual < 0
    ):
        raise ValueError("Invalid interval residuals")

    scale = np.maximum(point, 1.0)

    lower = np.maximum(
        0,
        point + scale * lower_residual,
    )

    upper = (
        point + scale * upper_residual
    )

    return lower, upper
