"""Origin-safe features for direct multi-horizon forecasting."""

import numpy as np


FEATURE_NAMES = [
    "store_code",
    "item_code",
    "department_code",
    "category_code",
    "mean_7",
    "mean_28",
    "mean_56",
    "mean_90",
    "mean_180",
    "std_28",
    "zero_rate_28",
    "zero_rate_90",
    "recent_trend",
    "days_since_sale",
    "horizon",
    "weekday_mean",
    "sales_lag_364",
    "weekday",
    "month",
    "scheduled_event",
]

CATEGORICAL_FEATURES = [0, 1, 2, 3]


def make_features(history, codes, calendar, offsets):

    history = np.asarray(history)
    codes = np.asarray(codes)
    offsets = np.asarray(offsets)

    if history.ndim != 2:
        raise ValueError("History must be two-dimensional")

    n, origin = history.shape

    if origin < 364 or n == 0:
        raise ValueError("Insufficient historical data")

    if codes.shape != (n, 4):
        raise ValueError("Invalid series codes")

    if offsets.ndim != 2 or offsets.shape[0] != n:
        raise ValueError("Invalid forecast offsets")

    if (
        offsets.shape[1] == 0
        or not np.issubdtype(offsets.dtype, np.integer)
        or (offsets < 0).any()
        or (offsets >= 28).any()
    ):
        raise ValueError("Invalid forecast horizon")

    if calendar.shape[0] < origin + offsets.max() + 1:
        raise ValueError("Missing future calendar")

    rows = np.arange(n)[:, None]

    positive = history > 0

    days_since_sale = np.where(
        positive.any(axis=1),
        positive[:, ::-1].argmax(axis=1),
        origin,
    )

    weekly = history[:, -28:].reshape(
        n, 4, 7
    ).mean(axis=1)

    fixed = np.column_stack([
        codes,
        history[:, -7:].mean(axis=1),
        history[:, -28:].mean(axis=1),
        history[:, -56:].mean(axis=1),
        history[:, -90:].mean(axis=1),
        history[:, -180:].mean(axis=1),
        history[:, -28:].std(axis=1),
        (history[:, -28:] == 0).mean(axis=1),
        (history[:, -90:] == 0).mean(axis=1),
        (
            history[:, -7:].mean(axis=1)
            - history[:, -28:].mean(axis=1)
        ),
        days_since_sale,
    ]).astype(np.float32)

    width = offsets.shape[1]

    future_calendar = calendar[origin + offsets]

    features = np.column_stack([
        np.repeat(fixed, width, axis=0),
        (offsets + 1).ravel(),
        weekly[rows, offsets % 7].ravel(),
        history[
            rows,
            origin + offsets - 364,
        ].ravel(),
        future_calendar.reshape(-1, 3),
    ]).astype(np.float32)

    if features.shape[1] != len(FEATURE_NAMES):
        raise RuntimeError("Feature contract mismatch")

    if not np.isfinite(features).all():
        raise ValueError("Invalid forecast features")

    return features


def training_offsets(series_count, origin):

    phase = (
        np.arange(series_count) + origin // 28
    ) % 4

    return (
        phase[:, None]
        + 4 * np.arange(7)[None, :]
    )


def prediction_offsets(series_count):

    return np.broadcast_to(
        np.arange(28),
        (series_count, 28),
    )
