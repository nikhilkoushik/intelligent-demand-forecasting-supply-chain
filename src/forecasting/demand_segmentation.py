"""Classify observed demand patterns as of a forecast origin."""

from dataclasses import dataclass

import numpy as np

from src.forecasting.baseline_engine import validate_matrix


@dataclass(frozen=True)
class DemandSegments:
    labels: np.ndarray
    adi: np.ndarray
    cv_squared: np.ndarray
    positive_days: np.ndarray
    observed_age_days: np.ndarray


def classify_demand(
    history,
    lookback=180,
    adi_threshold=1.32,
    cv_squared_threshold=0.49,
    min_history=28,
):
    history = validate_matrix(history, "history")

    if type(lookback) is not int or lookback < 2:
        raise ValueError("Invalid lookback")

    if type(min_history) is not int:
        raise ValueError("Invalid minimum history")

    if not 2 <= min_history <= lookback:
        raise ValueError("Invalid minimum history")

    if (
        not np.isfinite(adi_threshold)
        or adi_threshold <= 0
        or not np.isfinite(cv_squared_threshold)
        or cv_squared_threshold < 0
    ):
        raise ValueError("Invalid segmentation thresholds")

    positive_history = history > 0

    ever_sold = positive_history.any(axis=1)

    first_sale = positive_history.argmax(axis=1)

    age = np.where(
        ever_sold,
        history.shape[1] - first_sale,
        0,
    )

    recent = history[:, -lookback:]

    positive = recent > 0

    count = positive.sum(axis=1)

    effective_days = np.minimum(
        age,
        recent.shape[1],
    )

    adi = np.divide(
        effective_days,
        count,
        out=np.full(len(history), np.nan),
        where=count > 0,
    )

    mean = np.divide(
        recent.sum(axis=1),
        count,
        out=np.zeros(len(history)),
        where=count > 0,
    )

    squared_deviations = np.where(
        positive,
        (recent - mean[:, None]) ** 2,
        0,
    ).sum(axis=1)

    variance = np.divide(
        squared_deviations,
        count,
        out=np.zeros(len(history)),
        where=count > 0,
    )

    cv_squared = np.divide(
        variance,
        mean ** 2,
        out=np.full(len(history), np.nan),
        where=(mean > 0) & (count >= 2),
    )

    labels = np.full(
        len(history),
        "insufficient_evidence",
        dtype="U32",
    )

    labels[~ever_sold] = "no_observed_sales"

    labels[
        ever_sold & (count == 0)
    ] = "no_recent_sales"

    labels[
        ever_sold
        & (count > 0)
        & (effective_days < min_history)
    ] = "short_observed_history"

    eligible = (
        ever_sold
        & (effective_days >= min_history)
        & (count >= 2)
    )

    frequent = adi < adi_threshold
    stable = cv_squared < cv_squared_threshold

    labels[
        eligible & frequent & stable
    ] = "smooth"

    labels[
        eligible & frequent & ~stable
    ] = "erratic"

    labels[
        eligible & ~frequent & stable
    ] = "intermittent"

    labels[
        eligible & ~frequent & ~stable
    ] = "lumpy"

    return DemandSegments(
        labels=labels,
        adi=adi,
        cv_squared=cv_squared,
        positive_days=count,
        observed_age_days=age,
    )
