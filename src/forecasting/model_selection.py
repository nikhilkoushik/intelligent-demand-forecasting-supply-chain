"""Development-only forecasting model-selection policy."""

import pandas as pd
import numpy as np


DEVELOPMENT_ORIGINS = (
    1773, 1801, 1829, 1857
)

STATISTICAL_MODELS = (
    "mean_28",
    "tsb",
    "mean_56",
    "weekday_mean_4weeks",
    "croston_sba",
    "seasonal_naive_7",
)

MIN_ML_IMPROVEMENT_PP = 1.0
MIN_ML_FOLD_WINS = 3


def pooled_horizon_wape(rows):

    actual = rows["actual_units"].sum()

    if actual <= 0:
        raise ValueError("Undefined WAPE")

    return float(
        100
        * rows["horizon_absolute_error"].sum()
        / actual
    )


def choose_model(rows):

    expected_models = set(
        STATISTICAL_MODELS
    ) | {"global_lightgbm"}

    if rows.duplicated(["model", "origin"]).any():
        raise ValueError("Duplicate evaluation records")

    if not expected_models.issubset(
        set(rows["model"])
    ):
        raise ValueError("Missing candidate model")

    for model in expected_models:

        subset = rows.loc[
            rows["model"] == model
        ]

        if set(subset["origin"]) != set(
            DEVELOPMENT_ORIGINS
        ):
            raise ValueError("Incomplete development folds")

    columns = [
        "actual_units",
        "observations",
        "series_count",
        "horizon_absolute_error",
    ]

    values = rows[columns].to_numpy(
        dtype=float
    )

    if (
        not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError("Invalid evaluation metrics")

    for column in [
        "actual_units",
        "observations",
        "series_count",
    ]:

        if (
            rows.groupby("origin")[column]
            .nunique()
            .gt(1)
            .any()
        ):
            raise ValueError(
                "Candidate populations do not match"
            )

    best_statistical = min(
        STATISTICAL_MODELS,
        key=lambda name: pooled_horizon_wape(
            rows.loc[rows["model"] == name]
        ),
    )

    statistical = rows.loc[
        rows["model"] == best_statistical
    ].set_index("origin").sort_index()

    ml = rows.loc[
        rows["model"] == "global_lightgbm"
    ].set_index("origin").sort_index()

    statistical_wape = pooled_horizon_wape(
        statistical
    )

    ml_wape = pooled_horizon_wape(ml)

    improvement = statistical_wape - ml_wape

    fold_wins = int((
        ml["horizon_absolute_error"]
        < statistical["horizon_absolute_error"]
    ).sum())

    use_ml = (
        improvement >= MIN_ML_IMPROVEMENT_PP
        and fold_wins >= MIN_ML_FOLD_WINS
    )

    return {
        "selected_model": (
            "global_lightgbm"
            if use_ml
            else best_statistical
        ),
        "best_statistical_model": best_statistical,
        "statistical_wape": statistical_wape,
        "ml_wape": ml_wape,
        "ml_improvement_pp": improvement,
        "ml_fold_wins": fold_wins,
        "review_required": False,
        "reason": (
            "ml_improvement_gate_passed"
            if use_ml
            else "statistical_model_preferred"
        ),
    }


def build_routes(folds):

    routes = {}

    for segment in [
        "smooth",
        "erratic",
        "intermittent",
        "lumpy",
    ]:

        routes[segment] = choose_model(
            folds.loc[
                folds["segment"] == segment
            ]
        )

    review_models = {
        "short_observed_history": "tsb",
        "insufficient_evidence": "seasonal_naive_7",
        "no_recent_sales": "mean_28",
        "no_observed_sales": "mean_28",
    }

    for segment, model in review_models.items():

        routes[segment] = {
            "selected_model": model,
            "review_required": True,
            "reason": "insufficient_sales_evidence",
        }

    return routes
