"""Selective execution of frozen forecasting routes."""

import numpy as np
import pandas as pd

from src.forecasting.baseline_engine import (
    generate_baselines,
    validate_matrix,
)

from src.forecasting.demand_segmentation import (
    classify_demand,
)

from src.forecasting.intermittent_models import (
    generate_intermittent_forecasts,
)

from src.forecasting.global_features import (
    FEATURE_NAMES,
    make_features,
    prediction_offsets,
)


def predict_ml(model, history, codes, calendar):

    output = np.empty(
        (len(history), 28),
        dtype=np.float64,
    )

    for left in range(0, len(history), 2048):

        right = min(left + 2048, len(history))

        X = make_features(
            history[left:right],
            codes[left:right],
            calendar,
            prediction_offsets(right - left),
        )

        output[left:right] = model.predict(
            pd.DataFrame(
                X,
                columns=FEATURE_NAMES,
            )
        ).reshape(-1, 28)

    return validate_matrix(output, "ML forecast")


def forecast_hybrid(
    history,
    codes,
    calendar,
    policy,
    model=None,
):

    segments = classify_demand(history).labels

    models = np.empty(len(history), dtype="U32")

    review = np.zeros(len(history), dtype=bool)

    forecasts = np.full(
        (len(history), 28),
        np.nan,
    )

    routes = policy["routes"]

    for segment in np.unique(segments):

        if segment not in routes:
            raise ValueError(
                f"Missing routing policy: {segment}"
            )

        mask = segments == segment

        route = routes[segment]

        if type(route["review_required"]) is not bool:
            raise ValueError("Invalid review flag")

        models[mask] = route["selected_model"]
        review[mask] = route["review_required"]

    for name in np.unique(models):

        mask = models == name

        selected_history = history[mask]

        if name == "global_lightgbm":

            if model is None:
                raise ValueError("ML model is required")

            forecast = predict_ml(
                model,
                selected_history,
                codes[mask],
                calendar,
            )

        elif name in ("tsb", "croston_sba"):

            forecast = generate_intermittent_forecasts(
                selected_history[:, -180:]
            )[name]

        elif name in (
            "mean_28",
            "mean_56",
            "weekday_mean_4weeks",
            "seasonal_naive_7",
        ):

            forecast = generate_baselines(
                selected_history[:, -180:]
            )[name]

        else:
            raise ValueError(
                f"Unsupported routing model: {name}"
            )

        forecasts[mask] = forecast

    validate_matrix(forecasts, "hybrid forecast")

    return forecasts, segments, models, review
