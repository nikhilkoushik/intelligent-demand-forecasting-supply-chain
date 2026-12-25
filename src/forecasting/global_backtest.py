"""Full-population direct LightGBM development backtest."""

import gc
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.forecasting.baseline_engine import (
    generate_baselines,
    evaluate_forecast,
)

from src.forecasting.intermittent_models import (
    generate_intermittent_forecasts,
)

from src.forecasting.demand_segmentation import (
    classify_demand,
)

from src.forecasting.global_features import (
    FEATURE_NAMES,
    CATEGORICAL_FEATURES,
    make_features,
    training_offsets,
    prediction_offsets,
)


ORIGINS = (1773, 1801, 1829, 1857)
HORIZON = 28
SERIES_COUNT = 30490

KEYS = [
    "store_id",
    "item_id",
    "dept_id",
    "cat_id",
]


def load_development_data(
    last_day=None,
    calendar_end=None,
    include_metadata=False,
):

    if last_day is None:
        last_day = max(ORIGINS) + HORIZON

    if not 1 <= last_day <= 1913:
        raise ValueError("Sales history cutoff violation")

    if calendar_end is None:
        calendar_end = last_day

    days = [
        f"d_{i}"
        for i in range(1, last_day + 1)
    ]

    sales = np.empty(
        (SERIES_COUNT, last_day),
        dtype=np.float32,
    )

    metadata_parts = []
    position = 0

    reader = pd.read_csv(
        "data/raw/sales_train_validation.csv",
        usecols=KEYS + days,
        dtype={day: np.float32 for day in days},
        chunksize=512,
    )

    for chunk in reader:

        end = position + len(chunk)

        if end > SERIES_COUNT:
            raise ValueError("Unexpected series count")

        values = chunk[days].to_numpy()

        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or (values != np.floor(values)).any()
        ):
            raise ValueError("Invalid sales quantities")

        sales[position:end] = values

        metadata_parts.append(chunk[KEYS].copy())

        position = end

    if position != SERIES_COUNT:
        raise ValueError("Incomplete sales population")

    metadata = pd.concat(
        metadata_parts,
        ignore_index=True,
    )

    if metadata.isna().any().any():
        raise ValueError("Missing product metadata")

    if metadata.duplicated(
        ["store_id", "item_id"]
    ).any():
        raise ValueError("Duplicate series")

    codes = np.column_stack([
        pd.factorize(
            metadata[column],
            sort=True,
        )[0]
        for column in KEYS
    ])

    raw_calendar = pd.read_csv(
        "data/raw/calendar.csv"
    ).set_index("d")

    if not raw_calendar.index.is_unique:
        raise ValueError("Duplicate calendar days")

    calendar_days = [
        f"d_{i}"
        for i in range(1, calendar_end + 1)
    ]

    raw_calendar = raw_calendar.loc[calendar_days]

    calendar = np.column_stack([
        raw_calendar["wday"],
        raw_calendar["month"],
        (
            raw_calendar["event_name_1"].notna()
            | raw_calendar["event_name_2"].notna()
        ).astype(int),
    ]).astype(np.float32)

    if include_metadata:
        return sales, codes, calendar, metadata

    return sales, codes, calendar


def fit_model(history, codes, calendar):

    origin = history.shape[1]

    distances = (
        28, 56, 84, 112, 140, 168,
        196, 224, 364, 392, 420, 448,
    )

    feature_parts = []
    label_parts = []

    for distance in distances:

        training_origin = origin - distance

        if training_origin + HORIZON > origin:
            raise RuntimeError("Training cutoff violation")

        offsets = training_offsets(
            len(history),
            training_origin,
        )

        features = make_features(
            history[:, :training_origin],
            codes,
            calendar,
            offsets,
        )

        labels = history[
            np.arange(len(history))[:, None],
            training_origin + offsets,
        ].ravel()

        feature_parts.append(features)
        label_parts.append(labels)

    X = np.concatenate(feature_parts)
    y = np.concatenate(label_parts)

    del feature_parts, label_parts
    gc.collect()

    print(
        f"Training examples: {len(y):,}",
        flush=True,
    )

    start = perf_counter()

    model = lgb.LGBMRegressor(
        objective="poisson",
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=100,
        max_bin=63,
        random_state=42,
        deterministic=True,
        force_col_wise=True,
        n_jobs=4,
        verbosity=-1,
    )

    model.fit(
        X,
        y,
        feature_name=FEATURE_NAMES,
        categorical_feature=CATEGORICAL_FEATURES,
    )

    elapsed = perf_counter() - start

    del X, y
    gc.collect()

    return model, elapsed


def main():

    sales, codes, calendar = load_development_data()

    records = []
    timings = []

    for origin in ORIGINS:

        print(
            f"\n===== ORIGIN d_{origin} =====",
            flush=True,
        )

        history = sales[:, :origin]
        actual = sales[:, origin:origin + HORIZON]

        model, fit_seconds = fit_model(
            history,
            codes,
            calendar,
        )

        start = perf_counter()

        ml_prediction = np.empty_like(
            actual,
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

            prediction = model.predict(
                pd.DataFrame(
                    X,
                    columns=FEATURE_NAMES,
                )
            )

            ml_prediction[left:right] = (
                prediction.reshape(-1, HORIZON)
            )

        predict_seconds = perf_counter() - start

        start = perf_counter()

        forecasts = generate_baselines(
            history[:, -180:]
        )

        forecasts.update(
            generate_intermittent_forecasts(
                history[:, -180:]
            )
        )

        statistical_seconds = perf_counter() - start

        forecasts["global_lightgbm"] = ml_prediction

        segments = classify_demand(history).labels

        scopes = {
            "all": np.ones(len(history), dtype=bool)
        }

        scopes.update({
            segment: segments == segment
            for segment in np.unique(segments)
        })

        for name, forecast in forecasts.items():

            for scope, mask in scopes.items():

                metrics = evaluate_forecast(
                    actual[mask],
                    forecast[mask],
                )

                records.append({
                    "origin": origin,
                    "segment": scope,
                    "model": name,
                    "series_count": int(mask.sum()),
                    "actual_units": metrics.actual_units,
                    "absolute_error": metrics.absolute_error,
                    "signed_error": metrics.signed_error,
                    "horizon_absolute_error": (
                        metrics.horizon_absolute_error
                    ),
                    "observations": metrics.observations,
                })

            metrics = evaluate_forecast(actual, forecast)

            print(
                f"{name:24s}"
                f" Daily WAPE={metrics.daily_wape_pct:.4f}%"
                f" | 28-day WAPE={metrics.horizon_wape_pct:.4f}%",
                flush=True,
            )

        timings.append({
            "origin": origin,
            "training_seconds": fit_seconds,
            "ml_inference_seconds": predict_seconds,
            "all_seven_statistical_seconds": (
                statistical_seconds
            ),
        })

        print(
            f"Training: {fit_seconds:.2f}s | "
            f"ML inference: {predict_seconds:.2f}s | "
            f"Statistical models: {statistical_seconds:.2f}s"
        )

        del model, forecasts, ml_prediction
        gc.collect()

    raw = pd.DataFrame(records)

    pooled = raw.groupby(
        ["segment", "model"],
        as_index=False,
    ).sum(numeric_only=True)

    denominator = pooled["actual_units"].replace(
        0, np.nan
    )

    pooled["daily_WAPE"] = (
        100 * pooled["absolute_error"] / denominator
    )

    pooled["horizon_WAPE"] = (
        100 * pooled["horizon_absolute_error"]
        / denominator
    )

    pooled["bias"] = (
        100 * pooled["signed_error"] / denominator
    )

    columns = [
        "model",
        "daily_WAPE",
        "horizon_WAPE",
        "bias",
    ]

    for segment in sorted(pooled["segment"].unique()):

        print(f"\n===== {segment.upper()} =====")

        print(
            pooled.loc[
                pooled["segment"] == segment,
                columns,
            ].sort_values(
                "horizon_WAPE"
            ).round(4).to_string(index=False)
        )

    output = Path("artifacts/production")
    output.mkdir(parents=True, exist_ok=True)

    raw.to_csv(
        output / "global_development_folds.csv",
        index=False,
    )

    pooled.to_csv(
        output / "global_development_metrics.csv",
        index=False,
    )

    pd.DataFrame(timings).to_csv(
        output / "global_development_timings.csv",
        index=False,
    )

    print("\n===== EXECUTION TIMINGS =====")
    print(pd.DataFrame(timings).round(3).to_string(index=False))

    print("\nDevelopment backtest completed.")


if __name__ == "__main__":
    main()
