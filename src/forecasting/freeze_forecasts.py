"""Reproduce the historical forecasting experiment."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.forecasting.baseline_engine import (
    generate_baselines,
)

from src.forecasting.global_backtest import (
    load_development_data,
    fit_model,
)

from src.forecasting.hybrid_engine import (
    forecast_hybrid,
    predict_ml,
)

from src.forecasting.intermittent_models import (
    generate_intermittent_forecasts,
)

from src.forecasting.forecast_uncertainty import (
    calibrate_intervals,
    apply_interval,
)


POLICY_PATH = Path(
    "configs/model_selection_policy.json"
)

POLICY_SHA256 = (
    "7f6e805a25ae473b1b744ce974c85e9dd"
    "3063114c949e366e873e5a5c92e2a33"
)

REFERENCE_SHA256 = (
    "a8d37e94baec21d62475a26846e3d084"
    "e542fdd0e624a48c8ba420758f7a5217"
)

HISTORY = Path(
    "data/raw/sales_train_validation.csv"
)

CALENDAR = Path(
    "data/raw/calendar.csv"
)

KEYS = ["store_id", "item_id"]


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as source:

        for block in iter(
            lambda: source.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def load_policy():

    if sha256(POLICY_PATH) != POLICY_SHA256:
        raise ValueError("Frozen policy fingerprint mismatch")

    policy = json.loads(
        POLICY_PATH.read_text(encoding="utf-8")
    )

    if (
        policy["calibration_origin"] != 1885
        or policy["final_evaluation_origin"] != 1913
        or policy["forecast_target"] != "observed_sales_units"
        or policy["automatic_inventory_actions"] is not False
    ):
        raise ValueError("Invalid historical experiment policy")

    return policy


def compare_frame(
    name,
    rebuilt,
    reference,
    order,
):

    expected = (
        reference
        .sort_values(order)
        .reset_index(drop=True)
        .sort_index(axis=1)
    )

    actual = (
        rebuilt
        .sort_values(order)
        .reset_index(drop=True)
        .sort_index(axis=1)
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_dtype=False,
        check_exact=False,
        rtol=1e-9,
        atol=1e-9,
    )

    print(
        f"{name}: CONTENT PARITY PASS",
        flush=True,
    )


def compare_reference(
    reference,
    daily,
    intervals,
    calibration,
    catalog,
):

    manifest_path = reference / "manifest.json"

    if sha256(manifest_path) != REFERENCE_SHA256:
        raise ValueError("Unexpected reference manifest")

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    for name, expected_hash in manifest["artifacts"].items():

        if sha256(reference / name) != expected_hash:
            raise ValueError(
                f"Reference integrity failure: {name}"
            )

    compare_frame(
        "Daily forecasts",
        daily,
        pd.read_parquet(
            reference / "frozen_daily_forecasts.parquet"
        ),
        KEYS + ["day_number"],
    )

    compare_frame(
        "Prediction intervals",
        intervals,
        pd.read_parquet(
            reference / "frozen_prediction_intervals.parquet"
        ),
        KEYS + ["horizon_days"],
    )

    compare_frame(
        "Calibration parameters",
        calibration,
        pd.read_csv(
            reference / "calibration_parameters.csv"
        ),
        ["segment", "horizon"],
    )

    compare_frame(
        "Series catalog",
        catalog,
        pd.read_parquet(
            reference / "series_catalog.parquet"
        ),
        KEYS,
    )


def generate(output, reference=None):

    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {output}"
        )

    policy = load_policy()

    fingerprints = {
        str(HISTORY): sha256(HISTORY),
        str(CALENDAR): sha256(CALENDAR),
    }

    sales, codes, calendar, metadata = (
        load_development_data(
            last_day=1913,
            calendar_end=1941,
            include_metadata=True,
        )
    )

    print(
        "===== CALIBRATION ORIGIN d1885 =====",
        flush=True,
    )

    calibration_history = sales[:, :1885]

    calibration_model, calibration_seconds = fit_model(
        calibration_history,
        codes,
        calendar,
    )

    (
        calibration_prediction,
        calibration_segments,
        _,
        calibration_review,
    ) = forecast_hybrid(
        calibration_history,
        codes,
        calendar,
        policy,
        model=calibration_model,
    )

    calibration = calibrate_intervals(
        sales[:, 1885:1913],
        calibration_prediction,
        calibration_segments,
        calibration_review,
    )

    del calibration_model
    gc.collect()

    print(
        "===== FINAL FORECAST ORIGIN d1913 =====",
        flush=True,
    )

    model, training_seconds = fit_model(
        sales,
        codes,
        calendar,
    )

    start = perf_counter()

    forecasts, segments, models, review = (
        forecast_hybrid(
            sales,
            codes,
            calendar,
            policy,
            model=model,
        )
    )

    hybrid_seconds = perf_counter() - start

    start = perf_counter()

    full_ml = predict_ml(
        model,
        sales,
        codes,
        calendar,
    )

    full_ml_seconds = perf_counter() - start

    tsb = generate_intermittent_forecasts(
        sales[:, -180:]
    )["tsb"]

    mean_28 = generate_baselines(
        sales[:, -180:]
    )["mean_28"]

    count = len(metadata)

    daily = (
        metadata.loc[
            metadata.index.repeat(28)
        ]
        .reset_index(drop=True)
        .copy()
    )

    daily["forecast_origin"] = 1913

    daily["day_number"] = np.tile(
        np.arange(1914, 1942),
        count,
    )

    daily["segment"] = np.repeat(
        segments, 28
    )

    daily["model"] = np.repeat(
        models, 28
    )

    daily["review_required"] = np.repeat(
        review, 28
    )

    daily["predicted_units"] = forecasts.ravel()

    daily["full_ml_units"] = full_ml.ravel()

    daily["tsb_units"] = tsb.ravel()

    daily["mean_28_units"] = mean_28.ravel().astype(np.float32)

    interval_parts = []

    for horizon in (7, 14, 28):

        point = forecasts[:, :horizon].sum(
            axis=1
        )

        lower = np.full(count, np.nan)
        upper = np.full(count, np.nan)

        for segment in np.unique(segments):

            mask = (
                (segments == segment)
                & ~review
            )

            if not mask.any():
                continue

            parameters = calibration.loc[
                calibration["segment"].eq(segment)
                & calibration["horizon"].eq(horizon)
            ]

            if len(parameters) != 1:
                raise ValueError(
                    f"Missing calibration: {segment}/{horizon}"
                )

            row = parameters.iloc[0]

            lower[mask], upper[mask] = apply_interval(
                point[mask],
                row["lower_residual"],
                row["upper_residual"],
            )

        frame = metadata.copy()

        frame["forecast_origin"] = 1913
        frame["horizon_days"] = horizon
        frame["segment"] = segments
        frame["model"] = models
        frame["review_required"] = review
        frame["point_units"] = point
        frame["lower_units"] = lower
        frame["upper_units"] = upper

        interval_parts.append(frame)

    intervals = pd.concat(
        interval_parts,
        ignore_index=True,
    )

    catalog = metadata.copy()

    for position, name in enumerate([
        "store_code",
        "item_code",
        "department_code",
        "category_code",
    ]):

        catalog[name] = codes[:, position]

    if fingerprints != {
        str(HISTORY): sha256(HISTORY),
        str(CALENDAR): sha256(CALENDAR),
    }:

        raise ValueError(
            "Source files changed during generation"
        )

    if reference is not None:

        compare_reference(
            reference,
            daily,
            intervals,
            calibration,
            catalog,
        )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    daily.to_parquet(
        output / "frozen_daily_forecasts.parquet",
        index=False,
    )

    intervals.to_parquet(
        output / "frozen_prediction_intervals.parquet",
        index=False,
    )

    calibration.to_csv(
        output / "calibration_parameters.csv",
        index=False,
    )

    catalog.to_parquet(
        output / "series_catalog.parquet",
        index=False,
    )

    model.booster_.save_model(
        str(output / "global_lightgbm.txt")
    )

    manifest = {
        "schema_version": "1.0",
        "forecast_origin": 1913,
        "forecast_start": 1914,
        "forecast_end": 1941,
        "forecast_target": "observed_sales_units",
        "policy_sha256": POLICY_SHA256,
        "nominal_interval_coverage": 0.9,
        "series_count": count,
        "daily_forecast_rows": len(daily),
        "interval_rows": len(intervals),
        "ml_series": int(
            (models == "global_lightgbm").sum()
        ),
        "review_required_series": int(review.sum()),
        "training_seconds": training_seconds,
        "calibration_training_seconds": calibration_seconds,
        "hybrid_execution_seconds": hybrid_seconds,
        "full_ml_inference_seconds": full_ml_seconds,
        "source_fingerprints": fingerprints,
        "reference_content_verified": reference is not None,
        "artifacts": {
            path.name: sha256(path)
            for path in sorted(output.iterdir())
            if path.is_file()
        },
    }

    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(manifest, indent=2))

    print(
        "Reproducible forecast generation: COMPLETE"
    )

    print(
        "Held-out evaluation sales were not loaded."
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--compare-reference",
        type=Path,
    )

    args = parser.parse_args()

    generate(
        args.output,
        args.compare_reference,
    )


if __name__ == "__main__":
    main()
