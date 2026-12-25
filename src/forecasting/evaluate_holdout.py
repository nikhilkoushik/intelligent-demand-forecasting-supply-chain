"""Evaluate frozen forecasts without retraining or model selection."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.baseline_engine import (
    evaluate_forecast,
)


ROOT = Path("artifacts/production/final_evaluation_v1")

KEYS = ["store_id", "item_id"]

EXPECTED_SERIES = 30490

DAYS = list(range(1914, 1942))


def digest(path):

    hasher = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            hasher.update(chunk)

    return hasher.hexdigest()


def verify_artifacts():

    manifest = json.loads(
        (ROOT / "manifest.json").read_text()
    )

    policy = Path(
        "configs/model_selection_policy.json"
    )

    if digest(policy) != manifest["policy_sha256"]:
        raise ValueError("Frozen policy changed")

    if manifest["forecast_origin"] != 1913:
        raise ValueError("Unexpected forecast origin")

    for filename, expected in manifest["artifacts"].items():

        if digest(ROOT / filename) != expected:
            raise ValueError(
                f"Frozen artifact changed: {filename}"
            )

    print("Frozen artifact verification: PASS")

    return manifest


def load_actuals():

    historical_days = [
        f"d_{i}"
        for i in range(1, 1914)
    ]

    holdout_days = [
        f"d_{i}"
        for i in DAYS
    ]

    validation = pd.read_csv(
        "data/raw/sales_train_validation.csv",
        usecols=KEYS + historical_days,
        chunksize=512,
    )

    evaluation = pd.read_csv(
        "data/raw/sales_train_evaluation.csv",
        usecols=KEYS + historical_days + holdout_days,
        chunksize=512,
    )

    results = []

    for original, extended in zip(
        validation,
        evaluation,
        strict=True,
    ):

        if not original[KEYS].equals(
            extended[KEYS]
        ):
            raise ValueError(
                "Historical series identities differ"
            )

        if not np.array_equal(
            original[historical_days].to_numpy(),
            extended[historical_days].to_numpy(),
        ):
            raise ValueError(
                "Historical sales content differs"
            )

        results.append(
            extended[KEYS + holdout_days].copy()
        )

    actual = pd.concat(
        results,
        ignore_index=True,
    )

    if (
        len(actual) != EXPECTED_SERIES
        or actual[KEYS].isna().any().any()
        or actual.duplicated(KEYS).any()
    ):
        raise ValueError("Invalid holdout population")

    values = actual[holdout_days].to_numpy()

    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (values != np.floor(values)).any()
    ):
        raise ValueError("Invalid holdout sales quantities")

    actual = actual.set_index(KEYS).sort_index()

    actual.columns = DAYS

    print("Historical source content parity: PASS")

    return actual


def main():

    manifest = verify_artifacts()

    output = ROOT / "evaluation"

    if output.exists():
        raise FileExistsError(
            "Evaluation already recorded"
        )

    daily = pd.read_parquet(
        ROOT / "frozen_daily_forecasts.parquet"
    )

    intervals = pd.read_parquet(
        ROOT / "frozen_prediction_intervals.parquet"
    )

    actual = load_actuals()

    if (
        len(daily) != EXPECTED_SERIES * 28
        or daily.duplicated(
            KEYS + ["day_number"]
        ).any()
        or set(daily["day_number"]) != set(DAYS)
        or not daily["forecast_origin"].eq(1913).all()
    ):
        raise ValueError("Invalid frozen forecast grid")

    forecast_meta = (
        daily.loc[daily["day_number"] == DAYS[0]]
        .set_index(KEYS)
        .sort_index()
    )

    if not forecast_meta.index.equals(actual.index):
        raise ValueError("Forecast and actual populations differ")

    y = actual.to_numpy(dtype=float)

    columns = {
        "hybrid": "predicted_units",
        "global_lightgbm": "full_ml_units",
        "tsb": "tsb_units",
        "mean_28": "mean_28_units",
    }

    segments = forecast_meta["segment"].to_numpy()

    scopes = {
        ("all", "all"): np.ones(
            len(actual), dtype=bool
        )
    }

    for dimension in [
        "segment",
        "store_id",
        "cat_id",
        "review_required",
    ]:

        if dimension == "store_id":
            values = actual.index.get_level_values(
                "store_id"
            ).to_numpy()
        else:
            values = forecast_meta[dimension].to_numpy()

        for value in np.unique(values):

            scopes[(dimension, str(value))] = (
                values == value
            )

    records = []

    for model, column in columns.items():

        predicted = daily.pivot(
            index=KEYS,
            columns="day_number",
            values=column,
        ).sort_index().reindex(columns=DAYS)

        if not predicted.index.equals(actual.index):
            raise ValueError("Forecast alignment failure")

        p = predicted.to_numpy(dtype=float)

        for (dimension, scope), mask in scopes.items():

            metrics = evaluate_forecast(
                y[mask],
                p[mask],
            )

            records.append({
                "dimension": dimension,
                "scope": scope,
                "model": model,
                "series": int(mask.sum()),
                "observations": metrics.observations,
                "actual_units": metrics.actual_units,
                "daily_wape": metrics.daily_wape_pct,
                "horizon_wape": metrics.horizon_wape_pct,
                "bias": metrics.bias_pct,
                "daily_mae": metrics.daily_mae,
            })

    metrics_df = pd.DataFrame(records)

    interval_records = []

    if (
        len(intervals) != EXPECTED_SERIES * 3
        or intervals.duplicated(
            KEYS + ["horizon_days"]
        ).any()
        or set(intervals["horizon_days"]) != {7, 14, 28}
        or not intervals["forecast_origin"].eq(1913).all()
    ):
        raise ValueError("Invalid interval grid")

    hybrid = daily.pivot(
        index=KEYS,
        columns="day_number",
        values="predicted_units",
    ).reindex(
        index=actual.index,
        columns=DAYS,
    ).to_numpy()

    for horizon in [7, 14, 28]:

        part = intervals.loc[
            intervals["horizon_days"] == horizon
        ].set_index(KEYS).sort_index()

        if not part.index.equals(actual.index):
            raise ValueError("Interval alignment failure")

        if not np.array_equal(
            part["segment"].to_numpy(),
            segments,
        ):
            raise ValueError("Interval segment mismatch")

        observed = y[:, :horizon].sum(axis=1)

        point = part["point_units"].to_numpy()

        np.testing.assert_allclose(
            point,
            hybrid[:, :horizon].sum(axis=1),
            rtol=1e-6,
            atol=1e-5,
        )

        low = part["lower_units"].to_numpy()
        high = part["upper_units"].to_numpy()

        if not np.array_equal(
            np.isnan(low),
            np.isnan(high),
        ):
            raise ValueError("Incomplete interval")

        available = ~np.isnan(low)

        if (
            not np.isfinite(low[available]).all()
            or not np.isfinite(high[available]).all()
            or (low[available] < 0).any()
            or (low[available] > point[available]).any()
            or (high[available] < point[available]).any()
            or (available & part["review_required"].to_numpy()).any()
        ):
            raise ValueError("Invalid prediction bounds")

        for scope in [
            "all",
            *np.unique(segments),
        ]:

            population = (
                np.ones(len(observed), dtype=bool)
                if scope == "all"
                else segments == scope
            )

            mask = population & available

            n = int(mask.sum())

            covered = (
                (observed[mask] >= low[mask])
                & (observed[mask] <= high[mask])
            )

            interval_records.append({
                "segment": scope,
                "horizon": horizon,
                "population": int(population.sum()),
                "intervals_available": n,
                "covered": int(covered.sum()),
                "coverage_pct": (
                    100 * covered.mean()
                    if n else None
                ),
                "below_lower": int((
                    observed[mask] < low[mask]
                ).sum()),
                "above_upper": int((
                    observed[mask] > high[mask]
                ).sum()),
                "mean_interval_width": (
                    (high[mask] - low[mask]).mean()
                    if n else None
                ),
            })

    interval_df = pd.DataFrame(interval_records)

    output.mkdir()

    metrics_df.to_csv(
        output / "final_forecast_metrics.csv",
        index=False,
    )

    interval_df.to_csv(
        output / "final_interval_metrics.csv",
        index=False,
    )

    receipt = {
        "forecast_manifest_sha256": digest(
            ROOT / "manifest.json"
        ),
        "evaluation_source_sha256": digest(
            Path(
                "data/raw/sales_train_evaluation.csv"
            )
        ),
        "historical_content_parity": True,
        "forecast_start": 1914,
        "forecast_end": 1941,
        "actual_observations": y.size,
        "models_evaluated": list(columns),
        "retraining_performed": False,
        "metrics_sha256": digest(
            output / "final_forecast_metrics.csv"
        ),
        "interval_metrics_sha256": digest(
            output / "final_interval_metrics.csv"
        ),
    }

    (output / "evaluation_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )

    print("\n===== FINAL HELD-OUT FORECAST METRICS =====")

    print(
        metrics_df.loc[
            metrics_df["dimension"] == "all"
        ].round(4).to_string(index=False)
    )

    print("\n===== FINAL HYBRID SEGMENT METRICS =====")

    print(
        metrics_df.loc[
            (metrics_df["dimension"] == "segment")
            & (metrics_df["model"] == "hybrid")
        ].round(4).to_string(index=False)
    )

    print("\n===== EMPIRICAL INTERVAL PERFORMANCE =====")

    print(
        interval_df.round(4).to_string(index=False)
    )

    print("\n===== EVALUATION RECEIPT =====")

    print(json.dumps(receipt, indent=2))

    print("\nFinal held-out evaluation: COMPLETE")


if __name__ == "__main__":
    main()
