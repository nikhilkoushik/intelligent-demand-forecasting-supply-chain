"""Memory-bounded development backtest for M5 sales."""

from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.forecasting.baseline_engine import (
    generate_baselines,
    evaluate_forecast,
)

from src.forecasting.demand_segmentation import (
    classify_demand,
)

from src.forecasting.intermittent_models import (
    generate_intermittent_forecasts,
)


ORIGINS = (1773, 1801, 1829, 1857)
HORIZON = 28
LOOKBACK = 180
EXPECTED_SERIES = 30490

PATH = Path(
    "data/raw/sales_train_validation.csv"
)


def main():

    started = perf_counter()

    days = [
        f"d_{day}"
        for day in range(
            1, max(ORIGINS) + HORIZON + 1
        )
    ]

    scores = {}
    populations = defaultdict(int)
    seen = set()

    reader = pd.read_csv(
        PATH,
        usecols=["store_id", "item_id"] + days,
        chunksize=512,
    )

    for batch in reader:

        if batch[["store_id", "item_id"]].isna().any().any():
            raise ValueError("Missing series identity")

        keys = list(
            zip(batch["store_id"], batch["item_id"])
        )

        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate series within batch")

        if seen.intersection(keys):
            raise ValueError("Duplicate series across batches")

        seen.update(keys)

        sales = batch[days].to_numpy(
            dtype=np.float64
        )

        if (
            not np.isfinite(sales).all()
            or (sales < 0).any()
            or (sales != np.floor(sales)).any()
        ):
            raise ValueError("Invalid sales data")

        for origin in ORIGINS:

            history = sales[:, :origin]

            actual = sales[
                :, origin:origin + HORIZON
            ]

            segments = classify_demand(
                history,
                lookback=LOOKBACK,
            ).labels

            forecasts = generate_baselines(
                history[:, -LOOKBACK:],
                horizon=HORIZON,
            )

            forecasts.update(
                generate_intermittent_forecasts(
                    history[:, -LOOKBACK:],
                    horizon=HORIZON,
                )
            )

            scopes = {
                "all": np.ones(
                    len(batch), dtype=bool
                ),
            }

            for segment in np.unique(segments):

                scopes[segment] = (
                    segments == segment
                )

            for scope, mask in scopes.items():

                populations[(origin, scope)] += (
                    int(mask.sum())
                )

                for name, prediction in forecasts.items():

                    key = (scope, name)

                    metrics = evaluate_forecast(
                        actual[mask],
                        prediction[mask],
                    )

                    if key in scores:
                        scores[key] = scores[key] + metrics
                    else:
                        scores[key] = metrics

        print(
            f"Processed {len(seen):,} series",
            flush=True,
        )

    if len(seen) != EXPECTED_SERIES:
        raise RuntimeError("Unexpected series count")

    for origin in ORIGINS:

        total = sum(
            count
            for (day, segment), count
            in populations.items()
            if day == origin and segment != "all"
        )

        if total != EXPECTED_SERIES:
            raise RuntimeError(
                "Segment population mismatch"
            )

    print("\n===== POPULATION BY FORECAST ORIGIN =====")

    population_rows = [
        {
            "origin": origin,
            "segment": segment,
            "series_count": count,
        }
        for (origin, segment), count
        in populations.items()
    ]

    population_df = pd.DataFrame(population_rows)

    print(
        population_df.pivot(
            index="segment",
            columns="origin",
            values="series_count",
        ).fillna(0).astype(int).to_string()
    )

    rows = []

    for (scope, model), metrics in scores.items():

        rows.append({
            "segment": scope,
            "model": model,
            "actual_units": metrics.actual_units,
            "daily_WAPE": metrics.daily_wape_pct,
            "horizon_WAPE": metrics.horizon_wape_pct,
            "bias": metrics.bias_pct,
            "daily_MAE": metrics.daily_mae,
            "absolute_error": metrics.absolute_error,
            "observations": metrics.observations,
        })

    results = pd.DataFrame(rows)

    for scope in sorted(results["segment"].unique()):

        print(f"\n===== {scope.upper()} =====")

        columns = [
            "model",
            "daily_WAPE",
            "horizon_WAPE",
            "bias",
            "daily_MAE",
        ]

        print(
            results.loc[
                results["segment"] == scope,
                columns,
            ].sort_values(
                "horizon_WAPE"
            ).round(4).to_string(index=False)
        )

    print("\n===== BACKTEST SUMMARY =====")

    print("Series:", len(seen))
    print("Forecast windows:", len(ORIGINS))
    print("Forecasting methods:", 7)
    print("Predictions per method:", (
        len(seen) * len(ORIGINS) * HORIZON
    ))
    print("Elapsed seconds:", round(
        perf_counter() - started, 2
    ))


if __name__ == "__main__":
    main()
