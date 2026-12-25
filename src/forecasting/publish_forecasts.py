import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from psycopg.types.json import Jsonb


ROOT = Path(__file__).resolve().parents[2]

BUNDLE = ROOT / "artifacts/production/final_evaluation_v1"

POLICY = ROOT / "configs/model_selection_policy.json"

DATABASE = "demand_forecasting_dev"

KEYS = ["store_id", "item_id"]

METADATA = [
    "dept_id",
    "cat_id",
    "segment",
    "model",
    "review_required",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as source:
        for block in iter(
            lambda: source.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def load_bundle(expected_manifest):

    manifest_path = BUNDLE / "manifest.json"
    run_id = sha256(manifest_path)

    require(
        run_id == expected_manifest,
        "Unexpected forecast manifest fingerprint",
    )

    manifest = load_json(manifest_path)

    require(
        manifest["forecast_target"]
        == "observed_sales_units",
        "Unsupported forecast target",
    )

    require(
        sha256(POLICY)
        == manifest["policy_sha256"],
        "Forecast policy fingerprint mismatch",
    )

    policy = load_json(POLICY)

    require(
        policy["automatic_inventory_actions"] is False,
        "Automatic inventory actions are prohibited",
    )

    required_artifacts = {
        "frozen_daily_forecasts.parquet",
        "frozen_prediction_intervals.parquet",
        "calibration_parameters.csv",
        "global_lightgbm.txt",
        "series_catalog.parquet",
    }

    require(
        set(manifest["artifacts"])
        == required_artifacts,
        "Unexpected forecast artifact inventory",
    )

    for filename, expected in manifest["artifacts"].items():
        require(
            sha256(BUNDLE / filename) == expected,
            f"Artifact integrity failure: {filename}",
        )

    evaluation = BUNDLE / "evaluation"

    receipt = load_json(
        evaluation / "evaluation_receipt.json"
    )

    require(
        receipt["forecast_manifest_sha256"] == run_id,
        "Evaluation receipt references another run",
    )

    require(
        receipt["historical_content_parity"] is True
        and receipt["retraining_performed"] is False,
        "Unverified evaluation receipt",
    )

    require(
        receipt["evaluation_source_sha256"]
        == sha256(
            ROOT / "data/raw/sales_train_evaluation.csv"
        ),
        "Evaluation source fingerprint mismatch",
    )

    require(
        sha256(evaluation / "final_forecast_metrics.csv")
        == receipt["metrics_sha256"],
        "Evaluation metrics fingerprint mismatch",
    )

    require(
        sha256(evaluation / "final_interval_metrics.csv")
        == receipt["interval_metrics_sha256"],
        "Interval metrics fingerprint mismatch",
    )

    origin = manifest["forecast_origin"]

    require(
        manifest["forecast_start"] == origin + 1
        and manifest["forecast_end"] == origin + 28,
        "Invalid forecast horizon",
    )

    require(
        receipt["forecast_start"]
        == manifest["forecast_start"]
        and receipt["forecast_end"]
        == manifest["forecast_end"],
        "Evaluation horizon mismatch",
    )

    daily = pd.read_parquet(
        BUNDLE / "frozen_daily_forecasts.parquet"
    )

    intervals = pd.read_parquet(
        BUNDLE / "frozen_prediction_intervals.parquet"
    )

    catalog = pd.read_parquet(
        BUNDLE / "series_catalog.parquet"
    )

    daily["horizon_day"] = (
        daily["day_number"] - origin
    )

    require(
        daily["forecast_origin"].eq(origin).all()
        and intervals["forecast_origin"].eq(origin).all(),
        "Inconsistent forecast origins",
    )

    require(
        not daily[KEYS + METADATA].isna().any().any()
        and not intervals[KEYS + METADATA].isna().any().any(),
        "Missing series metadata",
    )

    require(
        pd.api.types.is_bool_dtype(
            daily["review_required"]
        )
        and pd.api.types.is_bool_dtype(
            intervals["review_required"]
        ),
        "Invalid review flag type",
    )

    series = daily[
        KEYS + METADATA
    ].drop_duplicates()

    require(
        not series.duplicated(KEYS).any(),
        "Conflicting series metadata",
    )

    require(
        len(series) == manifest["series_count"],
        "Series population mismatch",
    )

    require(
        not catalog.duplicated(KEYS).any()
        and set(map(tuple, catalog[KEYS].to_numpy()))
        == set(map(tuple, series[KEYS].to_numpy())),
        "Series catalog mismatch",
    )

    require(
        len(daily) == manifest["daily_forecast_rows"]
        == len(series) * 28
        == receipt["actual_observations"],
        "Daily forecast population mismatch",
    )

    require(
        not daily.duplicated(
            KEYS + ["horizon_day"]
        ).any()
        and daily["horizon_day"].isin(
            range(1, 29)
        ).all(),
        "Missing or duplicate daily forecast keys",
    )

    require(
        daily.groupby(KEYS).size().eq(28).all(),
        "Incomplete daily forecast horizons",
    )

    require(
        np.isfinite(daily["predicted_units"]).all()
        and daily["predicted_units"].ge(0).all(),
        "Invalid daily forecast values",
    )

    require(
        len(intervals) == manifest["interval_rows"]
        == len(series) * 3,
        "Interval population mismatch",
    )

    require(
        not intervals.duplicated(
            KEYS + ["horizon_days"]
        ).any()
        and intervals["horizon_days"].isin(
            [7, 14, 28]
        ).all()
        and intervals.groupby(KEYS).size().eq(3).all(),
        "Invalid cumulative interval keys",
    )

    alignment = intervals.merge(
        series,
        on=KEYS,
        suffixes=("", "_expected"),
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    require(
        alignment["_merge"].eq("both").all(),
        "Unknown interval series",
    )

    for column in METADATA:
        require(
            alignment[column].eq(
                alignment[f"{column}_expected"]
            ).all(),
            f"Inconsistent interval metadata: {column}",
        )

    review = intervals["review_required"]

    require(
        intervals.loc[
            review,
            ["lower_units", "upper_units"],
        ].isna().all().all(),
        "Review-required series must not expose intervals",
    )

    available = intervals.loc[~review]

    require(
        np.isfinite(
            intervals["point_units"]
        ).all()
        and intervals["point_units"].ge(0).all(),
        "Invalid cumulative point forecast",
    )

    require(
        np.isfinite(
            available[["lower_units", "upper_units"]]
        ).all().all()
        and available["lower_units"].ge(0).all()
        and available["lower_units"].le(
            available["point_units"]
        ).all()
        and available["upper_units"].ge(
            available["point_units"]
        ).all(),
        "Invalid interval bounds",
    )

    for horizon in (7, 14, 28):

        totals = (
            daily.loc[
                daily["horizon_day"] <= horizon
            ]
            .groupby(KEYS)["predicted_units"]
            .sum()
            .sort_index()
        )

        points = (
            intervals.loc[
                intervals["horizon_days"] == horizon
            ]
            .set_index(KEYS)["point_units"]
            .sort_index()
        )

        require(
            totals.index.equals(points.index)
            and np.allclose(
                totals.to_numpy(),
                points.to_numpy(),
                rtol=1e-9,
                atol=1e-8,
            ),
            f"Cumulative forecast mismatch: {horizon} days",
        )

    require(
        int(series["review_required"].sum())
        == manifest["review_required_series"],
        "Review population mismatch",
    )

    require(
        int(series["model"].eq("global_lightgbm").sum())
        == manifest["ml_series"],
        "ML allocation mismatch",
    )

    calendar = pd.read_csv(
        ROOT / "data/raw/calendar.csv",
        usecols=["d", "date"],
    )

    days = [
        f"d_{day}"
        for day in range(origin + 1, origin + 29)
    ]

    dates = pd.to_datetime(
        calendar.set_index("d").loc[days, "date"]
    )

    require(
        len(dates) == 28
        and dates.notna().all()
        and dates.diff().iloc[1:].eq(
            pd.Timedelta(days=1)
        ).all(),
        "Invalid calendar horizon",
    )

    require(
        dates.iloc[0].date().isoformat()
        == "2016-04-25"
        and dates.iloc[-1].date().isoformat()
        == "2016-05-22",
        "Unexpected historical evaluation dates",
    )

    return (
        run_id,
        manifest,
        receipt,
        series,
        daily,
        intervals,
        dates.iloc[0].date(),
        dates.iloc[-1].date(),
    )


def records(frame, columns, order):

    ordered = frame.sort_values(order)[columns]

    for row in ordered.itertuples(
        index=False,
        name=None,
    ):
        yield tuple(
            None if pd.isna(value)
            else value.item()
            if isinstance(value, np.generic)
            else value
            for value in row
        )


def copy_rows(connection, run_id, specification):

    table, db_columns, frame, columns, order = specification

    statement = (
        f"COPY forecast_v2.{table} "
        f"(run_id, {', '.join(db_columns)}) "
        "FROM STDIN"
    )

    with connection.cursor() as cursor:
        with cursor.copy(statement) as writer:
            for row in records(frame, columns, order):
                writer.write_row((run_id, *row))


def reconcile_rows(
    connection,
    run_id,
    specification,
):

    table, db_columns, frame, columns, order = specification

    sort_sql = (
        'store_id COLLATE "C", '
        'item_id COLLATE "C"'
    )

    if len(order) == 3:
        sort_sql += f", {order[-1]}"

    statement = (
        f"SELECT {', '.join(db_columns)} "
        f"FROM forecast_v2.{table} "
        "WHERE run_id = %s "
        f"ORDER BY {sort_sql}"
    )

    count = 0

    with connection.cursor(
        name=f"reconcile_{table}"
    ) as cursor:

        cursor.execute(statement, (run_id,))

        expected = records(frame, columns, order)

        for actual, wanted in zip(
            cursor,
            expected,
            strict=True,
        ):
            require(
                actual == wanted,
                f"Content mismatch in {table}",
            )
            count += 1

    require(
        count == len(frame),
        f"Population mismatch in {table}",
    )

    return count


def publish(bundle):

    (
        run_id,
        manifest,
        receipt,
        series,
        daily,
        intervals,
        start_date,
        end_date,
    ) = bundle

    specifications = [
        (
            "forecast_series",
            KEYS + [
                "department_id",
                "category_id",
                "demand_segment",
                "model_name",
                "review_required",
            ],
            series,
            KEYS + METADATA,
            KEYS,
        ),
        (
            "daily_forecasts",
            KEYS + [
                "horizon_day",
                "predicted_units",
            ],
            daily,
            KEYS + [
                "horizon_day",
                "predicted_units",
            ],
            KEYS + ["horizon_day"],
        ),
        (
            "cumulative_intervals",
            KEYS + [
                "horizon_days",
                "point_units",
                "lower_units",
                "upper_units",
            ],
            intervals,
            KEYS + [
                "horizon_days",
                "point_units",
                "lower_units",
                "upper_units",
            ],
            KEYS + ["horizon_days"],
        ),
    ]

    with psycopg.connect(dbname=DATABASE) as connection:

        database = connection.execute(
            "SELECT current_database()"
        ).fetchone()[0]

        require(
            database == DATABASE,
            "Unsafe publication database",
        )

        connection.execute(
            "SET LOCAL lock_timeout = '10s'"
        )

        connection.execute(
            "SET LOCAL statement_timeout = '180s'"
        )

        connection.execute(
            "SELECT pg_advisory_xact_lock(hashtext(%s))",
            (run_id,),
        )

        existing = connection.execute(
            """
            SELECT
                manifest,
                evaluation_receipt,
                forecast_origin,
                forecast_start_date,
                forecast_end_date,
                forecast_target,
                assessment_type,
                policy_sha256,
                series_count,
                nominal_interval_coverage::float8,
                automatic_inventory_actions
            FROM forecast_v2.forecast_runs
            WHERE run_id = %s
            """,
            (run_id,),
        ).fetchone()

        expected_metadata = (
            manifest,
            receipt,
            manifest["forecast_origin"],
            start_date,
            end_date,
            "observed_sales_units",
            "historical_holdout",
            manifest["policy_sha256"],
            manifest["series_count"],
            float(manifest["nominal_interval_coverage"]),
            False,
        )

        if existing is None:

            connection.execute(
                """
                INSERT INTO forecast_v2.forecast_runs (
                    run_id,
                    manifest,
                    evaluation_receipt,
                    forecast_origin,
                    forecast_start_date,
                    forecast_end_date,
                    forecast_target,
                    assessment_type,
                    policy_sha256,
                    series_count,
                    nominal_interval_coverage,
                    automatic_inventory_actions
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s
                )
                """,
                (
                    run_id,
                    Jsonb(manifest),
                    Jsonb(receipt),
                    *expected_metadata[2:],
                ),
            )

            for specification in specifications:
                copy_rows(
                    connection,
                    run_id,
                    specification,
                )

            status = "published"

        else:

            require(
                existing == expected_metadata,
                "Existing run metadata does not match",
            )

            status = "already_published"

        counts = {}

        for specification in specifications:

            counts[specification[0]] = reconcile_rows(
                connection,
                run_id,
                specification,
            )

    return {
        "status": status,
        "database": DATABASE,
        "run_id": run_id,
        "row_counts": counts,
        "content_reconciliation": "PASS",
        "automatic_inventory_actions": False,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--expected-manifest",
        required=True,
    )

    args = parser.parse_args()

    bundle = load_bundle(
        args.expected_manifest
    )

    print(
        "Forecast artifact and evidence validation: PASS",
        flush=True,
    )

    result = publish(bundle)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
