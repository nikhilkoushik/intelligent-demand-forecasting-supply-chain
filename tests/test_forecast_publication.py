import hashlib
import os
from datetime import date
from uuid import uuid4

import pandas as pd
import psycopg
import pytest

from src.forecasting import publish_forecasts as publisher


pytestmark = pytest.mark.skipif(
    os.getenv("FORECAST_PUBLICATION_TESTS") != "1",
    reason="Requires isolated PostgreSQL development database",
)


TABLES = (
    "cumulative_intervals",
    "daily_forecasts",
    "forecast_series",
    "forecast_runs",
)


@pytest.fixture
def synthetic_bundle():

    run_id = hashlib.sha256(
        uuid4().bytes
    ).hexdigest()

    series = pd.DataFrame([
        {
            "store_id": "TEST_1",
            "item_id": "TEST_ITEM_001",
            "dept_id": "FOODS_1",
            "cat_id": "FOODS",
            "segment": "smooth",
            "model": "tsb",
            "review_required": False,
        }
    ])

    daily = pd.DataFrame([
        {
            "store_id": "TEST_1",
            "item_id": "TEST_ITEM_001",
            "horizon_day": day,
            "predicted_units": 2.0,
        }
        for day in range(1, 29)
    ])

    intervals = pd.DataFrame([
        {
            "store_id": "TEST_1",
            "item_id": "TEST_ITEM_001",
            "horizon_days": horizon,
            "point_units": horizon * 2.0,
            "lower_units": horizon * 1.0,
            "upper_units": horizon * 3.0,
        }
        for horizon in (7, 14, 28)
    ])

    manifest = {
        "schema_version": "1.0",
        "forecast_origin": 1913,
        "forecast_start": 1914,
        "forecast_end": 1941,
        "forecast_target": "observed_sales_units",
        "policy_sha256": "a" * 64,
        "series_count": 1,
        "daily_forecast_rows": 28,
        "interval_rows": 3,
        "nominal_interval_coverage": 0.9,
        "ml_series": 0,
        "review_required_series": 0,
    }

    receipt = {
        "forecast_manifest_sha256": run_id,
        "historical_content_parity": True,
        "retraining_performed": False,
    }

    bundle = (
        run_id,
        manifest,
        receipt,
        series,
        daily,
        intervals,
        date(2016, 4, 25),
        date(2016, 5, 22),
    )

    try:
        yield bundle

    finally:

        with psycopg.connect(
            dbname=publisher.DATABASE
        ) as connection:

            assert connection.execute(
                "SELECT current_database()"
            ).fetchone()[0] == "demand_forecasting_dev"

            for table in TABLES:

                connection.execute(
                    f"DELETE FROM forecast_v2.{table} "
                    "WHERE run_id = %s",
                    (run_id,),
                )


def get_counts(run_id):

    counts = {}

    with psycopg.connect(
        dbname=publisher.DATABASE
    ) as connection:

        assert connection.execute(
            "SELECT current_database()"
        ).fetchone()[0] == "demand_forecasting_dev"

        for table in TABLES:

            counts[table] = connection.execute(
                f"SELECT COUNT(*) "
                f"FROM forecast_v2.{table} "
                "WHERE run_id = %s",
                (run_id,),
            ).fetchone()[0]

    return counts


def test_successful_publication(synthetic_bundle):

    result = publisher.publish(synthetic_bundle)

    assert result["status"] == "published"

    assert get_counts(synthetic_bundle[0]) == {
        "forecast_runs": 1,
        "forecast_series": 1,
        "daily_forecasts": 28,
        "cumulative_intervals": 3,
    }


def test_duplicate_publication(synthetic_bundle):

    first = publisher.publish(synthetic_bundle)

    second = publisher.publish(synthetic_bundle)

    assert first["status"] == "published"

    assert second["status"] == "already_published"

    assert first["row_counts"] == second["row_counts"]

    assert get_counts(synthetic_bundle[0]) == {
        "forecast_runs": 1,
        "forecast_series": 1,
        "daily_forecasts": 28,
        "cumulative_intervals": 3,
    }


def test_partial_publication_rolls_back(
    synthetic_bundle,
    monkeypatch,
):

    original_copy = publisher.copy_rows

    def failing_copy(
        connection,
        run_id,
        specification,
    ):

        original_copy(
            connection,
            run_id,
            specification,
        )

        if specification[0] == "daily_forecasts":
            raise RuntimeError(
                "Injected publication failure"
            )

    monkeypatch.setattr(
        publisher,
        "copy_rows",
        failing_copy,
    )

    with pytest.raises(
        RuntimeError,
        match="Injected publication failure",
    ):

        publisher.publish(synthetic_bundle)

    assert all(
        count == 0
        for count in get_counts(
            synthetic_bundle[0]
        ).values()
    )


def test_existing_content_corruption_detected(
    synthetic_bundle,
):

    publisher.publish(synthetic_bundle)

    with psycopg.connect(
        dbname=publisher.DATABASE
    ) as connection:

        assert connection.execute(
            "SELECT current_database()"
        ).fetchone()[0] == "demand_forecasting_dev"

        connection.execute(
            """
            UPDATE forecast_v2.daily_forecasts
            SET predicted_units = 999
            WHERE run_id = %s
              AND horizon_day = 1
            """,
            (synthetic_bundle[0],),
        )

    with pytest.raises(
        ValueError,
        match="Content mismatch",
    ):

        publisher.publish(synthetic_bundle)
