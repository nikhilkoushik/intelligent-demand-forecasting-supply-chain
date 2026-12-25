BEGIN;

DO $$
BEGIN

    IF current_database() <> 'demand_forecasting_dev'
    THEN
        RAISE EXCEPTION
            'Forecast migration requires isolated development database';
    END IF;

END;
$$;

CREATE SCHEMA forecast_v2;

CREATE TABLE forecast_v2.forecast_runs (

    run_id TEXT PRIMARY KEY
        CHECK (run_id ~ '^[a-f0-9]{64}$'),

    policy_sha256 TEXT NOT NULL
        CHECK (policy_sha256 ~ '^[a-f0-9]{64}$'),

    forecast_origin INTEGER NOT NULL
        CHECK (forecast_origin > 0),

    forecast_start_date DATE NOT NULL,

    forecast_end_date DATE NOT NULL,

    forecast_target TEXT NOT NULL
        CHECK (
            forecast_target = 'observed_sales_units'
        ),

    assessment_type TEXT NOT NULL
        CHECK (
            assessment_type = 'historical_holdout'
        ),

    series_count INTEGER NOT NULL
        CHECK (series_count > 0),

    nominal_interval_coverage DOUBLE PRECISION
        NOT NULL
        CHECK (
            nominal_interval_coverage > 0
            AND nominal_interval_coverage < 1
        ),

    automatic_inventory_actions BOOLEAN NOT NULL
        DEFAULT FALSE
        CHECK (automatic_inventory_actions = FALSE),

    manifest JSONB NOT NULL
        CHECK (jsonb_typeof(manifest) = 'object'),

    evaluation_receipt JSONB NOT NULL
        CHECK (
            jsonb_typeof(evaluation_receipt) = 'object'
        ),

    published_at TIMESTAMPTZ NOT NULL
        DEFAULT clock_timestamp(),

    CHECK (
        forecast_end_date = forecast_start_date + 27
    )

);

CREATE TABLE forecast_v2.forecast_series (

    run_id TEXT NOT NULL
        REFERENCES forecast_v2.forecast_runs(run_id),

    store_id TEXT NOT NULL,

    item_id TEXT NOT NULL,

    department_id TEXT NOT NULL,

    category_id TEXT NOT NULL,

    demand_segment TEXT NOT NULL
        CHECK (
            demand_segment IN (
                'smooth',
                'erratic',
                'intermittent',
                'lumpy',
                'short_observed_history',
                'insufficient_evidence',
                'no_recent_sales',
                'no_observed_sales'
            )
        ),

    model_name TEXT NOT NULL
        CHECK (
            model_name IN (
                'global_lightgbm',
                'mean_28',
                'mean_56',
                'seasonal_naive_7',
                'weekday_mean_4weeks',
                'croston_sba',
                'tsb'
            )
        ),

    review_required BOOLEAN NOT NULL,

    PRIMARY KEY (
        run_id,
        store_id,
        item_id
    ),

    CHECK (
        review_required
        OR demand_segment IN (
            'smooth',
            'erratic',
            'intermittent',
            'lumpy'
        )
    )

);

CREATE TABLE forecast_v2.daily_forecasts (

    run_id TEXT NOT NULL,

    store_id TEXT NOT NULL,

    item_id TEXT NOT NULL,

    horizon_day SMALLINT NOT NULL
        CHECK (horizon_day BETWEEN 1 AND 28),

    predicted_units DOUBLE PRECISION NOT NULL
        CHECK (
            predicted_units >= 0
            AND predicted_units < 'Infinity'::FLOAT8
        ),

    PRIMARY KEY (
        run_id,
        store_id,
        item_id,
        horizon_day
    ),

    FOREIGN KEY (
        run_id,
        store_id,
        item_id
    )
    REFERENCES forecast_v2.forecast_series (
        run_id,
        store_id,
        item_id
    )

);

CREATE TABLE forecast_v2.cumulative_intervals (

    run_id TEXT NOT NULL,

    store_id TEXT NOT NULL,

    item_id TEXT NOT NULL,

    horizon_days SMALLINT NOT NULL
        CHECK (horizon_days IN (7, 14, 28)),

    point_units DOUBLE PRECISION NOT NULL
        CHECK (
            point_units >= 0
            AND point_units < 'Infinity'::FLOAT8
        ),

    lower_units DOUBLE PRECISION,

    upper_units DOUBLE PRECISION,

    PRIMARY KEY (
        run_id,
        store_id,
        item_id,
        horizon_days
    ),

    FOREIGN KEY (
        run_id,
        store_id,
        item_id
    )
    REFERENCES forecast_v2.forecast_series (
        run_id,
        store_id,
        item_id
    ),

    CHECK (

        (
            lower_units IS NULL
            AND upper_units IS NULL
        )

        OR

        (
            lower_units IS NOT NULL
            AND upper_units IS NOT NULL
            AND lower_units >= 0
            AND lower_units <= point_units
            AND upper_units >= point_units
            AND upper_units < 'Infinity'::FLOAT8
        )

    )

);

CREATE VIEW forecast_v2.v_daily_forecasts AS

SELECT
    d.run_id,
    d.store_id,
    d.item_id,
    r.forecast_origin,
    r.forecast_start_date
        + (d.horizon_day - 1) AS forecast_date,
    d.horizon_day,
    d.predicted_units,
    s.department_id,
    s.category_id,
    s.demand_segment,
    s.model_name,
    s.review_required,
    r.forecast_target,
    r.assessment_type,
    r.policy_sha256

FROM forecast_v2.daily_forecasts d

JOIN forecast_v2.forecast_series s
    USING (run_id, store_id, item_id)

JOIN forecast_v2.forecast_runs r
    USING (run_id);

CREATE VIEW forecast_v2.v_cumulative_forecasts AS

SELECT
    i.run_id,
    i.store_id,
    i.item_id,
    r.forecast_origin,
    r.forecast_start_date,
    i.horizon_days,
    i.point_units,
    i.lower_units,
    i.upper_units,
    (
        i.lower_units IS NOT NULL
        AND i.upper_units IS NOT NULL
    ) AS interval_available,
    s.demand_segment,
    s.model_name,
    s.review_required,
    r.nominal_interval_coverage,
    r.forecast_target,
    r.assessment_type,
    r.automatic_inventory_actions,
    r.policy_sha256

FROM forecast_v2.cumulative_intervals i

JOIN forecast_v2.forecast_series s
    USING (run_id, store_id, item_id)

JOIN forecast_v2.forecast_runs r
    USING (run_id);

COMMIT;
