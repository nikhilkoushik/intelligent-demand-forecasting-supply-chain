BEGIN;

DO $$
BEGIN

    IF current_database() <> 'demand_forecasting_dev'
    THEN
        RAISE EXCEPTION 'Unsafe database target';
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM pg_roles
        WHERE rolname = 'sc_forecast_reader'
    )
    THEN

        CREATE ROLE sc_forecast_reader
            LOGIN
            NOSUPERUSER
            NOCREATEDB
            NOCREATEROLE
            NOREPLICATION
            NOBYPASSRLS;

    END IF;

    IF EXISTS (
        SELECT 1
        FROM pg_roles
        WHERE rolname = 'sc_forecast_reader'
          AND (
              rolsuper
              OR rolcreatedb
              OR rolcreaterole
              OR rolreplication
              OR rolbypassrls
              OR NOT rolcanlogin
          )
    )
    THEN
        RAISE EXCEPTION 'Unsafe forecast reader role';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM pg_auth_members m
        JOIN pg_roles r
            ON r.oid = m.member
        WHERE r.rolname = 'sc_forecast_reader'
    )
    THEN
        RAISE EXCEPTION 'Unexpected reader role memberships';
    END IF;

END;
$$;

GRANT CONNECT, TEMPORARY
ON DATABASE demand_forecasting_dev
TO CURRENT_USER;

REVOKE ALL PRIVILEGES
ON DATABASE demand_forecasting_dev
FROM sc_forecast_reader;

REVOKE CONNECT, TEMPORARY
ON DATABASE demand_forecasting_dev
FROM PUBLIC;

GRANT CONNECT
ON DATABASE demand_forecasting_dev
TO sc_forecast_reader;

REVOKE CREATE
ON SCHEMA public
FROM PUBLIC, sc_forecast_reader;

REVOKE ALL
ON SCHEMA forecast_v2
FROM PUBLIC, sc_forecast_reader;

REVOKE ALL PRIVILEGES
ON ALL TABLES IN SCHEMA forecast_v2
FROM PUBLIC, sc_forecast_reader;

GRANT USAGE
ON SCHEMA forecast_v2
TO sc_forecast_reader;

GRANT SELECT
ON forecast_v2.v_daily_forecasts,
   forecast_v2.v_cumulative_forecasts
TO sc_forecast_reader;

DO $$
BEGIN

    IF has_database_privilege(
        'sc_forecast_reader',
        current_database(),
        'TEMP'
    )
    OR has_database_privilege(
        'sc_forecast_reader',
        current_database(),
        'CREATE'
    )
    THEN
        RAISE EXCEPTION 'Unexpected database privileges';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM pg_class c
        JOIN pg_namespace n
            ON n.oid = c.relnamespace
        WHERE n.nspname = 'forecast_v2'
          AND c.relkind IN ('r', 'p')
          AND has_table_privilege(
              'sc_forecast_reader',
              c.oid,
              'SELECT,INSERT,UPDATE,DELETE,TRUNCATE'
          )
    )
    THEN
        RAISE EXCEPTION 'Unexpected underlying table access';
    END IF;

    IF NOT has_table_privilege(
        'sc_forecast_reader',
        'forecast_v2.v_daily_forecasts',
        'SELECT'
    )
    OR NOT has_table_privilege(
        'sc_forecast_reader',
        'forecast_v2.v_cumulative_forecasts',
        'SELECT'
    )
    THEN
        RAISE EXCEPTION 'Approved view access missing';
    END IF;

END;
$$;

COMMIT;
