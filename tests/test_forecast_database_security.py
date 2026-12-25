import os
from uuid import uuid4

import psycopg
import pytest


pytestmark = pytest.mark.skipif(
    os.getenv("FORECAST_PUBLICATION_TESTS") != "1",
    reason="Requires isolated PostgreSQL development database",
)


DATABASE = "demand_forecasting_dev"

APPROVED_VIEWS = (
    "v_daily_forecasts",
    "v_cumulative_forecasts",
)

PROTECTED_TABLES = (
    "forecast_runs",
    "forecast_series",
    "daily_forecasts",
    "cumulative_intervals",
)


@pytest.fixture
def reader_connection():

    connection = psycopg.connect(
        dbname=DATABASE
    )

    try:

        database = connection.execute(
            "SELECT current_database()"
        ).fetchone()[0]

        assert database == DATABASE

        connection.execute(
            "SET LOCAL ROLE sc_forecast_reader"
        )

        assert connection.execute(
            "SELECT current_user"
        ).fetchone()[0] == "sc_forecast_reader"

        yield connection

    finally:

        connection.rollback()
        connection.close()


def test_reader_role_attributes(
    reader_connection,
):

    attributes = reader_connection.execute(
        """
        SELECT
            rolsuper,
            rolcreatedb,
            rolcreaterole,
            rolreplication,
            rolbypassrls,
            rolcanlogin
        FROM pg_roles
        WHERE rolname = current_user
        """
    ).fetchone()

    assert attributes == (
        False,
        False,
        False,
        False,
        False,
        True,
    )


def test_reader_role_memberships(
    reader_connection,
):

    count = reader_connection.execute(
        """
        SELECT COUNT(*)
        FROM pg_auth_members m
        JOIN pg_roles r
            ON r.oid = m.member
        WHERE r.rolname = current_user
        """
    ).fetchone()[0]

    assert count == 0


def test_database_boundaries(
    reader_connection,
):

    privileges = reader_connection.execute(
        """
        SELECT
            has_database_privilege(
                current_user,
                current_database(),
                'CONNECT'
            ),
            has_database_privilege(
                current_user,
                current_database(),
                'CREATE'
            ),
            has_database_privilege(
                current_user,
                current_database(),
                'TEMP'
            )
        """
    ).fetchone()

    assert privileges == (
        True,
        False,
        False,
    )


@pytest.mark.parametrize(
    "schema",
    ["forecast_v2", "public"],
)
def test_schema_creation_denied(
    reader_connection,
    schema,
):

    allowed = reader_connection.execute(
        """
        SELECT has_schema_privilege(
            current_user,
            %s,
            'CREATE'
        )
        """,
        (schema,),
    ).fetchone()[0]

    assert allowed is False


@pytest.mark.parametrize(
    "view",
    APPROVED_VIEWS,
)
def test_approved_view_access(
    reader_connection,
    view,
):

    reader_connection.execute(
        f"SELECT * FROM forecast_v2.{view} LIMIT 1"
    ).fetchall()


@pytest.mark.parametrize(
    "table",
    PROTECTED_TABLES,
)
def test_raw_table_access_denied(
    reader_connection,
    table,
):

    with pytest.raises(
        psycopg.errors.InsufficientPrivilege
    ) as error:

        reader_connection.execute(
            f"SELECT * FROM forecast_v2.{table} LIMIT 1"
        )

    assert error.value.sqlstate == "42501"


@pytest.mark.parametrize(
    "statement",
    [
        """
        INSERT INTO forecast_v2.daily_forecasts
        DEFAULT VALUES
        """,
        """
        UPDATE forecast_v2.daily_forecasts
        SET predicted_units = 0
        WHERE FALSE
        """,
        """
        DELETE FROM forecast_v2.daily_forecasts
        WHERE FALSE
        """,
        """
        CREATE TEMP TABLE security_probe (
            id integer
        )
        """,
    ],
)
def test_unauthorized_operations_denied(
    reader_connection,
    statement,
):

    with pytest.raises(
        psycopg.errors.InsufficientPrivilege
    ) as error:

        reader_connection.execute(statement)

    assert error.value.sqlstate == "42501"


def test_permanent_table_creation_denied(
    reader_connection,
):

    name = f"security_probe_{uuid4().hex}"

    with pytest.raises(
        psycopg.errors.InsufficientPrivilege
    ) as error:

        reader_connection.execute(
            f"CREATE TABLE public.{name} "
            "(id integer)"
        )

    assert error.value.sqlstate == "42501"


def test_effective_object_privileges(
    reader_connection,
):

    rows = reader_connection.execute(
        """
        SELECT
            c.relname,
            has_table_privilege(
                current_user, c.oid, 'SELECT'
            ),
            has_table_privilege(
                current_user, c.oid,
                'INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER'
            )
        FROM pg_class c
        JOIN pg_namespace n
            ON n.oid = c.relnamespace
        WHERE n.nspname = 'forecast_v2'
          AND c.relkind IN ('r', 'p', 'v', 'm')
        """
    ).fetchall()

    expected = set(
        APPROVED_VIEWS + PROTECTED_TABLES
    )

    assert {
        row[0] for row in rows
    } == expected

    for name, can_read, can_write in rows:

        assert can_read == (
            name in APPROVED_VIEWS
        )

        assert can_write is False


def test_no_unapproved_security_definer_functions(
    reader_connection,
):

    routines = reader_connection.execute(
        """
        SELECT p.proname
        FROM pg_proc p
        JOIN pg_namespace n
            ON n.oid = p.pronamespace
        WHERE n.nspname IN (
            'forecast_v2',
            'public'
        )
          AND p.prosecdef
          AND has_function_privilege(
              current_user,
              p.oid,
              'EXECUTE'
          )
        """
    ).fetchall()

    assert routines == []
