import numpy as np
import pytest

from src.forecasting.global_features import (
    FEATURE_NAMES,
    make_features,
    prediction_offsets,
    training_offsets,
)


def fixture_data():

    history = np.tile(
        np.arange(400, dtype=np.float32),
        (2, 1),
    )

    codes = np.array([
        [0, 1, 2, 3],
        [1, 2, 2, 3],
    ])

    calendar = np.zeros((500, 3))

    return history, codes, calendar


def test_all_prediction_horizons():

    history, codes, calendar = fixture_data()

    features = make_features(
        history,
        codes,
        calendar,
        prediction_offsets(2),
    )

    assert features.shape == (
        56, len(FEATURE_NAMES)
    )

    index = FEATURE_NAMES.index("horizon")

    np.testing.assert_array_equal(
        features[:28, index],
        np.arange(1, 29),
    )


def test_annual_lag_is_historical():

    history, codes, calendar = fixture_data()

    features = make_features(
        history,
        codes,
        calendar,
        prediction_offsets(2),
    )

    index = FEATURE_NAMES.index("sales_lag_364")

    np.testing.assert_array_equal(
        features[:28, index],
        np.arange(36, 64),
    )


def test_future_sales_do_not_change_features():

    history, codes, calendar = fixture_data()

    first = np.column_stack([
        history,
        np.zeros((2, 28)),
    ])

    second = np.column_stack([
        history,
        np.full((2, 28), 999),
    ])

    x1 = make_features(
        first[:, :400],
        codes,
        calendar,
        prediction_offsets(2),
    )

    x2 = make_features(
        second[:, :400],
        codes,
        calendar,
        prediction_offsets(2),
    )

    np.testing.assert_array_equal(x1, x2)


def test_training_sample_covers_horizons():

    offsets = training_offsets(100, 1773)

    assert offsets.shape == (100, 7)

    assert set(offsets.ravel()) == set(range(28))

    assert np.all(
        np.diff(offsets, axis=1) == 4
    )


def test_fails_for_missing_calendar():

    history, codes, calendar = fixture_data()

    with pytest.raises(ValueError):
        make_features(
            history,
            codes,
            calendar[:410],
            prediction_offsets(2),
        )


def test_invalid_horizon():

    history, codes, calendar = fixture_data()

    with pytest.raises(ValueError):
        make_features(
            history,
            codes,
            calendar,
            np.full((2, 1), 28),
        )


def test_cold_start_history():

    history, codes, calendar = fixture_data()

    history[:] = 0

    features = make_features(
        history,
        codes,
        calendar,
        prediction_offsets(2),
    )

    index = FEATURE_NAMES.index("days_since_sale")

    assert (features[:, index] == 400).all()

    assert np.isfinite(features).all()
