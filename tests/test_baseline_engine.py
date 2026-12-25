import numpy as np
import pytest

from src.forecasting.baseline_engine import (
    generate_baselines,
    evaluate_forecast,
)


def test_constant_demand():
    history = np.full((3, 56), 5.0)

    forecasts = generate_baselines(history)

    for name, forecast in forecasts.items():
        assert forecast.shape == (3, 28)

        if name != "zero":
            np.testing.assert_allclose(forecast, 5)


def test_seasonal_pattern():
    week = np.arange(1, 8)
    history = np.tile(week, (1, 8))

    forecasts = generate_baselines(history)

    np.testing.assert_allclose(
        forecasts["seasonal_naive_7"],
        np.tile(week, (1, 4)),
    )


def test_nonstandard_horizon():
    history = np.ones((2, 56))

    forecasts = generate_baselines(history, horizon=10)

    for forecast in forecasts.values():
        assert forecast.shape == (2, 10)


def test_all_zero_history():
    history = np.zeros((2, 56))

    for forecast in generate_baselines(history).values():
        assert np.count_nonzero(forecast) == 0


def test_exact_forecast():
    actual = np.array([[1, 2, 3]])

    metrics = evaluate_forecast(actual, actual)

    assert metrics.daily_wape_pct == 0
    assert metrics.horizon_wape_pct == 0
    assert metrics.bias_pct == 0
    assert metrics.daily_mae == 0


def test_daily_vs_horizon_error():
    actual = [[10, 0]]
    predicted = [[0, 10]]

    metrics = evaluate_forecast(actual, predicted)

    assert metrics.daily_wape_pct == 200
    assert metrics.horizon_wape_pct == 0
    assert metrics.bias_pct == 0


def test_no_actual_demand():
    metrics = evaluate_forecast(
        [[0, 0]],
        [[2, 3]],
    )

    assert metrics.daily_wape_pct is None
    assert metrics.horizon_wape_pct is None
    assert metrics.bias_pct is None
    assert metrics.daily_mae == 2.5
    assert metrics.absolute_error == 5


def test_underforecast_bias():
    metrics = evaluate_forecast(
        [[10, 10]],
        [[5, 5]],
    )

    assert metrics.bias_pct == -50


def test_overforecast_bias():
    metrics = evaluate_forecast(
        [[10, 10]],
        [[15, 15]],
    )

    assert metrics.bias_pct == 50


def test_pooled_metrics():
    first = evaluate_forecast([[10]], [[0]])
    second = evaluate_forecast([[90]], [[90]])

    combined = first + second

    assert combined.daily_wape_pct == 10
    assert combined.horizon_wape_pct == 10
    assert combined.observations == 2


@pytest.mark.parametrize(
    "invalid",
    [-1, np.nan, np.inf, -np.inf],
)
def test_invalid_history(invalid):
    history = np.ones((1, 56))
    history[0, 0] = invalid

    with pytest.raises(ValueError):
        generate_baselines(history)


def test_insufficient_history():
    with pytest.raises(ValueError):
        generate_baselines(np.ones((1, 55)))


def test_shape_mismatch():
    with pytest.raises(ValueError):
        evaluate_forecast([[1, 2]], [[1]])


def test_negative_prediction():
    with pytest.raises(ValueError):
        evaluate_forecast([[1]], [[-1]])


@pytest.mark.parametrize(
    "horizon",
    [0, -1, True, 1.5],
)
def test_invalid_horizon(horizon):
    with pytest.raises(ValueError):
        generate_baselines(
            np.ones((1, 56)),
            horizon=horizon,
        )


def test_noninteger_actual_zero_error():
    metrics = evaluate_forecast(
        [[0, 0]],
        [[0, 0]],
    )

    assert metrics.daily_wape_pct is None
    assert metrics.daily_mae == 0
