import numpy as np
import pytest

from src.forecasting.hybrid_engine import (
    forecast_hybrid,
)

from src.forecasting.forecast_uncertainty import (
    calibrate_intervals,
    apply_interval,
)


def test_statistical_routing_requires_no_ml():

    history = np.full((2, 400), 5.0)

    policy = {
        "routes": {
            "smooth": {
                "selected_model": "mean_28",
                "review_required": False,
            }
        }
    }

    forecast, segments, models, review = (
        forecast_hybrid(
            history,
            np.zeros((2, 4)),
            np.zeros((428, 3)),
            policy,
        )
    )

    np.testing.assert_allclose(forecast, 5)

    assert (models == "mean_28").all()

    assert not review.any()


def test_missing_route_fails_closed():

    with pytest.raises(ValueError):

        forecast_hybrid(
            np.ones((1, 400)),
            np.zeros((1, 4)),
            np.zeros((428, 3)),
            {"routes": {}},
        )


def test_interval_nonnegative_and_ordered():

    point = np.array([0, 10, 100])

    low, high = apply_interval(
        point, -2, 0.5
    )

    assert (low >= 0).all()
    assert (low <= point).all()
    assert (high >= point).all()


def test_exact_calibration():

    actual = np.ones((100, 28))

    result = calibrate_intervals(
        actual,
        actual,
        np.array(["smooth"] * 100),
        np.zeros(100, dtype=bool),
    )

    assert len(result) == 3
    assert (result["lower_residual"] == 0).all()
    assert (result["upper_residual"] == 0).all()


def test_review_population_excluded():

    actual = np.ones((100, 28))

    result = calibrate_intervals(
        actual,
        actual,
        np.array(["smooth"] * 100),
        np.ones(100, dtype=bool),
    )

    assert result.empty


def test_invalid_interval_rejected():

    with pytest.raises(ValueError):
        apply_interval(
            [10],
            0.5,
            -0.5,
        )
