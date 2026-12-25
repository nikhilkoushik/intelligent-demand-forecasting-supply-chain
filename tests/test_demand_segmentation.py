import numpy as np
import pytest

from src.forecasting.demand_segmentation import (
    classify_demand,
)

from src.forecasting.intermittent_models import (
    generate_intermittent_forecasts,
)


def test_smooth():
    result = classify_demand([[4] * 180])

    assert result.labels[0] == "smooth"
    assert result.adi[0] == 1
    assert result.cv_squared[0] == 0


def test_erratic():
    result = classify_demand([[1, 20] * 90])

    assert result.labels[0] == "erratic"


def test_intermittent():
    result = classify_demand([[4, 0, 0] * 60])

    assert result.labels[0] == "intermittent"


def test_lumpy():
    result = classify_demand(
        [[1, 0, 0, 20, 0, 0] * 30]
    )

    assert result.labels[0] == "lumpy"


def test_no_observed_sales():
    result = classify_demand([[0] * 180])

    assert result.labels[0] == "no_observed_sales"
    assert np.isnan(result.adi[0])


def test_no_recent_sales():
    result = classify_demand(
        [[5] * 30 + [0] * 180]
    )

    assert result.labels[0] == "no_recent_sales"


def test_short_observed_history():
    result = classify_demand(
        [[0] * 170 + [5] * 10]
    )

    assert result.labels[0] == "short_observed_history"


def test_pre_first_sale_days_excluded():
    result = classify_demand(
        [[0] * 150 + [5] * 30]
    )

    assert result.labels[0] == "smooth"
    assert result.observed_age_days[0] == 30
    assert result.adi[0] == 1


def test_only_one_positive_observation():
    result = classify_demand(
        [[5] + [0] * 179]
    )

    assert result.labels[0] == "insufficient_evidence"
    assert np.isnan(result.cv_squared[0])


def test_intermittent_forecasts_nonnegative():
    result = generate_intermittent_forecasts(
        [[1, 0, 0, 5] * 45]
    )

    for forecast in result.values():
        assert forecast.shape == (1, 28)
        assert np.isfinite(forecast).all()
        assert (forecast >= 0).all()


def test_intermittent_models_zero_history():
    result = generate_intermittent_forecasts(
        [[0] * 180]
    )

    for forecast in result.values():
        assert np.count_nonzero(forecast) == 0


def test_tsb_declines_after_sales_cease():
    active = [[5] * 90]

    inactive = [[5] * 90 + [0] * 90]

    active_forecast = generate_intermittent_forecasts(
        active
    )

    inactive_forecast = generate_intermittent_forecasts(
        inactive
    )

    assert (
        inactive_forecast["tsb"][0, 0]
        < active_forecast["tsb"][0, 0]
    )


def test_constant_sales():
    result = generate_intermittent_forecasts(
        [[5] * 180]
    )

    np.testing.assert_allclose(result["tsb"], 5)

    np.testing.assert_allclose(
        result["croston_sba"],
        4.75,
    )


@pytest.mark.parametrize("alpha", [0, -1, 1.5])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        generate_intermittent_forecasts(
            [[1] * 180],
            alpha=alpha,
        )
