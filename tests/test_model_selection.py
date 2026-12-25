import pandas as pd
import pytest

from src.forecasting.model_selection import (
    choose_model,
    DEVELOPMENT_ORIGINS,
    STATISTICAL_MODELS,
)


def make_results(ml_errors):

    rows = []

    for index, origin in enumerate(
        DEVELOPMENT_ORIGINS
    ):

        for model in (
            *STATISTICAL_MODELS,
            "global_lightgbm",
        ):

            if model == "global_lightgbm":
                error = ml_errors[index]

            elif model == "mean_28":
                error = 30

            else:
                error = 40

            rows.append({
                "origin": origin,
                "model": model,
                "actual_units": 100,
                "observations": 280,
                "series_count": 10,
                "horizon_absolute_error": error,
            })

    return pd.DataFrame(rows)


def test_ml_selected_when_improvement_is_consistent():

    result = choose_model(
        make_results([25, 25, 25, 25])
    )

    assert result["selected_model"] == "global_lightgbm"
    assert result["ml_fold_wins"] == 4


def test_small_improvement_rejected():

    result = choose_model(
        make_results([29.5] * 4)
    )

    assert result["selected_model"] == "mean_28"


def test_inconsistent_improvement_rejected():

    result = choose_model(
        make_results([1, 1, 40, 40])
    )

    assert result["selected_model"] == "mean_28"
    assert result["ml_fold_wins"] == 2


def test_missing_fold_rejected():

    rows = make_results([25] * 4)

    rows = rows.iloc[:-1]

    with pytest.raises(ValueError):
        choose_model(rows)


def test_different_populations_rejected():

    rows = make_results([25] * 4)

    rows.loc[0, "actual_units"] = 999

    with pytest.raises(ValueError):
        choose_model(rows)


def test_duplicate_record_rejected():

    rows = make_results([25] * 4)

    rows = pd.concat([
        rows,
        rows.iloc[[0]],
    ])

    with pytest.raises(ValueError):
        choose_model(rows)
