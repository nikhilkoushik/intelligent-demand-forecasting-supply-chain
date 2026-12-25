import pandas as pd
import pytest

from src.forecasting.freeze_forecasts import (
    load_policy,
    compare_frame,
    compare_reference,
    generate,
)


def test_frozen_policy_integrity():

    policy = load_policy()

    assert policy["calibration_origin"] == 1885

    assert policy["final_evaluation_origin"] == 1913

    assert policy["automatic_inventory_actions"] is False


def test_existing_output_cannot_be_overwritten(
    tmp_path,
):

    existing = tmp_path / "existing_run"

    existing.mkdir()

    marker = existing / "manifest.json"

    marker.write_text(
        "original evidence",
        encoding="utf-8",
    )

    with pytest.raises(FileExistsError):
        generate(existing)

    assert marker.read_text(
        encoding="utf-8"
    ) == "original evidence"


def test_content_comparison_ignores_row_order():

    original = pd.DataFrame({
        "item_id": ["A", "B"],
        "predicted_units": [1.5, 2.5],
    })

    reordered = original.iloc[::-1]

    compare_frame(
        "test forecast",
        reordered,
        original,
        ["item_id"],
    )


def test_content_comparison_detects_changed_values():

    original = pd.DataFrame({
        "item_id": ["A", "B"],
        "predicted_units": [1.5, 2.5],
    })

    changed = original.copy()

    changed.loc[0, "predicted_units"] = 999.0

    with pytest.raises(AssertionError):

        compare_frame(
            "test forecast",
            changed,
            original,
            ["item_id"],
        )


def test_unrecognized_reference_manifest_rejected(
    tmp_path,
):

    (tmp_path / "manifest.json").write_text(
        "{}",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Unexpected reference manifest",
    ):

        compare_reference(
            tmp_path,
            None,
            None,
            None,
            None,
        )
