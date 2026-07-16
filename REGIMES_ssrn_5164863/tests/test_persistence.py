from pathlib import Path

import pandas as pd

from regimes_original.persistence import (
    load_regimes_original_data,
    load_regimes_original_state,
    regimes_original_data_exists,
    save_regimes_original_data,
    save_regimes_original_state,
)


def test_canonical_data_round_trip(tmp_path: Path) -> None:
    index = pd.date_range("2000-01-31", periods=3, freq="ME")
    raw_data_df = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=index)
    economic_variables_df = pd.DataFrame({"z": [0.1, 0.2, 0.3]}, index=index)
    ff6 = pd.DataFrame({"MKT_RF": [0.01, -0.02, 0.03]}, index=index)

    save_regimes_original_data(
        raw_data_df,
        economic_variables_df,
        ff6,
        data_dir=tmp_path,
        save_excel_copies=False,
    )

    assert regimes_original_data_exists(tmp_path)
    loaded_raw_data_df, loaded_economic_variables_df, loaded_ff6 = load_regimes_original_data(
        tmp_path
    )

    pd.testing.assert_frame_equal(raw_data_df, loaded_raw_data_df)
    pd.testing.assert_frame_equal(economic_variables_df, loaded_economic_variables_df)
    pd.testing.assert_frame_equal(ff6, loaded_ff6)


def test_state_round_trip(tmp_path: Path) -> None:
    checkpoint = tmp_path / "state.pkl"
    namespace = {
        "a": 1,
        "table": pd.DataFrame({"x": [1, 2]}),
    }

    save_regimes_original_state(
        checkpoint,
        namespace=namespace,
        include=["a", "table"],
    )
    state = load_regimes_original_state(checkpoint)

    assert state["a"] == 1
    pd.testing.assert_frame_equal(state["table"], namespace["table"])
