"""
Excel persistence for long-running REGIMES extension timing cases.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def save_extension_timing_case(
    weights_df,
    predicted_returns_df,
    file_path,
    metadata=None,
):
    """
    Save one timing case to an Excel workbook.

    Sheets
    ------
    - ``weights``
    - ``predicted_returns``
    - ``run_metadata``
    """
    output_path = Path(file_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metadata_dict = dict(metadata or {})
    metadata_dict.setdefault(
        "saved_at_utc",
        datetime.now(timezone.utc).isoformat(),
    )

    metadata_rows = []
    for key, value in metadata_dict.items():
        if isinstance(value, (list, tuple, dict)):
            value = json.dumps(value)
        metadata_rows.append(
            {"parameter": key, "value": value}
        )

    metadata_df = pd.DataFrame(metadata_rows)

    with pd.ExcelWriter(
        output_path,
        engine="openpyxl",
    ) as writer:
        weights_df.to_excel(
            writer,
            sheet_name="weights",
        )
        predicted_returns_df.to_excel(
            writer,
            sheet_name="predicted_returns",
        )
        metadata_df.to_excel(
            writer,
            sheet_name="run_metadata",
            index=False,
        )

    return output_path


def load_extension_timing_case(file_path):
    """
    Load one saved extension timing case.
    """
    input_path = Path(file_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Timing case workbook not found: {input_path}"
        )

    weights_df = pd.read_excel(
        input_path,
        sheet_name="weights",
        index_col=0,
        parse_dates=True,
    )
    predicted_returns_df = pd.read_excel(
        input_path,
        sheet_name="predicted_returns",
        index_col=0,
        parse_dates=True,
    )
    metadata_df = pd.read_excel(
        input_path,
        sheet_name="run_metadata",
    )

    for dataframe in (
        weights_df,
        predicted_returns_df,
    ):
        dataframe.index = pd.to_datetime(dataframe.index)
        dataframe.sort_index(inplace=True)

    metadata = {}

    for _, row in metadata_df.iterrows():
        key = row["parameter"]
        value = row["value"]

        if isinstance(value, str):
            stripped = value.strip()
            if (
                (stripped.startswith("[") and stripped.endswith("]"))
                or
                (stripped.startswith("{") and stripped.endswith("}"))
            ):
                try:
                    value = json.loads(stripped)
                except json.JSONDecodeError:
                    pass

        metadata[key] = value

    return weights_df, predicted_returns_df, metadata
