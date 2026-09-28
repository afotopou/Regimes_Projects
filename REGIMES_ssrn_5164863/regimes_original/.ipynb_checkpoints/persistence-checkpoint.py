
"""
regimes_original.persistence
============================

Persistence helpers for REGIMES Original.
"""

from __future__ import annotations

import json
import pickle
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence

import pandas as pd

from .config import (
    CANONICAL_DATASET_NAMES,
    DEFAULT_DATA_DIRECTORY,
    DEFAULT_STATE_DIRECTORY,
)


_CANONICAL_FILENAMES = {
    "raw_data_df": "raw_data_df.pkl",
    "economic_variables_df": "economic_variables_df.pkl",
    "ff6_df": "ff6_df.pkl",
}

_DEFAULT_STATE_EXCLUSIONS = {
    "In",
    "Out",
    "exit",
    "quit",
    "get_ipython",
    "open",
    "__builtins__",
    "__name__",
    "__doc__",
    "__package__",
    "__loader__",
    "__spec__",
}


def _copy_with_normalized_datetime_index(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    output_df = dataframe.copy()
    converted_index = pd.to_datetime(
        output_df.index,
        errors="coerce",
    )

    if converted_index.notna().all():
        original_index_name = dataframe.index.name
        output_df.index = converted_index
        output_df.index.name = original_index_name
        output_df = output_df.sort_index()

    return output_df


def save_regimes_original_data(
    raw_data_df: pd.DataFrame,
    economic_variables_df: pd.DataFrame,
    ff6_df: pd.DataFrame,
    data_dir: str | Path = DEFAULT_DATA_DIRECTORY,
    *,
    save_excel_copies: bool = True,
) -> dict[str, Path]:
    target_dir = Path(data_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    dataframes = {
        "raw_data_df": _copy_with_normalized_datetime_index(raw_data_df),
        "economic_variables_df": _copy_with_normalized_datetime_index(
            economic_variables_df
        ),
        "ff6_df": _copy_with_normalized_datetime_index(ff6_df),
    }

    saved_paths: dict[str, Path] = {}

    for name, dataframe in dataframes.items():
        pickle_path = target_dir / _CANONICAL_FILENAMES[name]
        dataframe.to_pickle(pickle_path)
        saved_paths[name] = pickle_path

        if save_excel_copies:
            dataframe.to_excel(target_dir / f"{name}.xlsx")

    manifest = {
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "canonical_datasets": list(CANONICAL_DATASET_NAMES),
        "pickle_files": {
            name: path.name
            for name, path in saved_paths.items()
        },
        "excel_copies": bool(save_excel_copies),
        "shapes": {
            name: list(dataframe.shape)
            for name, dataframe in dataframes.items()
        },
    }

    (target_dir / "regimes_original_data_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    return saved_paths


def load_regimes_original_data(
    data_dir: str | Path = DEFAULT_DATA_DIRECTORY,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    target_dir = Path(data_dir)
    paths = {
        name: target_dir / filename
        for name, filename in _CANONICAL_FILENAMES.items()
    }

    missing_paths = [
        str(path)
        for path in paths.values()
        if not path.exists()
    ]

    if missing_paths:
        missing_text = "\n  - ".join(missing_paths)
        raise FileNotFoundError(
            "The regimes_original saved data are incomplete. Missing:\n  - "
            f"{missing_text}"
        )

    raw_data_df = _copy_with_normalized_datetime_index(
        pd.read_pickle(paths["raw_data_df"])
    )
    economic_variables_df = _copy_with_normalized_datetime_index(
        pd.read_pickle(paths["economic_variables_df"])
    )
    ff6_df = _copy_with_normalized_datetime_index(
        pd.read_pickle(paths["ff6_df"])
    )

    return raw_data_df, economic_variables_df, ff6_df


def regimes_original_data_exists(
    data_dir: str | Path = DEFAULT_DATA_DIRECTORY,
) -> bool:
    target_dir = Path(data_dir)

    return all(
        (target_dir / filename).exists()
        for filename in _CANONICAL_FILENAMES.values()
    )


def save_regimes_original_excel_data(
    raw_data_df: pd.DataFrame,
    z_scores_df: pd.DataFrame,
    economic_variables_df: pd.DataFrame,
    file_path: str | Path = (
        "macro_zscores_regimes_original_new.xlsx"
    ),
) -> Path:
    """
    Save raw, z-score, and final economic-variable tables to one workbook.
    """
    output_path = Path(file_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(
        output_path,
        engine="openpyxl",
    ) as writer:
        raw_data_df.to_excel(
            writer,
            sheet_name="raw_data",
        )
        z_scores_df.to_excel(
            writer,
            sheet_name="z_scores",
        )
        economic_variables_df.to_excel(
            writer,
            sheet_name="economic_variables",
        )

    return output_path


def load_regimes_original_excel_data(
    file_path: str | Path = (
        "macro_zscores_regimes_original_new.xlsx"
    ),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load raw, z-score, and final economic-variable tables from one workbook.
    """
    input_path = Path(file_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Workbook not found: {input_path}"
        )

    required_sheets = {
        "raw_data",
        "z_scores",
        "economic_variables",
    }

    with pd.ExcelFile(
        input_path,
        engine="openpyxl",
    ) as workbook:
        missing_sheets = (
            required_sheets - set(workbook.sheet_names)
        )

        if missing_sheets:
            missing_text = ", ".join(sorted(missing_sheets))
            raise ValueError(
                "Workbook is missing required sheets: "
                f"{missing_text}"
            )

        raw_data_df = pd.read_excel(
            workbook,
            sheet_name="raw_data",
            index_col=0,
        )
        z_scores_df = pd.read_excel(
            workbook,
            sheet_name="z_scores",
            index_col=0,
        )
        economic_variables_df = pd.read_excel(
            workbook,
            sheet_name="economic_variables",
            index_col=0,
        )

    for dataframe in (
        raw_data_df,
        z_scores_df,
        economic_variables_df,
    ):
        dataframe.index = pd.to_datetime(
            dataframe.index,
            errors="raise",
        )
        dataframe.sort_index(inplace=True)

    return (
        raw_data_df,
        z_scores_df,
        economic_variables_df,
    )


def _is_state_candidate(
    name: str,
    value: Any,
) -> bool:
    if name.startswith("_") or name in _DEFAULT_STATE_EXCLUSIONS:
        return False

    if isinstance(
        value,
        (types.ModuleType, types.FunctionType, type),
    ):
        return False

    return True


def _get_state_serializer() -> tuple[Any, str]:
    try:
        import cloudpickle
    except ImportError:
        return pickle, "pickle"

    return cloudpickle, "cloudpickle"


def save_regimes_original_state(
    path: str | Path | None = None,
    namespace: Mapping[str, Any] | None = None,
    *,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    overwrite: bool = True,
) -> Path:
    if namespace is None:
        raise ValueError(
            "namespace is required. In Jupyter, pass globals()."
        )

    if path is None:
        DEFAULT_STATE_DIRECTORY.mkdir(
            parents=True,
            exist_ok=True,
        )
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_path = (
            DEFAULT_STATE_DIRECTORY
            / f"regimes_original_state_{timestamp}.pkl"
        )
    else:
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    if checkpoint_path.exists() and not overwrite:
        raise FileExistsError(
            f"Checkpoint already exists: {checkpoint_path}"
        )

    excluded_names = set(exclude or ())
    selected_state: dict[str, Any] = {}

    if include is not None:
        for name in include:
            if name in excluded_names:
                continue
            if name not in namespace:
                raise KeyError(
                    f"Variable not found in namespace: {name}"
                )
            selected_state[name] = namespace[name]
    else:
        for name, value in namespace.items():
            if name in excluded_names:
                continue
            if _is_state_candidate(name, value):
                selected_state[name] = value

    serializer, serializer_name = _get_state_serializer()

    payload = {
        "metadata": {
            "format": "regimes_original_state",
            "format_version": 1,
            "saved_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "serializer": serializer_name,
            "variable_names": sorted(selected_state),
        },
        "state": selected_state,
    }

    with checkpoint_path.open("wb") as file:
        serializer.dump(payload, file)

    return checkpoint_path


def load_regimes_original_state(
    path: str | Path,
    target_namespace: MutableMapping[str, Any] | None = None,
    *,
    restore: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    checkpoint_path = Path(path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    serializer, _ = _get_state_serializer()

    with checkpoint_path.open("rb") as file:
        payload = serializer.load(file)

    if (
        not isinstance(payload, dict)
        or payload.get("metadata", {}).get("format")
        != "regimes_original_state"
        or "state" not in payload
    ):
        raise RuntimeError(
            "The file is not a recognized "
            "regimes_original state checkpoint."
        )

    state = payload["state"]

    if restore:
        if target_namespace is None:
            raise ValueError(
                "target_namespace is required when restore=True."
            )

        collisions = sorted(
            set(state).intersection(target_namespace)
        )

        if collisions and not overwrite:
            collision_text = ", ".join(collisions[:10])
            raise KeyError(
                "Restoration would overwrite existing names: "
                f"{collision_text}"
            )

        target_namespace.update(state)

    return state
