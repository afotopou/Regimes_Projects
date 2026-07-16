"""
regimes_original.config
=======================

Central configuration values used by the reference implementation of the
original REGIMES academic paper.

This module contains names and defaults only. It does not download data or
perform calculations. Keeping these values in one place reduces duplication
between the package and the reproduction notebook.

Methodological rule
-------------------
The values in this module reproduce the current notebook defaults. They are
not methodological improvements. Any future changes should be made explicitly
and tested separately.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


DEFAULT_START_DATE = "1940-01-01"
"""Default starting date for the macroeconomic panel."""

DEFAULT_END_DATE = pd.Timestamp.today().normalize()
"""Default ending date for data downloads."""

FF6_FACTOR_COLUMNS = (
    "MKT_RF",
    "SMB",
    "HML",
    "RMW",
    "CMA",
    "MOM",
)
"""Canonical names of the six Fama-French factors used by the project."""

CANONICAL_DATASET_NAMES = (
    "raw_data_df",
    "economic_variables_df",
    "ff6_df",
)
"""Names of the three canonical DataFrames saved by the original-paper reproduction notebook."""

DEFAULT_DATA_DIRECTORY = Path("data")
"""Default project-relative directory for canonical saved DataFrames."""

DEFAULT_STATE_DIRECTORY = Path("state")
"""Default project-relative directory for serialized notebook states."""
