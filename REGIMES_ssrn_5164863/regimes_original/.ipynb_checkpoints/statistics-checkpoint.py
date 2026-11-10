"""
regimes_original.statistics
===========================

Descriptive statistics used in the economic-state section of the original
REGIMES paper reproduction.

This module currently contains the autocorrelation summary used for the
winsorized economic variables. No methodology has been changed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_autocorrelation_summary(
    data_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute autocorrelations, mean, and standard deviation by variable.

    Parameters
    ----------
    data_df : pandas.DataFrame
        Economic variables indexed by date.

    Returns
    -------
    pandas.DataFrame
        One row per variable with columns:

        - ``acf_1m``
        - ``acf_3m``
        - ``acf_12m``
        - ``acf_36m``
        - ``acf_120m``
        - ``mean``
        - ``std``

    Notes
    -----
    This reproduces the notebook implementation exactly. Missing observations
    are removed separately for each variable before calculating statistics.
    """
    lags = {
        "acf_1m": 1,
        "acf_3m": 3,
        "acf_12m": 12,
        "acf_36m": 36,
        "acf_120m": 120,
    }

    results = {}

    for column in data_df.columns:
        series = data_df[column].dropna()
        row = {}

        for lag_name, lag in lags.items():
            row[lag_name] = (
                series.autocorr(lag=lag)
                if len(series) > lag
                else np.nan
            )

        row["mean"] = (
            series.mean()
            if len(series) > 0
            else np.nan
        )
        row["std"] = (
            series.std()
            if len(series) > 0
            else np.nan
        )

        results[column] = row

    output_df = pd.DataFrame(results).T

    output_df = output_df[
        [
            "acf_1m",
            "acf_3m",
            "acf_12m",
            "acf_36m",
            "acf_120m",
            "mean",
            "std",
        ]
    ]

    return output_df


def ff6_descriptive_stats(ff6_df, factor_cols=None):
    """
    Compute descriptive statistics for FF6 factors.

    Includes:
    - mean
    - std
    - min
    - max
    - positive / negative counts
    - positive / negative frequencies
    - sign persistence statistics:
        * average run length
        * std of run length
        * number of sign changes

    A run length is the number of consecutive months
    with the same sign before changing sign.

    Parameters
    ----------
    ff6_df : pd.DataFrame
        FF6 factor return dataframe.

    factor_cols : list or None
        Factors to analyze.

    Returns
    -------
    stats_df : pd.DataFrame
        Descriptive statistics table.
    """

    if factor_cols is None:
        factor_cols = ["MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM"]

    df = ff6_df.copy()
    df.index = pd.to_datetime(df.index)

    stats = pd.DataFrame(index=factor_cols)

    # Standard descriptive statistics
    stats["mean"] = df[factor_cols].mean()
    stats["std"] = df[factor_cols].std()
    stats["min"] = df[factor_cols].min()
    stats["max"] = df[factor_cols].max()

    stats["n_obs"] = df[factor_cols].count()

    stats["n_positive"] = (df[factor_cols] > 0).sum()
    stats["n_negative"] = (df[factor_cols] < 0).sum()
    stats["n_zero"] = (df[factor_cols] == 0).sum()

    stats["pct_positive"] = (
        stats["n_positive"] / stats["n_obs"]
    ) * 100

    stats["pct_negative"] = (
        stats["n_negative"] / stats["n_obs"]
    ) * 100

    stats["pct_zero"] = (
        stats["n_zero"] / stats["n_obs"]
    ) * 100

    # Sign persistence statistics
    avg_run_lengths = []
    std_run_lengths = []
    n_sign_changes = []

    for col in factor_cols:

        series = df[col].dropna()

        # Convert to sign series
        signs = np.sign(series)

        # Remove zeros
        signs = signs[signs != 0]

        if len(signs) == 0:
            avg_run_lengths.append(np.nan)
            std_run_lengths.append(np.nan)
            n_sign_changes.append(np.nan)
            continue

        run_lengths = []

        current_sign = signs.iloc[0]
        current_run = 1

        for s in signs.iloc[1:]:

            if s == current_sign:
                current_run += 1
            else:
                run_lengths.append(current_run)
                current_sign = s
                current_run = 1

        # Append final run
        run_lengths.append(current_run)

        run_lengths = np.array(run_lengths)

        avg_run_lengths.append(run_lengths.mean())
        std_run_lengths.append(run_lengths.std())
        n_sign_changes.append(len(run_lengths) - 1)

    stats["avg_run_length"] = avg_run_lengths
    stats["std_run_length"] = std_run_lengths
    stats["n_sign_changes"] = n_sign_changes

    return stats


def filter_ff6_by_start_date(ff6_df, start_date):
    """
    Filter FF6 dataframe to keep observations after start_date.

    Parameters
    ----------
    ff6_df : pd.DataFrame
        FF6 factor return dataframe.

    start_date : str or datetime
        First date to keep.

    Returns
    -------
    filtered_df : pd.DataFrame
        Filtered dataframe.
    """

    df = ff6_df.copy()

    df.index = pd.to_datetime(df.index)

    start_date = pd.to_datetime(start_date)

    filtered_df = df.loc[df.index >= start_date]

    return filtered_df


def annualized_sharpe(returns):
    returns = returns.dropna()
    if returns.std() == 0:
        return np.nan
    return np.sqrt(12) * returns.mean() / returns.std()
