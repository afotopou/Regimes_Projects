"""
regimes_original.distances
==========================

Economic-distance calculations used in the original REGIMES paper.

The core distance is the Euclidean distance between the current economic-state
vector and each fully observed historical state vector.

Timing convention
-----------------
For target month T, only dates strictly earlier than T are included in the
distance output.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def distance_econ(
    data_df: pd.DataFrame,
    target_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """
    Compute historical Euclidean distances to one target economic state.

    Parameters
    ----------
    data_df : pandas.DataFrame
        Economic variables indexed by date.
    target_date : str or pandas.Timestamp
        Target month T.

    Returns
    -------
    pandas.DataFrame
        One-column DataFrame named ``distance`` indexed by historical dates
        strictly earlier than T.

    Raises
    ------
    ValueError
        If T is absent after rows containing any missing values are removed.

    Methodology
    -----------
    For each historical month M < T:

    ``distance(M, T) = sqrt(sum_j (x_(M,j) - x_(T,j))^2)``

    Notes
    -----
    This reproduces the notebook implementation exactly.
    """
    data = data_df.copy()
    data.index = pd.to_datetime(data.index)

    target_timestamp = pd.to_datetime(target_date)

    data = data.dropna(how="any")

    if target_timestamp not in data.index:
        raise ValueError(
            f"{target_timestamp.date()} not found in dataframe "
            "after dropping NaNs"
        )

    target_vector = data.loc[target_timestamp]
    historical_data = data.loc[data.index < target_timestamp]

    distances = (
        ((historical_data - target_vector) ** 2)
        .sum(axis=1) ** 0.5
    )

    return pd.DataFrame(
        distances,
        columns=["distance"],
    )


def compute_distance_ewma(
    data_df: pd.DataFrame,
    lookbacks: list[int],
) -> pd.DataFrame:
    """
    Compute the EWMA summary of historical distances for every target month.

    Parameters
    ----------
    data_df : pandas.DataFrame
        Economic variables indexed by date.
    lookbacks : list of int
        EWMA lookback values N. The smoothing coefficient is ``alpha = 1/N``.

    Returns
    -------
    pandas.DataFrame
        Indexed by target month. One column is produced per lookback, named
        ``ewma_N<N>_hl<rounded_half_life>``, plus ``mean_ewma``.

    Methodology
    -----------
    For each month M:

    1. Compute all historical distances to M using ``distance_econ``.
    2. Apply an EWMA to that historical distance sequence.
    3. Record the final EWMA value.
    4. Average across lookback columns to obtain ``mean_ewma``.

    Notes
    -----
    EWMA uses ``adjust=False`` exactly as in the notebook.
    """
    data = data_df.copy()
    data.index = pd.to_datetime(data.index)
    data = data.sort_index()

    results = []

    for month in data.index:
        try:
            distance_df = distance_econ(
                data,
                month.strftime("%Y-%m-%d"),
            )
        except ValueError:
            continue

        if distance_df.empty:
            continue

        row = {"date": month}

        for lookback in lookbacks:
            alpha = 1 / lookback

            ewma_series = (
                distance_df["distance"]
                .ewm(
                    alpha=alpha,
                    adjust=False,
                )
                .mean()
            )

            half_life = (
                -np.log(2)
                / np.log(1 - alpha)
            )

            column_name = (
                f"ewma_N{lookback}_"
                f"hl{int(round(half_life))}"
            )

            row[column_name] = ewma_series.iloc[-1]

        results.append(row)

    distance_econ_ewma_df = (
        pd.DataFrame(results)
        .set_index("date")
        .sort_index()
    )

    distance_econ_ewma_df["mean_ewma"] = (
        distance_econ_ewma_df.mean(axis=1)
    )

    return distance_econ_ewma_df
