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
    data,
    T,
    distance_metric="euclidean",
):
    """
    Compute distances between the economic state at T
    and all strictly earlier economic states.

    Parameters
    ----------
    data : pd.DataFrame
        Economic variables indexed by date.

    T : datetime-like
        Target date.

    distance_metric : {"euclidean", "mahalanobis"}, default "euclidean"
        Distance metric used to compare economic states.

    Returns
    -------
    pd.DataFrame
        Historical dates with column "distance".
    """

    if distance_metric not in {"euclidean", "mahalanobis"}:
        raise ValueError(
            "distance_metric must be 'euclidean' or 'mahalanobis'."
        )

    data = data.copy()
    data.index = pd.to_datetime(data.index)
    T = pd.to_datetime(T)

    if T not in data.index:
        raise ValueError(f"{T} not found in data index.")

    data = data.dropna(how="any")

    if T not in data.index:
        return pd.DataFrame(columns=["distance"])

    historical_data = data.loc[data.index < T]

    if historical_data.empty:
        return pd.DataFrame(columns=["distance"])

    x_T = data.loc[T].to_numpy(dtype=float)
    X_hist = historical_data.to_numpy(dtype=float)

    # ----------------------------------------------------------
    # Euclidean
    # ----------------------------------------------------------
    if distance_metric == "euclidean":

        differences = X_hist - x_T

        distances = np.sqrt(
            np.sum(differences ** 2, axis=1)
        )

    # ----------------------------------------------------------
    # Mahalanobis
    # ----------------------------------------------------------
    else:

        if len(historical_data) < 2:
            return pd.DataFrame(columns=["distance"])

        covariance_matrix = np.cov(
            X_hist,
            rowvar=False,
            ddof=1,
        )

        covariance_inverse = np.linalg.pinv(
            covariance_matrix
        )

        differences = X_hist - x_T

        squared_distances = np.einsum(
            "ij,jk,ik->i",
            differences,
            covariance_inverse,
            differences,
        )

        squared_distances = np.maximum(
            squared_distances,
            0.0,
        )

        distances = np.sqrt(squared_distances)

    return pd.DataFrame(
        {"distance": distances},
        index=historical_data.index,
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
