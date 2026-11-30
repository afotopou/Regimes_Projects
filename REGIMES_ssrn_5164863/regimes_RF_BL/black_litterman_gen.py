"""REGIMES Generalized Black-Litterman and Portfolio Construction Module.

Version
-------
Version 1.3 generalized-equilibrium development module.

Purpose
-------
This module implements the portfolio-construction stage of the REGIMES
framework. It reuses the generalized Random-Forest module and the externally
precomputed equilibrium/covariance bundle for empirical confidence
calibration and Black-Litterman construction, then performs:

1. construction of absolute and relative Black-Litterman views;
2. Idzorek/Walters conversion of view confidence into Omega;
3. Black-Litterman posterior-return and posterior-covariance estimation;
4. constrained portfolio optimization with CVXPY;
5. monthly walk-forward portfolio backtesting;
6. portfolio-performance comparison and graphing.

Design principles
-----------------
- The optimization universe remains the original FF factor basis.
- Relative portfolios such as ``HML_minus_CMA`` are views, not optimization
  assets.
- Relative and absolute views are represented through the P matrix.
- The generalized RF pipeline precomputes equilibrium returns and covariance;
  this module consumes those exact Pi_t and Sigma_t objects without re-estimation.
- Existing generalized REGIMES functions compute the empirical calibration
  function C_f(z); this module does not duplicate that logic.
- Each view may have a different empirical confidence.
- Confidence is mapped into diagonal Idzorek uncertainty view by view.
- Black-Litterman inference and portfolio optimization remain separate stages.
- The posterior outputs can therefore be used with increasingly sophisticated
  constraints without changing the BL implementation.

Typical optimization and view universes
---------------------------------------
The optimization assets remain the original FF basis::

    asset_names = [
        "CMA",
        "HML",
        "SMB",
        "MOM",
        "MKT_RF",
        "RMW",
    ]

The selected views may include relative combinations::

    view_names = [
        "CMA",
        "HML_minus_CMA",
        "SMB",
        "MOM",
        "MKT_RF",
        "RMW",
    ]

With this ordering, ``HML_minus_CMA`` becomes the P row::

    [-1, 1, 0, 0, 0, 0]

because the optimization columns are::

    [CMA, HML, SMB, MOM, MKT_RF, RMW]

Required dependencies
---------------------
- numpy
- pandas
- matplotlib
- cvxpy
- the generalized REGIMES RF module (rf_walkforward_gen)

Quick start
-----------

Example 1: Generalized RF inputs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The generalized Black-Litterman module does not use an ``rf_api`` object.
The generalized RF stage is expected to have already created the prediction
objects and an ``equilibrium_data`` dictionary, for example with labels such as::

    CAPM_expanding
    CAPM_120
    CAPM_180
    CAPM_240

Example 2: Build the view matrix
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    P = build_view_matrix(
        asset_names=asset_names,
        view_names=view_names,
    )

Example 3: Fit empirical calibration functions and produce gamma
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
This step reuses the generalized REGIMES functions for C_f(z) and calibrated
views::

    calibration = prepare_bl_calibration_gen(
        predicted_returns_df=monthly_predictions_df_prod,
        view_returns_df=ff6_df_rel,
        view_names=view_names,
        equilibrium_data=equilibrium_data,
        equilibrium_label="CAPM_120",
        method="equal_frequency_bins",
        calibration_target="sign_success",
        n_bins=5,
        min_bin_obs=6,
        confidence_transform="auto",
    )

The returned dictionary contains::

    calibration["calibration_functions"]
    calibration["calibration_data"]
    calibration["calibration_summary"]
    calibration["raw_predictions"]
    calibration["calibrated_views"]
    calibration["gamma"]
    calibration["view_details"]

Example 4: Inspect one month's BL inputs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The prior and covariance are indexed by the information month t, while the
prediction is indexed by the realized return month t+1. Both are retrieved
from the same precomputed equilibrium specification::

    prior_df, prior_sigma_df = compute_asset_prior_series_gen(
        equilibrium_data=equilibrium_data,
        equilibrium_label="CAPM_120",
        asset_names=asset_names,
    )

    covariance_by_date = compute_progressive_covariance_gen(
        equilibrium_data=equilibrium_data,
        equilibrium_label="CAPM_120",
        asset_names=asset_names,
    )

    inputs = build_bl_view_inputs(
        prediction_date="2020-01-31",
        asset_returns_df=ff6_df_rel[asset_names],
        calibration_bundle=calibration,
        asset_names=asset_names,
        view_names=view_names,
        p_matrix=P,
        prior_df=prior_df,
        covariance_by_date=covariance_by_date,
        tau=0.05,
        q_mode="raw",
    )

The main returned objects are::

    inputs["prior_returns"]
    inputs["covariance"]
    inputs["p_matrix"]
    inputs["q_views"]
    inputs["confidences"]
    inputs["omega"]
    inputs["view_diagnostics"]

Example 5: Compute the Black-Litterman posterior
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    posterior = compute_black_litterman_posterior(
        covariance=inputs["covariance"],
        prior_returns=inputs["prior_returns"],
        p_matrix=inputs["p_matrix"],
        q_views=inputs["q_views"],
        confidences=inputs["confidences"],
        tau=0.05,
        omega=inputs["omega"],
        use_pypfopt=True,
    )

The main returned objects are::

    posterior["posterior_returns"]
    posterior["posterior_covariance"]
    posterior["omega"]
    posterior["diagnostics"]

Example 6: Optimize one posterior
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    optimization = optimize_bl_posterior(
        posterior_returns=posterior["posterior_returns"],
        posterior_covariance=inputs["covariance"],
        objective="max_quadratic_utility",
        risk_aversion=3.0,
        weight_bounds=(-1.0, 1.0),
        net_exposure=1.0,
        gross_exposure_limit=None,
    )

    weights = optimization["weights"]

Example 7: Run the complete monthly BL backtest
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The recommended baseline uses the raw RF forecast as Q and empirical gamma
only through Idzorek Omega. Pi_t and Sigma_t are selected from the same
generalized equilibrium specification::

    bl_results = run_bl_portfolio_backtest_gen(
        asset_returns_df=ff6_df_rel[asset_names],
        calibration_bundle=calibration,
        asset_names=asset_names,
        view_names=view_names,
        equilibrium_data=equilibrium_data,
        equilibrium_label="CAPM_120",
        tau=0.05,
        q_mode="raw",
        optimizer_objective="max_quadratic_utility",
        risk_aversion=3.0,
        weight_bounds=(-1.0, 1.0),
        net_exposure=1.0,
        gross_exposure_limit=None,
        start="2000-02-28",
        end="2025-12-31",
        verbose=True,
    )

Important outputs include::

    bl_results["weights"]
    bl_results["portfolio_returns"]
    bl_results["posterior_returns"]
    bl_results["posterior_covariance_by_date"]
    bl_results["omega_by_date"]
    bl_results["view_diagnostics_by_date"]
    bl_results["diagnostics"]

Example 8: Compare and graph portfolios
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    comparison = compare_portfolios(
        {
            "BL": bl_results["portfolio_returns"],
            "Equal Weight": bl_results["equal_weight_returns"],
        },
        periods_per_year=12,
    )

    fig, ax = plot_cumulative_returns(
        {
            "BL": bl_results["portfolio_returns"],
            "Equal Weight": bl_results["equal_weight_returns"],
        }
    )


Confidence and Q specifications
-------------------------------

``q_mode='raw'``
    Q is the raw RF prediction. Empirical walk-forward gamma enters only
    through Idzorek Omega. Confidence therefore affects Omega but does not
    shrink Q.

``q_mode='raw_fixed_confidence'``
    Q is the raw RF prediction and Idzorek Omega uses a user-specified
    fixed confidence rather than empirical gamma. Because this mode does
    not require empirical gamma or calibrated views, it can retain the
    initial months before empirical calibration becomes available.

    Under the Walters/Idzorek shortcut,

        Omega_k = tau * ((1 - c_k) / c_k) * (P_k Sigma P_k')

    so ``fixed_confidence=0.5`` gives

        Omega_k = tau * (P_k Sigma P_k')

    which reproduces the original diagonal He-Litterman uncertainty scale.

``q_mode='calibrated'``
    Q is first shrunk toward equilibrium using the empirical calibrated
    confidence gamma, and the same empirical gamma is also used in
    Idzorek Omega. This is the deliberately conservative double-shrinkage
    specification: calibration affects both Q and Omega.

``q_mode='calibrated_q_fixed_confidence'``
    Q is the confidence-calibrated (shrunk) view, while Idzorek Omega uses
    a user-specified fixed confidence rather than the empirical gamma.
    This separates calibration of the view level Q from the confidence
    assigned to that view through Omega.

    ``fixed_confidence=0.5`` reproduces the diagonal He-Litterman Omega
    scale while retaining the calibrated Q.

    ``fixed_confidence=1.0`` represents effectively unit confidence in
    the calibrated Q. Numerically, the Idzorek helper clips confidence
    below one, so Omega becomes very small rather than exactly zero and
    the posterior view approaches the calibrated Q.

Section map
-----------
1. General helpers
2. General helpers
3. View matrix construction
4. Generalized empirical calibration interface
5. Precomputed prior and covariance interface
6. Idzorek Omega and Black-Litterman posterior
7. Single-date BL inputs
8. Constrained optimization
9. Monthly BL backtest
10. Portfolio comparison
11. Plotting
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots




# -----------------------------------------------------------------------------
# 1. General helpers
# -----------------------------------------------------------------------------

def _month_end(df):
    out = df.copy()
    out.index = pd.to_datetime(out.index).to_period("M").to_timestamp("M")
    return out.sort_index()


def _extract_label_gen(
    df: pd.DataFrame,
    equilibrium_label: Optional[str],
) -> pd.DataFrame:
    """Select one equilibrium-label block from prediction/view columns."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        labels = list(out.columns.get_level_values(0).unique())
        if equilibrium_label is None:
            if len(labels) != 1:
                raise ValueError(
                    "Provide equilibrium_label for MultiIndex columns."
                )
            equilibrium_label = labels[0]
        if equilibrium_label not in labels:
            raise KeyError(
                f"equilibrium_label={equilibrium_label!r} not found. "
                f"Available labels: {labels}"
            )
        out = out.xs(equilibrium_label, axis=1, level=0)
    return _month_end(out).astype(float)


def _series(values, index, name):
    if isinstance(values, pd.Series):
        out = values.reindex(index).astype(float)
    elif isinstance(values, Mapping):
        out = pd.Series(values, dtype=float).reindex(index)
    else:
        arr = np.asarray(values, dtype=float).reshape(-1)
        if len(arr) != len(index):
            raise ValueError(f"{name} length mismatch.")
        out = pd.Series(arr, index=index, dtype=float)
    if out.isna().any():
        raise ValueError(f"{name} has missing values for {list(out.index[out.isna()])}")
    return out


# -----------------------------------------------------------------------------
# 2. View matrix construction
# -----------------------------------------------------------------------------

def parse_view_name(view_name: str, asset_names: Sequence[str], separator="_minus_"):
    """Parse an absolute or simple relative view name into coefficients.

    Parameters
    ----------
    view_name : str
        Absolute view such as ``CMA`` or relative view such as
        ``HML_minus_CMA``.
    asset_names : sequence of str
        Optimization asset basis.
    separator : str
        Token separating the long and short legs of a relative view.

    Returns
    -------
    dict[str, float]
        Asset coefficients used to create one row of P.

    Examples
    --------
    >>> parse_view_name("CMA", ["CMA", "HML"])
    {'CMA': 1.0}
    >>> parse_view_name("HML_minus_CMA", ["CMA", "HML"])
    {'HML': 1.0, 'CMA': -1.0}
    """
    assets = set(asset_names)
    if view_name in assets:
        return {view_name: 1.0}
    if separator in view_name:
        left, right = view_name.split(separator, 1)
        if left in assets and right in assets:
            return {left: 1.0, right: -1.0}
    raise KeyError(f"Cannot parse view '{view_name}'.")


def build_view_matrix(
    asset_names: Sequence[str],
    view_names: Sequence[str],
    view_definitions: Optional[Mapping[str, Mapping[str, float]]] = None,
    separator: str = "_minus_",
) -> pd.DataFrame:
    """Build the Black-Litterman view matrix P.

    Parameters
    ----------
    asset_names : sequence of str
        Optimization assets and column order of P.
    view_names : sequence of str
        Absolute and relative view names.
    view_definitions : mapping or None
        Optional explicit coefficients for complex views. Explicit entries
        override automatic name parsing.
    separator : str
        Relative-view separator used by :func:`parse_view_name`.

    Returns
    -------
    pandas.DataFrame
        Rows are views and columns are optimization assets.

    Notes
    -----
    Relative views are not optimization assets. For asset order
    ``[CMA, HML, SMB, MOM, MKT_RF, RMW]``, the view
    ``HML_minus_CMA`` is represented as ``[-1, 1, 0, 0, 0, 0]``.

    Examples
    --------
    >>> P = build_view_matrix(asset_names, view_names)
    """
    assets = list(asset_names)
    definitions = dict(view_definitions or {})
    rows = []
    for view in view_names:
        coeffs = definitions.get(view, parse_view_name(view, assets, separator))
        row = pd.Series(0.0, index=assets, name=view)
        for asset, value in coeffs.items():
            if asset not in assets:
                raise KeyError(f"View '{view}' references unknown asset '{asset}'.")
            row.loc[asset] = float(value)
        rows.append(row)
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# 3. Generalized empirical calibration interface
# -----------------------------------------------------------------------------

def prepare_bl_calibration_gen(
    predicted_returns_df: pd.DataFrame,
    view_returns_df: pd.DataFrame,
    view_names: Sequence[str],
    equilibrium_data: Mapping[str, Any],
    equilibrium_label: str,
    method: str = "equal_frequency_bins",
    calibration_target: str = "sign_success",
    calibration_x: str = "signed",
    calibration_min_history: int = 24,
    calibration_window: Optional[int] = None,
    n_bins: int = 5,
    min_bin_obs: int = 5,
    bandwidth: Optional[float] = None,
    spline_smoothing: Optional[float] = None,
    enforce_monotonic: bool = False,
    confidence_transform: str = "auto",
    confidence_transform_k: float = 2.0,
    clip_gamma: bool = True,
):
    """Fit C_f(z) and produce calibrated views using generalized RF functions.

    This helper directly imports the generalized RF calibration functions. There
    is no RF API object, loader, or dynamic function container in the generalized
    Black-Litterman module.

    Parameters
    ----------
    predicted_returns_df : pandas.DataFrame
        Raw RF forecasts, optionally with MultiIndex columns
        ``(equilibrium_label, view)``.
    view_returns_df : pandas.DataFrame
        Realized returns for every requested view portfolio. Relative-view
        columns must already exist, for example ``HML_minus_CMA``.
    view_names : sequence of str
        Views to calibrate.
    equilibrium_data : mapping
        Precomputed generalized equilibrium/covariance bundle.
    equilibrium_label : str
        Label selecting the Pi_t/Sigma_t specification used by the forecasts.
    method : str
        Empirical calibration method.
    calibration_target : str
        Historical performance target used to estimate C_f(z).
    calibration_x : {'signed', 'absolute'}
        Input used by the empirical calibration function.
    calibration_min_history : int
        Minimum completed historical observations before calibration.
    calibration_window : int or None
        Most recent completed observations to use; None is expanding.
    n_bins, min_bin_obs, bandwidth, spline_smoothing : optional
        Calibration-method controls.
    enforce_monotonic : bool
        Whether the calibration fit is constrained to be monotonic.
    confidence_transform : str
        Mapping from empirical score to gamma.
    confidence_transform_k : float
        Steepness parameter used by supported smooth confidence transforms.
    clip_gamma : bool
        Whether confidence is clipped to [0, 1].

    Returns
    -------
    dict
        Calibration functions, calibration data, summary, raw predictions,
        calibrated views, gamma, detailed diagnostics, and metadata.

    Notes
    -----
    The generalized RF functions remain the single implementation of empirical
    calibration. This BL helper only orchestrates them and never recomputes
    equilibrium statistics.
    """
    try:
        from .rf_walkforward_gen import (
            fit_empirical_calibration_functions_by_factor_gen,
            compute_confidence_calibrated_views_gen,
        )
    except ImportError:
        # Allows direct execution/import when this file is not loaded as part
        # of the regimes_RF_BL package.
        from rf_walkforward_gen import (
            fit_empirical_calibration_functions_by_factor_gen,
            compute_confidence_calibrated_views_gen,
        )

    views = list(view_names)
    raw = _extract_label_gen(
        predicted_returns_df,
        equilibrium_label,
    )[views]
    realized = _month_end(view_returns_df[views]).astype(float)

    cal_fns, cal_data, cal_summary = (
        fit_empirical_calibration_functions_by_factor_gen(
            predictions_df=raw,
            returns_df=realized,
            equilibrium_data=equilibrium_data,
            equilibrium_label=equilibrium_label,
            factor_cols=views,
            method=method,
            calibration_target=calibration_target,
            calibration_x=calibration_x,
            calibration_min_history=calibration_min_history,
            calibration_window=calibration_window,
            n_bins=n_bins,
            min_bin_obs=min_bin_obs,
            bandwidth=bandwidth,
            spline_smoothing=spline_smoothing,
            enforce_monotonic=enforce_monotonic,
            confidence_transform=confidence_transform,
            confidence_transform_k=confidence_transform_k,
        )
    )

    calibrated, gamma, details = (
        compute_confidence_calibrated_views_gen(
            predicted_returns_df=raw,
            returns_df=realized,
            calibration_functions=cal_fns,
            equilibrium_data=equilibrium_data,
            equilibrium_label=equilibrium_label,
            factor_cols=views,
            clip_gamma=clip_gamma,
        )
    )

    spec = equilibrium_data[equilibrium_label]

    return {
        "calibration_functions": cal_fns,
        "calibration_data": cal_data,
        "calibration_summary": cal_summary,
        "raw_predictions": raw,
        "calibrated_views": calibrated,
        "gamma": gamma,
        "view_details": details,
        "view_returns": realized,
        "view_names": views,
        "equilibrium_label": equilibrium_label,
        "equilibrium_method": spec.get("method"),
        "equilibrium_period": spec.get("period"),
        "equilibrium_min_periods": spec.get("min_periods"),
        "calibration_method": method,
        "calibration_target": calibration_target,
        "calibration_x": calibration_x,
        "calibration_min_history": calibration_min_history,
        "calibration_window": calibration_window,
        "confidence_transform": confidence_transform,
        "confidence_transform_k": float(confidence_transform_k),
    }


# -----------------------------------------------------------------------------
# 4. Precomputed prior and covariance interface
# -----------------------------------------------------------------------------

def compute_asset_prior_series_gen(
    equilibrium_data: Mapping[str, Any],
    equilibrium_label: str,
    asset_names: Optional[Sequence[str]] = None,
):
    """Retrieve precomputed progressive equilibrium returns and volatilities.

    Parameters
    ----------
    equilibrium_data : mapping
        Output from ``build_equilibrium_covariance_gen``.
    equilibrium_label : str
        Label selecting one specification.
    asset_names : sequence of str or None
        Optimization assets to return. None returns all stored factor columns.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        Progressive equilibrium returns Pi_t and volatilities sigma_t.

    Notes
    -----
    This function does not recompute equilibrium statistics. It selects the
    exact Pi_t and sigma_t objects already used by the generalized RF pipeline.
    """
    if equilibrium_data is None:
        raise ValueError("equilibrium_data is required.")
    if equilibrium_label not in equilibrium_data:
        raise KeyError(
            f"equilibrium_label={equilibrium_label!r} not found. "
            f"Available labels: {list(equilibrium_data.keys())}"
        )

    spec = equilibrium_data[equilibrium_label]
    if "equilibrium" not in spec or "sigma" not in spec:
        raise KeyError(
            f"Equilibrium specification {equilibrium_label!r} must contain "
            "'equilibrium' and 'sigma'."
        )

    pi = _month_end(spec["equilibrium"]).astype(float)
    sigma = _month_end(spec["sigma"]).astype(float)

    if asset_names is not None:
        assets = list(asset_names)
        missing = [
            a for a in assets
            if a not in pi.columns or a not in sigma.columns
        ]
        if missing:
            raise KeyError(
                f"Assets missing from equilibrium specification "
                f"{equilibrium_label!r}: {missing}"
            )
        pi = pi.loc[:, assets]
        sigma = sigma.loc[:, assets]

    return pi.copy(), sigma.copy()


def compute_progressive_covariance_gen(
    equilibrium_data: Mapping[str, Any],
    equilibrium_label: str,
    asset_names: Optional[Sequence[str]] = None,
    ridge: float = 1e-10,
):
    """Retrieve progressive covariance matrices from a generalized bundle.

    Parameters
    ----------
    equilibrium_data : mapping
        Output from ``build_equilibrium_covariance_gen``.
    equilibrium_label : str
        Specification to select.
    asset_names : sequence of str or None
        Assets to retain and their desired order. None uses all covariance
        columns stored in the selected specification.
    ridge : float
        Small diagonal regularization added to each returned covariance matrix.

    Returns
    -------
    dict[pandas.Timestamp, pandas.DataFrame]
        Mapping from information month t to Sigma_t.

    Notes
    -----
    No covariance is estimated here. The function only converts the generalized
    RF covariance storage format, whose rows have MultiIndex (date, factor),
    into the date-keyed matrix dictionary used by the BL routines.
    """
    if equilibrium_data is None:
        raise ValueError("equilibrium_data is required.")
    if equilibrium_label not in equilibrium_data:
        raise KeyError(
            f"equilibrium_label={equilibrium_label!r} not found. "
            f"Available labels: {list(equilibrium_data.keys())}"
        )

    spec = equilibrium_data[equilibrium_label]
    if "covariance" not in spec:
        raise KeyError(
            f"Equilibrium specification {equilibrium_label!r} has no 'covariance'."
        )

    covariance = spec["covariance"]
    if not isinstance(covariance, pd.DataFrame):
        raise TypeError("Stored covariance must be a pandas DataFrame.")
    if not isinstance(covariance.index, pd.MultiIndex):
        raise TypeError(
            "Stored generalized covariance must have MultiIndex rows "
            "(date, factor)."
        )

    stored_assets = list(covariance.columns)
    assets = stored_assets if asset_names is None else list(asset_names)
    missing = [a for a in assets if a not in stored_assets]
    if missing:
        raise KeyError(
            f"Assets missing from covariance for {equilibrium_label!r}: {missing}"
        )

    dates = pd.DatetimeIndex(
        covariance.index.get_level_values(0).unique()
    ).sort_values()

    output = {}
    for date in dates:
        cov_t = covariance.xs(date, level=0)
        cov_t = cov_t.reindex(index=assets, columns=assets).astype(float)

        if cov_t.isna().all().all():
            continue
        if cov_t.isna().any().any():
            continue

        cov_t = 0.5 * (cov_t + cov_t.T)
        if ridge:
            cov_t = cov_t + float(ridge) * np.eye(len(assets))
        output[pd.Timestamp(date).to_period("M").to_timestamp("M")] = cov_t

    return output


# -----------------------------------------------------------------------------
# 5. Idzorek Omega and Black-Litterman posterior
# -----------------------------------------------------------------------------

def idzorek_omega(
    covariance: pd.DataFrame,
    p_matrix: pd.DataFrame,
    confidences,
    tau: float = 0.05,
    confidence_floor: float = 1e-6,
    confidence_ceiling: float = 1 - 1e-6,
):
    """Compute diagonal Walters/Idzorek view uncertainty Omega.

    Parameters
    ----------
    covariance : pandas.DataFrame
        Asset covariance matrix Sigma_t.
    p_matrix : pandas.DataFrame
        View matrix P.
    confidences : array-like or pandas.Series
        One confidence c_k for every view.
    tau : float
        Black-Litterman prior scaling parameter.
    confidence_floor, confidence_ceiling : float
        Numerical clipping bounds preventing division by zero or exact zero
        uncertainty.

    Returns
    -------
    pandas.DataFrame
        Diagonal K x K uncertainty matrix Omega.

    Notes
    -----
    For view k, the implemented shortcut is::

        alpha_k = (1 - c_k) / c_k
        omega_k = tau * alpha_k * (P_k Sigma P_k')

    Each view therefore has its own confidence and uncertainty.

    Examples
    --------
    >>> Omega = idzorek_omega(Sigma_t, P, confidence_t, tau=0.05)
    """
    p = p_matrix.astype(float)
    sigma = covariance.reindex(index=p.columns, columns=p.columns).astype(float)
    c = _series(confidences, p.index, "confidences").clip(
        confidence_floor, confidence_ceiling
    )
    diagonal = []
    for view in p.index:
        row = p.loc[view].to_numpy().reshape(1, -1)
        view_variance = float(row @ sigma.to_numpy() @ row.T)
        alpha = (1 - c.loc[view]) / c.loc[view]
        diagonal.append(tau * alpha * view_variance)
    return pd.DataFrame(np.diag(diagonal), index=p.index, columns=p.index)


def compute_black_litterman_posterior(
    covariance: pd.DataFrame,
    prior_returns,
    p_matrix: pd.DataFrame,
    q_views,
    confidences,
    tau: float = 0.05,
    omega: Optional[pd.DataFrame] = None,
    use_pypfopt: bool = True,
):
    """Compute Black-Litterman posterior returns and covariance.

    Parameters
    ----------
    covariance : pandas.DataFrame
        Prior asset covariance Sigma_t.
    prior_returns : array-like or pandas.Series
        Prior equilibrium returns Pi_t in the optimization-asset basis.
    p_matrix : pandas.DataFrame
        K x N view matrix P.
    q_views : array-like or pandas.Series
        K view returns Q_t.
    confidences : array-like or pandas.Series
        K empirical confidences.
    tau : float
        Black-Litterman prior scaling parameter.
    omega : pandas.DataFrame or None
        Optional view uncertainty. If omitted, :func:`idzorek_omega` is used.
    use_pypfopt : bool
        Retained for backward compatibility. The posterior is always computed
        directly with the documented Black-Litterman matrix equations.

    Returns
    -------
    dict
        ``posterior_returns``, ``posterior_covariance``, ``omega``,
        ``diagnostics``, model object, and aligned inputs.

    Diagnostics
    -----------
    Includes condition numbers for Sigma, P Sigma P', and Omega, confidence
    summaries, and the norm of the posterior shift away from Pi.

    Examples
    --------
    >>> posterior = compute_black_litterman_posterior(
    ...     covariance=inputs["covariance"],
    ...     prior_returns=inputs["prior_returns"],
    ...     p_matrix=inputs["p_matrix"],
    ...     q_views=inputs["q_views"],
    ...     confidences=inputs["confidences"],
    ...     omega=inputs["omega"],
    ... )
    """
    assets = list(covariance.columns)
    views = list(p_matrix.index)
    sigma = covariance.reindex(index=assets, columns=assets).astype(float)
    p = p_matrix.reindex(columns=assets).astype(float)
    pi = _series(prior_returns, assets, "prior_returns")
    q = _series(q_views, views, "q_views")
    c = _series(confidences, views, "confidences")
    omega = omega if omega is not None else idzorek_omega(sigma, p, c, tau)
    omega = omega.reindex(index=views, columns=views).astype(float)

    if tau <= 0:
        raise ValueError("tau must be strictly positive.")
    if not np.isfinite(sigma.to_numpy()).all():
        raise ValueError("covariance contains non-finite values.")
    if not np.isfinite(omega.to_numpy()).all():
        raise ValueError("omega contains non-finite values.")

    # Symmetrize small floating-point asymmetries before the update.
    s = 0.5 * (sigma.to_numpy() + sigma.to_numpy().T)
    pp = p.to_numpy()
    o = 0.5 * (omega.to_numpy() + omega.to_numpy().T)

    # Stable posterior-mean covariance and mean. Pseudoinverses preserve the
    # intended result when covariance or view matrices are close to singular.
    inv_tau_s = np.linalg.pinv(tau * s)
    inv_o = np.linalg.pinv(o)
    mean_cov = np.linalg.pinv(inv_tau_s + pp.T @ inv_o @ pp)
    mean = mean_cov @ (inv_tau_s @ pi.to_numpy() + pp.T @ inv_o @ q.to_numpy())

    post_ret = pd.Series(mean, index=assets, name="posterior_return")
    post_cov_array = s + mean_cov
    post_cov_array = 0.5 * (post_cov_array + post_cov_array.T)
    post_cov = pd.DataFrame(post_cov_array, index=assets, columns=assets)

    psp = p @ sigma @ p.T
    diagnostics = {
        "tau": tau,
        "n_assets": len(assets),
        "n_views": len(views),
        "asset_cov_condition_number": float(np.linalg.cond(sigma)),
        "view_cov_condition_number": float(np.linalg.cond(psp)),
        "omega_condition_number": float(np.linalg.cond(omega)),
        "min_confidence": float(c.min()),
        "max_confidence": float(c.max()),
        "mean_confidence": float(c.mean()),
        "posterior_shift_norm": float(np.linalg.norm(post_ret - pi)),
        "bl_engine": "matrix",
    }
    return {
        "posterior_returns": post_ret,
        "posterior_covariance": post_cov,
        "omega": omega,
        "diagnostics": diagnostics,
        "model": None,
        "prior_returns": pi,
        "q_views": q,
        "confidences": c,
        "p_matrix": p,
    }


# -----------------------------------------------------------------------------
# 6. Single-date BL input construction
# -----------------------------------------------------------------------------

def build_bl_view_inputs(
    prediction_date,
    asset_returns_df: pd.DataFrame,
    calibration_bundle: Mapping[str, Any],
    asset_names: Sequence[str],
    view_names: Sequence[str],
    p_matrix: pd.DataFrame,
    prior_df: pd.DataFrame,
    covariance_by_date: Mapping[pd.Timestamp, pd.DataFrame],
    tau: float = 0.05,
    q_mode: str = "raw",
    fixed_confidence: Union[float, Mapping[str, float], pd.Series] = 0.5,
):
    """Build all Black-Litterman inputs for one prediction month.

    Parameters
    ----------
    prediction_date : date-like
        Realized return month t+1.
    asset_returns_df : pandas.DataFrame
        Optimization-asset return history.
    calibration_bundle : mapping
        Output from :func:`prepare_bl_calibration_gen`.
    asset_names, view_names : sequence of str
        Optimization assets and selected views.
    p_matrix : pandas.DataFrame
        View matrix P.
    prior_df : pandas.DataFrame
        Progressive Pi_t indexed by information month.
    covariance_by_date : mapping
        Progressive Sigma_t indexed by information month.
    tau : float
        Black-Litterman prior scaling parameter.

    q_mode : {'raw', 'raw_fixed_confidence', 'calibrated',
              'calibrated_q_fixed_confidence'}
        Controls how the view Q and view uncertainty Omega are constructed.

        ``raw`` uses the raw RF forecast as Q and empirical walk-forward
        gamma in Idzorek Omega.

        ``raw_fixed_confidence`` uses the raw RF forecast as Q and a
        user-specified fixed confidence in Idzorek Omega.

        ``calibrated`` uses the confidence-calibrated (shrunk) Q and also
        uses empirical gamma in Idzorek Omega. This is the double-shrinkage
        specification.

        ``calibrated_q_fixed_confidence`` uses the confidence-calibrated
        (shrunk) Q but uses a user-specified fixed confidence in Idzorek
        Omega. This separates Q calibration from Omega confidence.

    fixed_confidence : float, mapping, or pandas.Series
        Used for ``q_mode='raw_fixed_confidence'`` and
        ``q_mode='calibrated_q_fixed_confidence'``.
    
        A scalar applies to every view; a mapping or Series may specify
        view-specific values.
    
        Values must lie in (0, 1]. The Idzorek helper clips exact unit
        confidence slightly below one for numerical stability.
    
        ``fixed_confidence=0.5`` reproduces the original diagonal
        He-Litterman uncertainty scale under the Walters/Idzorek shortcut.
    
        ``fixed_confidence=1.0`` represents effectively unit confidence,
        producing an Omega close to zero.

    Returns
    -------
    dict
        Prediction date, information date, Pi_t, Sigma_t, P, Q_t, confidence,
        Omega_t, and a per-view diagnostics table.

    Timing
    ------
    A forecast indexed at t+1 is combined with Pi_t and Sigma_t, preserving
    the forward information convention.

    Examples
    --------
    >>> inputs = build_bl_view_inputs(
    ...     "2020-01-31", ff6_df_rel[asset_names], calibration,
    ...     asset_names, view_names, P, prior_df, covariance_by_date
    ... )
    """
    pred_date = pd.Timestamp(prediction_date).to_period("M").to_timestamp("M")
    info_date = (pred_date - pd.offsets.MonthEnd(1)).to_period("M").to_timestamp("M")
    pi_t = prior_df.loc[info_date, list(asset_names)].astype(float)
    sigma_t = covariance_by_date[info_date].reindex(index=asset_names, columns=asset_names)
    raw = _month_end(calibration_bundle["raw_predictions"])

    if q_mode == "raw":
        gamma = _month_end(calibration_bundle["gamma"])
        q_t = raw.loc[pred_date, list(view_names)].astype(float)
        c_t = gamma.loc[pred_date, list(view_names)].astype(float)

    elif q_mode == "raw_fixed_confidence":
        q_t = raw.loc[pred_date, list(view_names)].astype(float)
        if np.isscalar(fixed_confidence):
            c_t = pd.Series(float(fixed_confidence), index=view_names, dtype=float)
        else:
            c_t = pd.Series(fixed_confidence, dtype=float).reindex(view_names)
            if c_t.isna().any():
                missing = list(c_t.index[c_t.isna()])
                raise ValueError(
                    "fixed_confidence is missing values for views: " + str(missing)
                )

        if ((c_t <= 0) | (c_t > 1)).any():
            raise ValueError("fixed_confidence values must lie in (0, 1].")

    elif q_mode == "calibrated":
        calibrated = _month_end(calibration_bundle["calibrated_views"])
        gamma = _month_end(calibration_bundle["gamma"])
        q_t = calibrated.loc[pred_date, list(view_names)].astype(float)
        c_t = gamma.loc[pred_date, list(view_names)].astype(float)


    elif q_mode == "calibrated_q_fixed_confidence":
        calibrated = _month_end(calibration_bundle["calibrated_views"])
        q_t = calibrated.loc[pred_date, list(view_names)].astype(float)
    
        if np.isscalar(fixed_confidence):
            c_t = pd.Series(
                float(fixed_confidence),
                index=view_names,
                dtype=float,
            )
        else:
            c_t = (
                pd.Series(fixed_confidence, dtype=float)
                .reindex(view_names)
            )
    
            if c_t.isna().any():
                missing = list(c_t.index[c_t.isna()])
                raise ValueError(
                    "fixed_confidence is missing values for views: "
                    + str(missing)
                )
    
        if ((c_t <= 0) | (c_t > 1)).any():
            raise ValueError(
                "fixed_confidence values must lie in (0, 1]."
            )

    else:
        raise ValueError(
            "q_mode must be 'raw', 'raw_fixed_confidence', 'calibrated', "
            "or 'calibrated_q_fixed_confidence'."
        )
    

    omega_t = idzorek_omega(sigma_t, p_matrix, c_t, tau)
    view_prior = p_matrix @ pi_t
    view_diag = pd.DataFrame({
        "view_prior": view_prior,
        "Q": q_t,
        "view_shift": q_t - view_prior,
        "confidence": c_t,
        "omega": np.diag(omega_t),
    })
    return {
        "prediction_date": pred_date,
        "info_date": info_date,
        "prior_returns": pi_t,
        "covariance": sigma_t,
        "p_matrix": p_matrix,
        "q_views": q_t,
        "confidences": c_t,
        "omega": omega_t,
        "view_diagnostics": view_diag,
    }


# -----------------------------------------------------------------------------
# 7. Constrained optimization
# -----------------------------------------------------------------------------

def optimize_bl_posterior(
    posterior_returns: pd.Series,
    posterior_covariance: pd.DataFrame,
    objective: str = "max_quadratic_utility",
    risk_aversion: float = 3.0,
    risk_free_rate: float = 0.0,
    weight_bounds: Tuple[float, float] = (-1.0, 1.0),
    net_exposure: Optional[float] = 1.0,
    gross_exposure_limit: Optional[float] = None,
    market_neutral: bool = False,
    additional_constraints: Optional[Sequence[Callable]] = None,
):
    """Optimize expected returns with a supplied risk covariance and CVXPY constraints.

    Parameters
    ----------
    posterior_returns : pandas.Series
        BL posterior expected returns.
    posterior_covariance : pandas.DataFrame
        Risk covariance used in portfolio optimization. The argument name is
        retained for compatibility. The REGIMES backtests use the original
        asset covariance Sigma_t, not the posterior predictive covariance.
    objective : {'max_quadratic_utility', 'max_sharpe', 'min_volatility'}
        Portfolio objective.
    risk_aversion : float
        Quadratic-utility risk-aversion coefficient.
    risk_free_rate : float
        Period-matched risk-free rate used by max Sharpe and diagnostics.
    weight_bounds : tuple[float, float]
        Lower and upper bounds for every asset weight.
    net_exposure : float or None
        Constraint on sum(w). None leaves net exposure unconstrained.
    gross_exposure_limit : float or None
        Optional L1 leverage constraint sum(abs(w)) <= limit.
    market_neutral : bool
        When True, imposes zero net exposure. It must not conflict with an
        explicitly nonzero ``net_exposure``.
    additional_constraints : sequence of callables or None
        Additional CVXPY constraints. Each callable receives the weight
        variable and returns one constraint or a sequence of constraints.

    Returns
    -------
    dict
        Optimized weights, expected performance, and CVXPY problem object.

    Examples
    --------
    >>> optimization = optimize_bl_posterior(
    ...     posterior["posterior_returns"],
    ...     inputs["covariance"],
    ...     objective="max_quadratic_utility",
    ...     risk_aversion=3.0,
    ...     weight_bounds=(-1, 1),
    ...     net_exposure=1.0,
    ... )
    """
    import cvxpy as cp

    mu = posterior_returns.astype(float).copy()
    cov_df = posterior_covariance.reindex(index=mu.index, columns=mu.index).astype(float)
    cov = cov_df.to_numpy()
    cov = 0.5 * (cov + cov.T)

    if not np.isfinite(mu.to_numpy()).all() or not np.isfinite(cov).all():
        raise ValueError("Posterior returns and covariance must be finite.")
    if risk_aversion <= 0 and objective.lower() == "max_quadratic_utility":
        raise ValueError("risk_aversion must be strictly positive.")

    # Numerical PSD repair: only shift eigenvalues that are slightly negative.
    min_eig = float(np.linalg.eigvalsh(cov).min())
    if min_eig < 0:
        cov = cov + (-min_eig + 1e-10) * np.eye(len(mu))

    lower, upper = map(float, weight_bounds)
    if lower > upper:
        raise ValueError("weight_bounds lower bound exceeds upper bound.")
    if market_neutral and net_exposure not in (None, 0, 0.0):
        raise ValueError("market_neutral=True conflicts with nonzero net_exposure.")
    net_target = 0.0 if market_neutral else net_exposure

    w = cp.Variable(len(mu), name="weights")
    constraints = [w >= lower, w <= upper]
    if net_target is not None:
        constraints.append(cp.sum(w) == float(net_target))
    if gross_exposure_limit is not None:
        if gross_exposure_limit < 0:
            raise ValueError("gross_exposure_limit must be nonnegative.")
        constraints.append(cp.norm1(w) <= float(gross_exposure_limit))

    for constraint_fn in additional_constraints or []:
        produced = constraint_fn(w)
        if isinstance(produced, (list, tuple)):
            constraints.extend(produced)
        else:
            constraints.append(produced)

    key = objective.lower()
    solver_attempts = [cp.CLARABEL, cp.SCS]

    if key == "max_quadratic_utility":
        expression = mu.to_numpy() @ w - 0.5 * float(risk_aversion) * cp.quad_form(w, cp.psd_wrap(cov))
        problem = cp.Problem(cp.Maximize(expression), constraints)
        _solve_cvxpy_problem(problem, solver_attempts)

    elif key == "min_volatility":
        problem = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))), constraints)
        _solve_cvxpy_problem(problem, solver_attempts)

    elif key == "max_sharpe":
        # Sharpe maximization is quasiconvex. We solve it by bisection over a
        # target Sharpe ratio while preserving the original portfolio constraints.
        excess = mu.to_numpy() - float(risk_free_rate)
        eigvals, eigvecs = np.linalg.eigh(cov)
        sqrt_cov = eigvecs @ np.diag(np.sqrt(np.clip(eigvals, 0, None))) @ eigvecs.T
        sharpe_parameter = cp.Parameter(nonneg=True, value=0.0)
        sharpe_constraints = list(constraints) + [
            excess @ w >= sharpe_parameter * cp.norm(sqrt_cov @ w, 2)
        ]
        feasibility_problem = cp.Problem(cp.Minimize(0), sharpe_constraints)

        low, high = 0.0, 1.0
        best_weights = None
        # Expand an upper bound until infeasible, with a conservative cap.
        for _ in range(20):
            sharpe_parameter.value = high
            _solve_cvxpy_problem(feasibility_problem, solver_attempts, allow_infeasible=True)
            if feasibility_problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                low = high
                best_weights = None if w.value is None else np.asarray(w.value).reshape(-1).copy()
                high *= 2.0
                if high > 1e4:
                    break
            else:
                break
        for _ in range(50):
            mid = 0.5 * (low + high)
            sharpe_parameter.value = mid
            _solve_cvxpy_problem(feasibility_problem, solver_attempts, allow_infeasible=True)
            if feasibility_problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                low = mid
                best_weights = None if w.value is None else np.asarray(w.value).reshape(-1).copy()
            else:
                high = mid
        if best_weights is None:
            raise RuntimeError("CVXPY could not find a feasible max-Sharpe portfolio.")
        w.value = best_weights
        problem = feasibility_problem
    else:
        raise ValueError("Unknown optimizer objective.")

    if w.value is None:
        raise RuntimeError(f"CVXPY returned no weights; status={problem.status}.")

    weights_array = np.asarray(w.value, dtype=float).reshape(-1)
    weights_array[np.abs(weights_array) < 1e-10] = 0.0
    weights = pd.Series(weights_array, index=mu.index, dtype=float)

    expected_return = float(weights @ mu)
    variance = float(weights.to_numpy() @ cov @ weights.to_numpy())
    volatility = float(np.sqrt(max(variance, 0.0)))
    sharpe = ((expected_return - risk_free_rate) / volatility) if volatility > 0 else np.nan

    return {
        "weights": weights,
        "performance": {
            "expected_return": expected_return,
            "volatility": volatility,
            "sharpe": float(sharpe) if np.isfinite(sharpe) else np.nan,
        },
        "optimizer": problem,
    }


def _solve_cvxpy_problem(problem, solver_attempts, allow_infeasible=False):
    """Solve a CVXPY problem using available solvers with safe fallbacks."""
    import cvxpy as cp

    errors = []
    installed = set(cp.installed_solvers())
    for solver in solver_attempts:
        solver_name = str(solver)
        if solver_name not in installed:
            continue
        try:
            kwargs = {"solver": solver, "verbose": False}
            if solver_name == "SCS":
                kwargs.update({"eps": 1e-7, "max_iters": 100000})
            problem.solve(**kwargs)
            if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                return
            if allow_infeasible and problem.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
                return
            errors.append(f"{solver_name}: status={problem.status}")
        except Exception as exc:
            errors.append(f"{solver_name}: {exc}")

    if allow_infeasible and problem.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
        return
    raise RuntimeError("CVXPY optimization failed. " + "; ".join(errors))


# -----------------------------------------------------------------------------
# 8. Monthly BL backtest
# -----------------------------------------------------------------------------

def run_bl_portfolio_backtest_gen(
    asset_returns_df: pd.DataFrame,
    calibration_bundle: Mapping[str, Any],
    asset_names: Sequence[str],
    view_names: Sequence[str],
    equilibrium_data: Mapping[str, Any],
    equilibrium_label: str,
    view_definitions: Optional[Mapping[str, Mapping[str, float]]] = None,
    tau: float = 0.05,
    q_mode: str = "raw",
    fixed_confidence: Union[float, Mapping[str, float], pd.Series] = 0.5,
    optimizer_objective: str = "max_quadratic_utility",
    risk_aversion: float = 3.0,
    risk_free_rate: float = 0.0,
    weight_bounds: Tuple[float, float] = (-1.0, 1.0),
    net_exposure: Optional[float] = 1.0,
    gross_exposure_limit: Optional[float] = None,
    market_neutral: bool = False,
    additional_constraints: Optional[Sequence[Callable]] = None,
    start=None,
    end=None,
    covariance_ridge: float = 1e-10,
    use_pypfopt_bl: bool = True,
    verbose: bool = True,
):
    """Run the complete monthly generalized BL inference and portfolio backtest.

    Generalized equilibrium architecture
    ------------------------------------
    The function does not estimate the prior or covariance internally.  It
    selects both from the same precomputed ``equilibrium_data`` specification:

        Pi_t     = equilibrium_data[equilibrium_label]["equilibrium"]
        Sigma_t  = equilibrium_data[equilibrium_label]["covariance"]

    This guarantees that the prior and covariance used by Black-Litterman are
    identical to those used by the generalized RF/calibration pipeline.

    Parameters
    ----------
    asset_returns_df : pandas.DataFrame
        Realized returns for the original optimization assets.
    calibration_bundle : mapping
        Output from :func:`prepare_bl_calibration_gen`, or an equivalent bundle
        containing raw predictions, calibrated views, gamma and view returns.
    asset_names : sequence of str
        Original FF asset basis.
    view_names : sequence of str
        Absolute and relative views.
    equilibrium_data : mapping
        Output from ``build_equilibrium_covariance_gen``.
    equilibrium_label : str
        Label selecting one equilibrium/covariance specification, for example
        ``CAPM_expanding`` or ``CAPM_120``.
    view_definitions : mapping or None
        Optional explicit complex-view coefficients.
    tau : float
        Black-Litterman prior scaling parameter.
    q_mode : str
        Raw-Q baseline, raw-Q fixed-confidence benchmark, or one of the
        calibrated-Q alternatives.
    fixed_confidence : float, mapping, or pandas.Series
        Used for ``q_mode='raw_fixed_confidence'`` and
        ``q_mode='calibrated_q_fixed_confidence'``.
    
        ``fixed_confidence=0.5`` corresponds to the diagonal
        He-Litterman Omega scale. ``fixed_confidence=1.0`` represents
        effectively unit view confidence; the Idzorek helper clips it
        slightly below one for numerical stability.
    optimizer_objective : str
        Objective passed to :func:`optimize_bl_posterior`.
    risk_aversion, risk_free_rate : float
        Optimization controls.
    weight_bounds : tuple
        Per-asset bounds.
    net_exposure : float or None
        Sum-of-weights constraint.
    gross_exposure_limit : float or None
        Optional leverage constraint.
    market_neutral : bool
        Market-neutral optimizer flag.
    additional_constraints : sequence or None
        Extra cvxpy constraints.
    start, end : date-like or None
        Backtest period.
    covariance_ridge : float
        Small diagonal regularization added to extracted Sigma_t matrices.
    use_pypfopt_bl : bool
        Retained for compatibility; BL inference uses the matrix implementation.
    verbose : bool
        Print annual progress and skipped-date diagnostics.

    Returns
    -------
    dict
        Weights, BL portfolio returns, equal-weight benchmark returns,
        posterior returns, posterior covariance and Omega by date, per-view
        diagnostics, run diagnostics, P, priors, covariance history, and the
        selected equilibrium label.

    Timing convention
    -----------------
    For realized month t+1, the function uses the RF prediction indexed at
    t+1 and Pi_t/Sigma_t from the precomputed equilibrium bundle at information
    month t. Optimization uses the BL posterior mean and original Sigma_t;
    the posterior predictive covariance is retained for diagnostics only.
    The optimized weights are applied to realized asset returns at t+1.
    """
    assets = _month_end(asset_returns_df[list(asset_names)]).astype(float)
    p = build_view_matrix(asset_names, view_names, view_definitions)

    prior_df, prior_sigma = compute_asset_prior_series_gen(
        equilibrium_data=equilibrium_data,
        equilibrium_label=equilibrium_label,
        asset_names=asset_names,
    )
    cov_by_date = compute_progressive_covariance_gen(
        equilibrium_data=equilibrium_data,
        equilibrium_label=equilibrium_label,
        asset_names=asset_names,
        ridge=covariance_ridge,
    )

    bundle_label = calibration_bundle.get("equilibrium_label")
    if bundle_label is not None and bundle_label != equilibrium_label:
        raise ValueError(
            "calibration_bundle equilibrium_label does not match the BL "
            f"equilibrium_label: {bundle_label!r} != {equilibrium_label!r}."
        )

    raw_predictions = _month_end(calibration_bundle["raw_predictions"])
    dates = pd.DatetimeIndex(raw_predictions.index)

    if q_mode == "raw":
        valid_gamma_dates = (
            _month_end(calibration_bundle["gamma"])
            .reindex(columns=view_names)
            .dropna(how="any")
            .index
        )
        dates = dates.intersection(valid_gamma_dates)
    elif q_mode in ("calibrated", "calibrated_q_fixed_confidence"):
        valid_calibrated_dates = (
            _month_end(calibration_bundle["calibrated_views"])
            .reindex(columns=view_names)
            .dropna(how="any")
            .index
        )
        dates = dates.intersection(valid_calibrated_dates)
        if q_mode == "calibrated":
            valid_gamma_dates = (
                _month_end(calibration_bundle["gamma"])
                .reindex(columns=view_names)
                .dropna(how="any")
                .index
            )
            dates = dates.intersection(valid_gamma_dates)
    elif q_mode != "raw_fixed_confidence":
        raise ValueError(
            "q_mode must be 'raw', 'raw_fixed_confidence', 'calibrated', "
            "or 'calibrated_q_fixed_confidence'."
        )

    if start is not None:
        start_ts = pd.Timestamp(start).to_period("M").to_timestamp("M")
        dates = dates[dates >= start_ts]
    if end is not None:
        end_ts = pd.Timestamp(end).to_period("M").to_timestamp("M")
        dates = dates[dates <= end_ts]

    weights_rows, post_rows, diag_rows = [], [], []
    realized_portfolio = {}
    omega_by_date, post_cov_by_date, view_diag_by_date = {}, {}, {}

    for i, date in enumerate(dates, 1):
        try:
            inputs = build_bl_view_inputs(
                date, assets, calibration_bundle, asset_names, view_names,
                p, prior_df, cov_by_date, tau, q_mode, fixed_confidence
            )
            posterior = compute_black_litterman_posterior(
                inputs["covariance"], inputs["prior_returns"], p,
                inputs["q_views"], inputs["confidences"], tau,
                inputs["omega"], use_pypfopt_bl
            )
            # Use the same original risk covariance as the equilibrium benchmark.
            opt = optimize_bl_posterior(
                posterior["posterior_returns"], inputs["covariance"],
                optimizer_objective, risk_aversion, risk_free_rate,
                weight_bounds, net_exposure, gross_exposure_limit,
                market_neutral, additional_constraints
            )
            if date not in assets.index or assets.loc[date].isna().any():
                continue
            w = opt["weights"]
            realized = float(w @ assets.loc[date, list(asset_names)])
            weights_rows.append(pd.Series(w, name=date))
            post_rows.append(pd.Series(posterior["posterior_returns"], name=date))
            realized_portfolio[date] = realized
            omega_by_date[date] = posterior["omega"]
            post_cov_by_date[date] = posterior["posterior_covariance"]
            view_diag_by_date[date] = inputs["view_diagnostics"]
            diag_rows.append({
                "prediction_date": date,
                "info_date": inputs["info_date"],
                "equilibrium_label": equilibrium_label,
                **posterior["diagnostics"],
                **{f"optimizer_{k}": v for k, v in opt["performance"].items()},
                "realized_portfolio_return": realized,
                "net_exposure": float(w.sum()),
                "gross_exposure": float(w.abs().sum()),
                "max_abs_weight": float(w.abs().max()),
                "status": "ok",
            })
            if verbose and (i == 1 or i % 12 == 0 or i == len(dates)):
                print(
                    f"BL portfolio [{equilibrium_label}]: "
                    f"{i}/{len(dates)} months ({100*i/len(dates):.1f}%)"
                )
        except Exception as exc:
            diag_rows.append({
                "prediction_date": date,
                "equilibrium_label": equilibrium_label,
                "status": "failed",
                "error": str(exc),
            })
            if verbose:
                print(f"Skipped {date.date()}: {exc}")

    weights_df = pd.DataFrame(weights_rows).sort_index()
    portfolio_returns = pd.Series(realized_portfolio, name="BL").sort_index()
    posterior_returns = pd.DataFrame(post_rows).sort_index()
    diagnostics = pd.DataFrame(diag_rows).set_index("prediction_date").sort_index()

    equal_weights = pd.Series(1 / len(asset_names), index=asset_names)
    equal_weight_returns = assets.reindex(portfolio_returns.index) @ equal_weights
    equal_weight_returns.name = "Equal Weight"

    return {
        "weights": weights_df,
        "portfolio_returns": portfolio_returns,
        "equal_weight_returns": equal_weight_returns,
        "posterior_returns": posterior_returns,
        "posterior_covariance_by_date": post_cov_by_date,
        "omega_by_date": omega_by_date,
        "view_diagnostics_by_date": view_diag_by_date,
        "diagnostics": diagnostics,
        "p_matrix": p,
        "asset_prior": prior_df,
        "asset_prior_sigma": prior_sigma,
        "covariance_by_date": cov_by_date,
        "q_mode": q_mode,
        "equilibrium_label": equilibrium_label,
    }



def run_equilibrium_portfolio_backtest_gen(
    asset_returns_df,
    asset_names,
    equilibrium_data,
    equilibrium_label,
    optimizer_objective="max_quadratic_utility",
    risk_aversion=3.0,
    risk_free_rate=0.0,
    weight_bounds=(-1.0, 1.0),
    net_exposure=1.0,
    gross_exposure_limit=None,
    market_neutral=False,
    additional_constraints=None,
    start=None,
    end=None,
    covariance_ridge=1e-10,
    verbose=True,
):
    """
    Walk-forward portfolio optimization using only precomputed equilibrium inputs.

    This is the no-view benchmark for the generalized Black-Litterman portfolio.

    For realized month t+1:
        expected returns = Pi_t
        covariance       = Sigma_t
        weights          = optimizer(Pi_t, Sigma_t)
        realized return  = w_t' r_{t+1}

    The equilibrium mean and covariance are not recomputed here. Both are taken
    from one specification in ``equilibrium_data``, ensuring that RF training,
    calibration, the BL prior, and the no-view benchmark use the same Pi_t and
    Sigma_t objects.

    Parameters
    ----------
    asset_returns_df : pandas.DataFrame
        Monthly returns of the original optimization assets.
    asset_names : sequence of str
        Assets included in the optimization.
    equilibrium_data : mapping
        Output from ``build_equilibrium_covariance_gen``.
    equilibrium_label : str
        Label selecting one precomputed equilibrium/covariance specification,
        for example ``CAPM_expanding`` or ``CAPM_120``.
    optimizer_objective : str
        Objective passed to optimize_bl_posterior.
    risk_aversion : float
        Quadratic-utility risk aversion.
    risk_free_rate : float
        Period-matched risk-free rate.
    weight_bounds : tuple
        Lower and upper bounds for each asset.
    net_exposure : float or None
        Required sum of weights.
    gross_exposure_limit : float or None
        Optional gross-exposure constraint.
    market_neutral : bool
        Whether the portfolio is market neutral.
    additional_constraints : sequence or None
        Additional CVXPY constraints.
    start, end : date-like or None
        Realized return dates included in the backtest.
    covariance_ridge : float
        Small diagonal regularization added when covariance matrices are
        extracted from the precomputed bundle.
    verbose : bool
        Print progress.

    Returns
    -------
    dict
        weights
        portfolio_returns
        equilibrium_returns
        equilibrium_sigma
        covariance_by_date
        diagnostics
        equilibrium_label
    """
    assets = _month_end(
        asset_returns_df.loc[:, list(asset_names)]
    ).astype(float)

    prior_df, prior_sigma_df = compute_asset_prior_series_gen(
        equilibrium_data=equilibrium_data,
        equilibrium_label=equilibrium_label,
        asset_names=asset_names,
    )

    covariance_by_date = compute_progressive_covariance_gen(
        equilibrium_data=equilibrium_data,
        equilibrium_label=equilibrium_label,
        asset_names=asset_names,
        ridge=covariance_ridge,
    )

    dates = assets.index.copy()

    if start is not None:
        start_date = pd.Timestamp(start).to_period("M").to_timestamp("M")
        dates = dates[dates >= start_date]

    if end is not None:
        end_date = pd.Timestamp(end).to_period("M").to_timestamp("M")
        dates = dates[dates <= end_date]

    weights_rows = []
    realized_returns = {}
    diagnostics_rows = []

    for i, prediction_date in enumerate(dates, start=1):

        info_date = (
            prediction_date - pd.offsets.MonthEnd(1)
        ).to_period("M").to_timestamp("M")

        try:
            if info_date not in prior_df.index:
                raise KeyError(
                    f"No equilibrium return estimate for {info_date.date()}."
                )

            if info_date not in covariance_by_date:
                raise KeyError(
                    f"No covariance estimate for {info_date.date()}."
                )

            if prediction_date not in assets.index:
                raise KeyError(
                    f"No realized asset returns for {prediction_date.date()}."
                )

            realized_asset_returns = assets.loc[
                prediction_date, list(asset_names)
            ]

            if realized_asset_returns.isna().any():
                missing = realized_asset_returns.index[
                    realized_asset_returns.isna()
                ].tolist()
                raise ValueError(
                    f"Missing realized returns for {missing}."
                )

            equilibrium_returns_t = prior_df.loc[
                info_date, list(asset_names)
            ].astype(float)

            if equilibrium_returns_t.isna().any():
                missing = equilibrium_returns_t.index[
                    equilibrium_returns_t.isna()
                ].tolist()
                raise ValueError(
                    f"Missing equilibrium returns for {missing}."
                )

            covariance_t = covariance_by_date[
                info_date
            ].reindex(
                index=asset_names,
                columns=asset_names,
            ).astype(float)

            optimization = optimize_bl_posterior(
                posterior_returns=equilibrium_returns_t,
                posterior_covariance=covariance_t,
                objective=optimizer_objective,
                risk_aversion=risk_aversion,
                risk_free_rate=risk_free_rate,
                weight_bounds=weight_bounds,
                net_exposure=net_exposure,
                gross_exposure_limit=gross_exposure_limit,
                market_neutral=market_neutral,
                additional_constraints=additional_constraints,
            )

            weights_t = optimization["weights"].reindex(
                asset_names
            ).astype(float)

            realized_portfolio_return = float(
                weights_t @ realized_asset_returns
            )

            weights_rows.append(
                pd.Series(weights_t, name=prediction_date)
            )

            realized_returns[prediction_date] = realized_portfolio_return

            diagnostics_rows.append({
                "prediction_date": prediction_date,
                "info_date": info_date,
                "equilibrium_label": equilibrium_label,
                "status": "ok",
                "realized_portfolio_return": realized_portfolio_return,
                "net_exposure": float(weights_t.sum()),
                "gross_exposure": float(weights_t.abs().sum()),
                "max_abs_weight": float(weights_t.abs().max()),
                "optimizer_expected_return": optimization[
                    "performance"
                ]["expected_return"],
                "optimizer_volatility": optimization[
                    "performance"
                ]["volatility"],
                "optimizer_sharpe": optimization[
                    "performance"
                ]["sharpe"],
            })

            if verbose and (
                i == 1
                or i % 12 == 0
                or i == len(dates)
            ):
                print(
                    f"Equilibrium portfolio [{equilibrium_label}]: "
                    f"{i}/{len(dates)} months "
                    f"({100 * i / len(dates):.1f}%)"
                )

        except Exception as exc:
            diagnostics_rows.append({
                "prediction_date": prediction_date,
                "info_date": info_date,
                "equilibrium_label": equilibrium_label,
                "status": "failed",
                "error": str(exc),
            })

            if verbose:
                print(
                    f"Skipped {prediction_date.date()}: {exc}"
                )

    weights_df = pd.DataFrame(weights_rows).sort_index()

    portfolio_returns = pd.Series(
        realized_returns,
        name="Equilibrium Only",
        dtype=float,
    ).sort_index()

    diagnostics_df = (
        pd.DataFrame(diagnostics_rows)
        .set_index("prediction_date")
        .sort_index()
    )

    return {
        "weights": weights_df,
        "portfolio_returns": portfolio_returns,
        "equilibrium_returns": prior_df,
        "equilibrium_sigma": prior_sigma_df,
        "covariance_by_date": covariance_by_date,
        "diagnostics": diagnostics_df,
        "equilibrium_label": equilibrium_label,
    }


    

# -----------------------------------------------------------------------------
# 9. Monthly BL view-analysis table
# -----------------------------------------------------------------------------

def build_bl_view_analysis_table(
    calibration: Mapping[str, Any],
    bl_results: Mapping[str, Any],
    view_names: Optional[Sequence[str]] = None,
    start=None,
    end=None,
) -> pd.DataFrame:
    r"""Organize existing REGIMES RF/calibration and BL outputs by month/view.

    The function does not refit the Random Forest, recalibrate confidence, or
    recompute the Black-Litterman posterior. It combines values already stored
    in the output of :func:`prepare_bl_calibration_gen` and
    :func:`run_bl_portfolio_backtest_gen`.

    Relative views remain in view space. For example, for
    ``HML_minus_CMA`` the reported prior and posterior equilibrium returns are

    .. math::

        P_j \Pi_t = \Pi_{HML,t} - \Pi_{CMA,t}

    and

    .. math::

        P_j \mu^{BL}_{t+1}
        = \mu^{BL}_{HML,t+1} - \mu^{BL}_{CMA,t+1}.

    The relative view is not rotated back into separate FF-factor rows.

    Parameters
    ----------
    calibration : mapping
        Output from :func:`prepare_bl_calibration_gen`. The function uses
        ``view_returns``, ``raw_predictions``, ``calibrated_views``, ``gamma``,
        and ``view_details``.
    bl_results : mapping
        Output from :func:`run_bl_portfolio_backtest_gen`. The function uses
        ``p_matrix``, ``asset_prior``, ``posterior_returns``, ``diagnostics``,
        ``view_diagnostics_by_date``, and ``q_mode``.
    view_names : sequence of str or None
        Views to include. If omitted, ``calibration['view_names']`` is used;
        if unavailable, all rows of ``bl_results['p_matrix']`` are used.
    start, end : date-like or None
        Optional prediction-month limits.

    Returns
    -------
    pandas.DataFrame
        One row per prediction month and view, indexed by ``date``. The index
        is a monotonic ``DatetimeIndex`` and may contain duplicate dates because
        each month has one row per view. Main columns are:

        ``view_name``, ``view_type``, ``realized_return``,
        ``predicted_return``, ``prior_equilibrium_return``,
        ``posterior_equilibrium_return``, ``calibrated_view``, ``raw_view``,
        ``realized_z``, ``predicted_z``, ``c_z_pred``, ``gamma_calibrated``,
        ``gamma_used``, ``q_used``, ``q_mode``, and ``info_date``.

    Timing convention
    -----------------
    The output index is prediction/realization month ``t+1``. The prior is
    selected at the corresponding information month ``t`` using
    ``bl_results['diagnostics']['info_date']``. Thus no future information is
    introduced when prior returns are aligned with predictions and outcomes.

    Notes
    -----
    ``predicted_z`` and ``realized_z`` are copied from the calibration details
    produced by the RF module. Under the frozen REGIMES convention they are

    .. math::

        z_{pred,t+1} = (\hat r_{t+1} - \Pi_t) / \sigma_t,

        z_{real,t+1} = (r_{t+1} - \Pi_t) / \sigma_t,

    where ``Pi_t`` and ``sigma_t`` are estimated from realized returns using
    information available through ``t``.

    Examples
    --------
    Build the table from an existing kernel-calibration BL run::

        bl_kernel_analysis_df = build_bl_view_analysis_table(
            calibration=calibration,
            bl_results=bl_kernel_results,
            view_names=view_names,
            start="2000-02-28",
            end="2025-12-31",
        )

    Inspect one relative view over a date range::

        hml_cma = (
            bl_kernel_analysis_df
            .loc["2009":"2011"]
            .query("view_name == 'HML_minus_CMA'")
        )
    """

    def _as_month_end_index(obj):
        out = obj.copy()
        out.index = pd.to_datetime(out.index).to_period("M").to_timestamp("M")
        return out.sort_index()

    def _first_existing(columns, candidates):
        for candidate in candidates:
            if candidate in columns:
                return candidate
        return None

    def _wide_to_long(df, value_name):
        # future_stack=True uses the pandas 2.1+ implementation and avoids the
        # deprecation warning raised by the legacy stack implementation.
        return (
            df.rename_axis(index="date", columns="view_name")
            .stack(future_stack=True)
            .rename(value_name)
            .reset_index()
        )

    def _standardize_view_df(df, selected_views, name):
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame.")
        out = _as_month_end_index(df)
        missing = [view for view in selected_views if view not in out.columns]
        if missing:
            raise KeyError(f"{name} is missing these views: {missing}")
        return out.loc[:, selected_views].apply(pd.to_numeric, errors="coerce")

    def _view_type(row, tolerance=1e-12):
        n_nonzero = int((row.abs() > tolerance).sum())
        if n_nonzero == 1:
            return "absolute"
        if n_nonzero > 1:
            return "relative"
        return "empty"

    def _normalize_detail_frame(frame, view_name=None):
        """Return date/view/z/score columns from one calibration detail frame."""
        if isinstance(frame, pd.Series):
            frame = frame.to_frame()
        if not isinstance(frame, pd.DataFrame):
            return pd.DataFrame()

        temp = frame.copy()
        if isinstance(temp.index, pd.MultiIndex) or temp.index.name is not None:
            temp = temp.reset_index()
        elif "date" not in temp.columns:
            temp = temp.reset_index()

        date_col = _first_existing(
            temp.columns, ["date", "prediction_date", "month", "index"]
        )
        if date_col is None:
            return pd.DataFrame()

        if view_name is None:
            view_col = _first_existing(
                temp.columns, ["view_name", "factor", "asset", "view"]
            )
            if view_col is None:
                return pd.DataFrame()
            temp = temp.rename(columns={view_col: "view_name"})
        else:
            temp["view_name"] = view_name

        temp = temp.rename(columns={date_col: "date"})
        temp["date"] = (
            pd.to_datetime(temp["date"]).dt.to_period("M").dt.to_timestamp("M")
        )

        z_real_col = _first_existing(
            temp.columns, ["z_real", "realized_z", "z_realized"]
        )
        z_pred_col = _first_existing(
            temp.columns, ["z_pred", "predicted_z", "z_prediction"]
        )
        score_col = _first_existing(
            temp.columns,
            [
                "c_z_pred", "C_z_pred", "calibration_score", "score",
                "c_z", "calibrated_score",
            ],
        )

        temp["realized_z"] = (
            pd.to_numeric(temp[z_real_col], errors="coerce")
            if z_real_col is not None else np.nan
        )
        temp["predicted_z"] = (
            pd.to_numeric(temp[z_pred_col], errors="coerce")
            if z_pred_col is not None else np.nan
        )
        temp["c_z_pred"] = (
            pd.to_numeric(temp[score_col], errors="coerce")
            if score_col is not None else np.nan
        )
        return temp[["date", "view_name", "realized_z", "predicted_z", "c_z_pred"]]

    def _details_to_long(details, selected_views):
        columns = ["date", "view_name", "realized_z", "predicted_z", "c_z_pred"]
        if details is None:
            return pd.DataFrame(columns=columns)

        if isinstance(details, Mapping):
            pieces = [
                _normalize_detail_frame(details[view], view)
                for view in selected_views
                if view in details
            ]
            pieces = [piece for piece in pieces if not piece.empty]
            return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=columns)

        if isinstance(details, pd.DataFrame) and isinstance(details.columns, pd.MultiIndex):
            pieces = []
            level_0 = set(details.columns.get_level_values(0))
            level_1 = set(details.columns.get_level_values(1))
            for view in selected_views:
                if view in level_0:
                    piece = _normalize_detail_frame(details[view], view)
                elif view in level_1:
                    piece = _normalize_detail_frame(details.xs(view, axis=1, level=1), view)
                else:
                    continue
                if not piece.empty:
                    pieces.append(piece)
            return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=columns)

        return _normalize_detail_frame(details)

    def _used_inputs_to_long(view_diagnostics_by_date, selected_views):
        columns = ["date", "view_name", "gamma_used", "q_used"]
        if not isinstance(view_diagnostics_by_date, Mapping):
            return pd.DataFrame(columns=columns)

        pieces = []
        for date, diagnostics in view_diagnostics_by_date.items():
            if isinstance(diagnostics, pd.Series):
                diagnostics = diagnostics.to_frame().T
            if not isinstance(diagnostics, pd.DataFrame):
                continue

            temp = diagnostics.copy()
            if "view_name" not in temp.columns:
                temp = temp.reset_index().rename(columns={temp.index.name or "index": "view_name"})
                if "view_name" not in temp.columns:
                    temp = temp.rename(columns={temp.columns[0]: "view_name"})

            gamma_col = _first_existing(
                temp.columns,
                ["gamma_used", "confidence_used", "confidence", "gamma", "view_confidence"],
            )
            q_col = _first_existing(
                temp.columns, ["q_used", "q_view", "q_views", "Q", "view_used", "selected_view"]
            )
            temp["gamma_used"] = (
                pd.to_numeric(temp[gamma_col], errors="coerce")
                if gamma_col is not None else np.nan
            )
            temp["q_used"] = (
                pd.to_numeric(temp[q_col], errors="coerce")
                if q_col is not None else np.nan
            )
            temp["date"] = pd.Timestamp(date).to_period("M").to_timestamp("M")
            temp = temp[temp["view_name"].isin(selected_views)]
            pieces.append(temp[columns])

        return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=columns)

    p_matrix = bl_results["p_matrix"].copy().astype(float)
    if view_names is None:
        view_names = calibration.get("view_names", list(p_matrix.index))
    views = list(view_names)

    missing_views = [view for view in views if view not in p_matrix.index]
    if missing_views:
        raise KeyError(
            "The following views are missing from bl_results['p_matrix']: "
            f"{missing_views}"
        )
    p_matrix = p_matrix.loc[views]
    asset_names = list(p_matrix.columns)

    realized_views = _standardize_view_df(
        calibration["view_returns"], views, "calibration['view_returns']"
    )
    raw_predictions = _standardize_view_df(
        calibration["raw_predictions"], views, "calibration['raw_predictions']"
    )
    calibrated_views = _standardize_view_df(
        calibration["calibrated_views"], views, "calibration['calibrated_views']"
    )
    gamma_calibrated = _standardize_view_df(
        calibration["gamma"], views, "calibration['gamma']"
    )

    posterior_asset = _as_month_end_index(bl_results["posterior_returns"])
    missing_assets = [asset for asset in asset_names if asset not in posterior_asset.columns]
    if missing_assets:
        raise KeyError(
            "bl_results['posterior_returns'] is missing these assets: "
            f"{missing_assets}"
        )
    posterior_asset = posterior_asset.loc[:, asset_names].astype(float)
    posterior_view = pd.DataFrame(
        posterior_asset.to_numpy() @ p_matrix.to_numpy().T,
        index=posterior_asset.index,
        columns=views,
    )

    asset_prior = _as_month_end_index(bl_results["asset_prior"])
    asset_prior = asset_prior.loc[:, asset_names].astype(float)

    diagnostics = bl_results["diagnostics"].copy()
    diagnostics.index = pd.to_datetime(diagnostics.index).to_period("M").to_timestamp("M")
    if "info_date" not in diagnostics.columns:
        raise KeyError("bl_results['diagnostics'] must contain 'info_date'.")
    date_info = diagnostics[["info_date"]].dropna().copy()
    date_info["info_date"] = (
        pd.to_datetime(date_info["info_date"]).dt.to_period("M").dt.to_timestamp("M")
    )

    prior_rows = []
    for prediction_date, info_row in date_info.iterrows():
        info_date = info_row["info_date"]
        if info_date not in asset_prior.index:
            continue
        prior_in_view_space = p_matrix @ asset_prior.loc[info_date, asset_names]
        prior_in_view_space.name = prediction_date
        prior_rows.append(prior_in_view_space)
    prior_view = pd.DataFrame(prior_rows, columns=views).sort_index()
    prior_view.index.name = "date"

    parts = [
        _wide_to_long(realized_views, "realized_return"),
        _wide_to_long(raw_predictions, "predicted_return"),
        _wide_to_long(prior_view, "prior_equilibrium_return"),
        _wide_to_long(posterior_view, "posterior_equilibrium_return"),
        _wide_to_long(calibrated_views, "calibrated_view"),
        _wide_to_long(raw_predictions, "raw_view"),
        _wide_to_long(gamma_calibrated, "gamma_calibrated"),
    ]
    table = parts[0]
    for part in parts[1:]:
        table = table.merge(
            part, on=["date", "view_name"], how="outer", validate="one_to_one"
        )

    info_long = date_info.rename_axis("date").reset_index()
    table = table.merge(info_long, on="date", how="left", validate="many_to_one")

    calibration_details = _details_to_long(calibration.get("view_details"), views)
    if not calibration_details.empty:
        calibration_details = (
            calibration_details
            .sort_values(["date", "view_name"])
            .drop_duplicates(["date", "view_name"], keep="last")
        )
        table = table.merge(
            calibration_details,
            on=["date", "view_name"],
            how="left",
            validate="one_to_one",
        )
    else:
        table["realized_z"] = np.nan
        table["predicted_z"] = np.nan
        table["c_z_pred"] = np.nan

    used_inputs = _used_inputs_to_long(
        bl_results.get("view_diagnostics_by_date", {}), views
    )
    if not used_inputs.empty:
        used_inputs = (
            used_inputs
            .sort_values(["date", "view_name"])
            .drop_duplicates(["date", "view_name"], keep="last")
        )
        table = table.merge(
            used_inputs,
            on=["date", "view_name"],
            how="left",
            validate="one_to_one",
        )
    else:
        table["gamma_used"] = np.nan
        table["q_used"] = np.nan

    q_mode = bl_results.get("q_mode")
    if q_mode in {"raw", "calibrated"}:
        table["gamma_used"] = table["gamma_used"].fillna(table["gamma_calibrated"])
    if q_mode in {"raw", "raw_fixed_confidence"}:
        table["q_used"] = table["q_used"].fillna(table["raw_view"])
    elif q_mode in {"calibrated", "calibrated_q_fixed_confidence"}:
        table["q_used"] = table["q_used"].fillna(table["calibrated_view"])

    table["q_mode"] = q_mode
    table["view_type"] = table["view_name"].map(p_matrix.apply(_view_type, axis=1))

    if start is not None:
        start_date = pd.Timestamp(start).to_period("M").to_timestamp("M")
        table = table[table["date"] >= start_date]
    if end is not None:
        end_date = pd.Timestamp(end).to_period("M").to_timestamp("M")
        table = table[table["date"] <= end_date]

    final_columns = [
        "date", "info_date", "view_name", "view_type",
        "realized_return", "predicted_return",
        "prior_equilibrium_return", "posterior_equilibrium_return",
        "calibrated_view", "raw_view", "realized_z", "predicted_z",
        "c_z_pred", "gamma_calibrated", "gamma_used", "q_used", "q_mode",
    ]
    for column in final_columns:
        if column not in table.columns:
            table[column] = np.nan

    table = (
        table.loc[:, final_columns]
        .sort_values(["date", "view_name"])
        .set_index("date")
    )
    table.index.name = "date"
    return table

# -----------------------------------------------------------------------------
# 10. Portfolio comparison
# -----------------------------------------------------------------------------

def portfolio_performance_statistics(returns, periods_per_year=12, risk_free_rate=0.0):
    """Compute realized performance statistics for one return series.

    Parameters
    ----------
    returns : array-like or pandas.Series
        Simple periodic portfolio returns.
    periods_per_year : int
        Annualization frequency, normally 12 for monthly returns.
    risk_free_rate : float
        Annual risk-free rate divided by periods_per_year for Sharpe and
        Sortino. Use zero if the inputs are already excess returns.

    Returns
    -------
    pandas.Series
        Total return, annualized geometric return (CAGR), annualized sample
        volatility, annualized arithmetic-excess-return Sharpe and Sortino,
        maximum drawdown, positive-period fraction, and observation count.

    Examples
    --------
    >>> stats = portfolio_performance_statistics(
    ...     bl_results["portfolio_returns"], periods_per_year=12
    ... )
    """
    r = pd.Series(returns, dtype=float).dropna()
    wealth = (1 + r).cumprod()
    annual_return = wealth.iloc[-1] ** (periods_per_year / len(r)) - 1
    annual_vol = r.std(ddof=1) * np.sqrt(periods_per_year)
    drawdown = wealth / wealth.cummax().clip(lower=1.0) - 1

    # Arithmetic excess returns and downside deviation, consistent with
    # compute_simple_timing_stats in the RF-BL pipeline notebook.
    excess_returns = r - risk_free_rate / periods_per_year
    excess_std = excess_returns.std(ddof=1)
    downside = np.sqrt(np.mean(np.minimum(excess_returns, 0.0) ** 2))
    sharpe = (
        excess_returns.mean() / excess_std * np.sqrt(periods_per_year)
        if np.isfinite(excess_std) and excess_std > 0 else np.nan
    )
    sortino = (
        excess_returns.mean() / downside * np.sqrt(periods_per_year)
        if np.isfinite(downside) and downside > 0 else np.nan
    )

    return pd.Series({
        "total_return": wealth.iloc[-1] - 1,
        "annualized_return": annual_return,
        "annualized_volatility": annual_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": drawdown.min(),
        "positive_period_fraction": (r > 0).mean(),
        "n_obs": len(r),
    })


def compare_portfolios(portfolio_returns: Mapping[str, pd.Series], periods_per_year=12, risk_free_rate=0.0):
    """Compare multiple portfolios using identical realized statistics.

    Parameters
    ----------
    portfolio_returns : mapping[str, pandas.Series]
        Portfolio label to periodic return series.
    periods_per_year : int
        Annualization frequency.
    risk_free_rate : float
        Annual risk-free rate.

    Returns
    -------
    pandas.DataFrame
        One row per portfolio and one column per performance metric.

    Examples
    --------
    >>> comparison = compare_portfolios({
    ...     "BL": bl_results["portfolio_returns"],
    ...     "Equal Weight": bl_results["equal_weight_returns"],
    ... })
    """
    return pd.DataFrame({
        name: portfolio_performance_statistics(series, periods_per_year, risk_free_rate)
        for name, series in portfolio_returns.items()
    }).T


def align_portfolio_returns(portfolio_returns: Mapping[str, pd.Series], how="inner"):
    """Align named portfolio return series into one DataFrame.

    Parameters
    ----------
    portfolio_returns : mapping[str, pandas.Series]
        Named return series.
    how : {'inner', 'outer'}
        Date-index join rule.

    Returns
    -------
    pandas.DataFrame
        Aligned portfolio returns.
    """
    return pd.concat(portfolio_returns, axis=1, join=how).sort_index()


# -----------------------------------------------------------------------------
# 11. Plotting
# -----------------------------------------------------------------------------

def plot_cumulative_returns(portfolio_returns, title="Cumulative portfolio performance", figsize=(11, 6), log_scale=False):
    """Plot cumulative wealth for one or more portfolios.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]

    Examples
    --------
    >>> fig, ax = plot_cumulative_returns({
    ...     "BL": bl_results["portfolio_returns"],
    ...     "Equal Weight": bl_results["equal_weight_returns"],
    ... })
    """
    aligned = align_portfolio_returns(portfolio_returns, how="outer")
    wealth = (1 + aligned.fillna(0)).cumprod()
    fig, ax = plt.subplots(figsize=figsize)
    wealth.plot(ax=ax)
    ax.set_title(title); ax.set_xlabel("Date"); ax.set_ylabel("Growth of 1")
    if log_scale: ax.set_yscale("log")
    ax.grid(True, alpha=0.3); fig.tight_layout()
    return fig, ax



def plot_cumulative_returns_interactive(
    portfolio_returns,
    title="Cumulative portfolio performance",
    log_scale=False,
    initial_models=None,
    use_selector=True,
):
    """Create an interactive cumulative-performance chart.

    The preferred notebook display uses an optional multi-select control so
    several models can be shown or hidden simultaneously. When ipywidgets or
    Plotly FigureWidget support is unavailable, the function returns a regular
    Plotly figure; users can still keep any combination of models visible by
    clicking legend entries (double-click isolates one trace).

    Parameters
    ----------
    portfolio_returns : mapping[str, pandas.Series]
        Named periodic return series.
    title : str
        Chart title.
    log_scale : bool
        Use a logarithmic wealth axis.
    initial_models : sequence of str or None
        Models initially visible. None shows every model.
    use_selector : bool
        If True, attempt to return an ``ipywidgets.SelectMultiple`` control
        together with a Plotly FigureWidget.

    Returns
    -------
    ipywidgets.VBox or plotly.graph_objects.Figure
        Notebook-ready interactive object.

    Notes
    -----
    A native Plotly dropdown is single-select and cannot represent arbitrary
    simultaneous combinations. The SelectMultiple control is therefore used
    when available. The Plotly legend remains available in every mode.
    """
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError(
            "Interactive plotting requires plotly. Install it in the active environment."
        ) from exc

    aligned = align_portfolio_returns(portfolio_returns, how="outer")
    wealth = (1.0 + aligned.fillna(0.0)).cumprod()
    models = list(wealth.columns)
    selected = models if initial_models is None else [m for m in initial_models if m in models]

    fig = go.Figure()
    for model in models:
        fig.add_trace(
            go.Scatter(
                x=wealth.index,
                y=wealth[model],
                mode="lines",
                name=str(model),
                visible=model in selected,
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Growth of 1",
        hovermode="x unified",
        legend_title_text="Models",
        template="plotly_white",
    )
    if log_scale:
        fig.update_yaxes(type="log")

    if not use_selector:
        return fig

    try:
        import ipywidgets as widgets
        from IPython.display import display

        fig_widget = go.FigureWidget(fig)
        selector = widgets.SelectMultiple(
            options=models,
            value=tuple(selected),
            description="Models",
            rows=min(max(len(models), 4), 12),
            layout=widgets.Layout(width="45%"),
        )

        def _update_visibility(change):
            chosen = set(change["new"])
            with fig_widget.batch_update():
                for trace in fig_widget.data:
                    trace.visible = trace.name in chosen

        selector.observe(_update_visibility, names="value")
        return widgets.VBox([selector, fig_widget])
    except Exception:
        # A regular Plotly figure remains fully interactive through its legend.
        return fig


def plot_drawdowns_interactive(
    portfolio_returns,
    title="Portfolio drawdowns",
    initial_models=None,
    use_selector=True,
):
    """Interactive drawdown chart with multi-model selection when available."""
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError("Interactive plotting requires plotly.") from exc

    aligned = align_portfolio_returns(portfolio_returns, how="outer")
    wealth = (1.0 + aligned.fillna(0.0)).cumprod()
    drawdowns = wealth / wealth.cummax() - 1.0
    models = list(drawdowns.columns)
    selected = models if initial_models is None else [m for m in initial_models if m in models]

    fig = go.Figure()
    for model in models:
        fig.add_trace(go.Scatter(
            x=drawdowns.index,
            y=drawdowns[model],
            mode="lines",
            name=str(model),
            visible=model in selected,
        ))
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Drawdown",
        hovermode="x unified",
        legend_title_text="Models",
        template="plotly_white",
    )

    if not use_selector:
        return fig
    try:
        import ipywidgets as widgets
        fig_widget = go.FigureWidget(fig)
        selector = widgets.SelectMultiple(
            options=models,
            value=tuple(selected),
            description="Models",
            rows=min(max(len(models), 4), 12),
            layout=widgets.Layout(width="45%"),
        )
        def _update_visibility(change):
            chosen = set(change["new"])
            with fig_widget.batch_update():
                for trace in fig_widget.data:
                    trace.visible = trace.name in chosen
        selector.observe(_update_visibility, names="value")
        return widgets.VBox([selector, fig_widget])
    except Exception:
        return fig


def plot_drawdowns(portfolio_returns, title="Portfolio drawdowns", figsize=(11, 5)):
    """Plot portfolio drawdowns through time.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
    """
    aligned = align_portfolio_returns(portfolio_returns, how="outer")
    wealth = (1 + aligned.fillna(0)).cumprod()
    dd = wealth / wealth.cummax() - 1
    fig, ax = plt.subplots(figsize=figsize)
    dd.plot(ax=ax)
    ax.set_title(title); ax.set_xlabel("Date"); ax.set_ylabel("Drawdown")
    ax.grid(True, alpha=0.3); fig.tight_layout()
    return fig, ax


def plot_portfolio_weights(weights_df, title="Portfolio weights", figsize=(12, 6), stacked=False):
    """Plot optimized asset weights through time.

    Parameters
    ----------
    weights_df : pandas.DataFrame
        Date-indexed asset weights.
    stacked : bool
        Plot a stacked area chart when True; otherwise plot lines.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
    """
    fig, ax = plt.subplots(figsize=figsize)
    weights_df.plot.area(ax=ax, stacked=True) if stacked else weights_df.plot(ax=ax)
    ax.set_title(title); ax.set_xlabel("Date"); ax.set_ylabel("Weight")
    ax.axhline(0, linewidth=1); ax.grid(True, alpha=0.3); fig.tight_layout()
    return fig, ax


def plot_turnover(weights_df, title="Portfolio turnover", figsize=(11, 4)):
    """Compute and plot one-way portfolio turnover.

    Turnover is defined as ``0.5 * sum(abs(w_t - w_{t-1}))``.

    Returns
    -------
    tuple[pandas.Series, matplotlib.figure.Figure, matplotlib.axes.Axes]
        Turnover series, figure, and axes.
    """
    turnover = 0.5 * weights_df.diff().abs().sum(axis=1)
    fig, ax = plt.subplots(figsize=figsize)
    turnover.plot(ax=ax)
    ax.set_title(title); ax.set_xlabel("Date"); ax.set_ylabel("Turnover")
    ax.grid(True, alpha=0.3); fig.tight_layout()
    return turnover, fig, ax


def plot_metric_comparison(comparison_df, metrics=None, title="Portfolio metric comparison", figsize=(11, 6)):
    """Plot selected columns from :func:`compare_portfolios`.

    Parameters
    ----------
    comparison_df : pandas.DataFrame
        Output from :func:`compare_portfolios`.
    metrics : sequence of str or None
        Metrics to display.
    title, figsize : optional
        Plot formatting.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
    """
    metrics = metrics or ["annualized_return", "annualized_volatility", "sharpe", "sortino", "max_drawdown"]
    fig, ax = plt.subplots(figsize=figsize)
    comparison_df[metrics].T.plot(kind="bar", ax=ax)
    ax.set_title(title); ax.set_xlabel("Metric"); ax.set_ylabel("Value")
    ax.axhline(0, linewidth=1); ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(); return fig, ax


def plot_calibration_diagnostics_interactive(
    calibration_bundle,
    date,
    start=None,
    factors=None,
    n_cols=2,
    show_identity_line=True,
    show_zero_lines=True,
    show_r2=True,
    z_grid_points=300,
    width=1250,
    row_height=380,
):
    """
    Interactive diagnostic plot of date-specific calibration functions C_T(z)
    and historical realized z-scores.

    For a requested prediction date T and each factor/view, plot:

        LEFT y-axis
        -----------
        The EXISTING date-specific calibration function

            C_T(z_pred)

        retrieved directly from

            calibration_bundle["calibration_functions"][factor][T]

        RIGHT y-axis
        ------------
        Historical observations

            z_real,t vs z_pred,t

        for

            start <= t < T

        when start is provided, otherwise for all t < T.

        Optional 45-degree line:

            z_real = z_pred

        R^2 diagnostic
        --------------
        For the same historical observations used in the scatter:

                         sum_t (z_real,t - z_pred,t)^2
            R_z^2 = 1 - -------------------------------
                         sum_t (z_real,t - mean(z_real))^2

        This is a forecast R^2, NOT squared correlation.
        It may therefore be negative.

    Important interpretation
    ------------------------
    This is a diagnostic plot, not a reconstruction of the historical
    walk-forward decisions.

    At historical date t, the model used C_t(z), not C_T(z).

    The plot intentionally asks:

        "Given the calibration function that exists at date T,
         how does its shape compare with the historical
         z_pred / z_real observations over the selected evaluation period?"

    No calibration function is refitted by this plotting routine.

    Parameters
    ----------
    calibration_bundle : Mapping
        Full output of prepare_bl_calibration_gen(...).

    date : date-like
        Prediction month T whose stored calibration function should
        be displayed. Normalized to month-end.

    start : date-like or None, default None
        Optional inclusive lower bound for the historical diagnostic sample.

        Historical observations satisfy:

            start <= t < date

        If None, all available observations before `date` are used.

        To compare R_z^2 directly with pooled_bl_forecast_evaluation_gen,
        use the same `start` in both functions and set the pooled evaluation
        end date to the month immediately before `date`.

    factors : sequence of str or None
        Factors/views to plot.

        If None, uses calibration_bundle["view_names"] when present.
        Otherwise uses all keys in calibration_functions except
        "__metadata__".

    n_cols : int, default 2
        Number of subplot columns.

    show_identity_line : bool, default True
        Plot z_real = z_pred on the RIGHT y-axis.

    show_zero_lines : bool, default True
        Plot C(z)=0 and z_pred=0 reference lines.

    show_r2 : bool, default True
        Show forecast R_z^2 and N in each subplot.

    z_grid_points : int, default 300
        Number of points used to evaluate C_T(z).

    width : int, default 1250
        Figure width.

    row_height : int, default 380
        Figure height per subplot row.

    Returns
    -------
    plotly.graph_objects.Figure

    Notes
    -----
    This version is intended primarily for

        calibration_target="dp_bl"
        calibration_x="signed"

    because C(z) is plotted against signed z_pred.

    With calibration_x="absolute", the calibration function is C(|z_pred|)
    and requires a different diagnostic representation.
    """

    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise ImportError(
            "Interactive calibration diagnostics require plotly."
        ) from exc

    # =========================================================
    # Validate calibration bundle
    # =========================================================

    if not isinstance(calibration_bundle, Mapping):
        raise TypeError(
            "calibration_bundle must be the dictionary returned by "
            "prepare_bl_calibration_gen(...)."
        )

    required_keys = [
        "calibration_functions",
        "calibration_data",
    ]

    missing_keys = [
        key
        for key in required_keys
        if key not in calibration_bundle
    ]

    if missing_keys:
        raise KeyError(
            "calibration_bundle is missing required keys: "
            f"{missing_keys}"
        )

    calibration_functions = calibration_bundle[
        "calibration_functions"
    ]

    calibration_data = calibration_bundle[
        "calibration_data"
    ]

    # =========================================================
    # Normalize dates
    # =========================================================

    plot_date = (
        pd.Timestamp(date)
        .to_period("M")
        .to_timestamp("M")
    )

    if start is not None:
        start_date = (
            pd.Timestamp(start)
            .to_period("M")
            .to_timestamp("M")
        )

        if start_date >= plot_date:
            raise ValueError(
                "start must be earlier than date."
            )

    else:
        start_date = None

    # =========================================================
    # Calibration metadata
    # =========================================================

    function_metadata = calibration_functions.get(
        "__metadata__",
        {},
    )

    bundle_target = calibration_bundle.get(
        "calibration_target",
        function_metadata.get("calibration_target"),
    )

    bundle_x = calibration_bundle.get(
        "calibration_x",
        function_metadata.get("calibration_x"),
    )

    bundle_method = calibration_bundle.get(
        "calibration_method",
        function_metadata.get("method"),
    )

    # ---------------------------------------------------------
    # This diagnostic currently requires signed z_pred
    # ---------------------------------------------------------

    if (
        bundle_x is not None
        and str(bundle_x).lower() != "signed"
    ):
        raise ValueError(
            "This diagnostic plots C(z_pred) against signed z_pred. "
            f"The supplied calibration bundle uses "
            f"calibration_x={bundle_x!r}. "
            "For calibration_x='absolute', C is a function of "
            "|z_pred| and requires a different plot."
        )

    # =========================================================
    # Determine factors
    # =========================================================

    if factors is None:

        if calibration_bundle.get("view_names") is not None:

            factors = list(
                calibration_bundle["view_names"]
            )

        else:

            factors = [
                key
                for key in calibration_functions.keys()
                if key != "__metadata__"
            ]

    else:

        factors = list(factors)

    if len(factors) == 0:
        raise ValueError(
            "No factors/views were selected."
        )

    missing_functions = [
        factor
        for factor in factors
        if factor not in calibration_functions
    ]

    if missing_functions:
        raise KeyError(
            "Factors missing from calibration_functions: "
            f"{missing_functions}"
        )

    missing_data = [
        factor
        for factor in factors
        if factor not in calibration_data
    ]

    if missing_data:
        raise KeyError(
            "Factors missing from calibration_data: "
            f"{missing_data}"
        )

    # =========================================================
    # Create subplot grid
    #
    # Every active panel has:
    #   primary y-axis   -> C(z)
    #   secondary y-axis -> z_realized
    # =========================================================

    n_factors = len(factors)

    n_rows = int(
        np.ceil(n_factors / n_cols)
    )

    specs = []

    for r in range(n_rows):

        row_specs = []

        for c in range(n_cols):

            panel_number = r * n_cols + c

            if panel_number < n_factors:
                row_specs.append(
                    {"secondary_y": True}
                )
            else:
                row_specs.append(None)

        specs.append(row_specs)

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        specs=specs,
        subplot_titles=factors,
        horizontal_spacing=0.10,
        vertical_spacing=0.11,
    )

    # =========================================================
    # Loop through factors
    # =========================================================

    for i, factor in enumerate(factors):

        row = i // n_cols + 1
        col = i % n_cols + 1

        # =====================================================
        # 1. Retrieve EXACT calibration function C_{factor,T}
        # =====================================================

        factor_functions = calibration_functions[
            factor
        ]

        if not isinstance(
            factor_functions,
            Mapping,
        ):
            raise TypeError(
                f"calibration_functions[{factor!r}] must be a "
                "date -> calibration-function mapping."
            )

        # Normalize stored date keys.
        date_key_map = {}

        for key in factor_functions.keys():

            try:

                normalized_key = (
                    pd.Timestamp(key)
                    .to_period("M")
                    .to_timestamp("M")
                )

                date_key_map[
                    normalized_key
                ] = key

            except Exception:
                continue

        if plot_date not in date_key_map:

            available_dates = sorted(
                date_key_map.keys()
            )

            if available_dates:

                range_message = (
                    f"Available dates run from "
                    f"{available_dates[0].date()} to "
                    f"{available_dates[-1].date()}."
                )

            else:

                range_message = (
                    "No valid dated calibration functions were found."
                )

            raise KeyError(
                f"No calibration-function entry for "
                f"{factor!r} at {plot_date.date()}. "
                + range_message
            )

        actual_key = date_key_map[
            plot_date
        ]

        cal_fn = factor_functions[
            actual_key
        ]

        if cal_fn is None:

            raise ValueError(
                f"Calibration function for {factor!r} at "
                f"{plot_date.date()} is None. "
                "This generally means insufficient calibration "
                "history or a failed fit."
            )

        # =====================================================
        # 2. Historical z_pred / z_real observations
        # =====================================================

        factor_data = calibration_data[
            factor
        ].copy()

        factor_data.index = (
            pd.to_datetime(
                factor_data.index
            )
            .to_period("M")
            .to_timestamp("M")
        )

        factor_data = (
            factor_data
            .sort_index()
        )

        required_columns = [
            "z_pred",
            "z_real",
        ]

        missing_columns = [
            name
            for name in required_columns
            if name not in factor_data.columns
        ]

        if missing_columns:

            raise KeyError(
                f"calibration_data[{factor!r}] is missing "
                f"{missing_columns}. "
                f"Available columns are "
                f"{list(factor_data.columns)}."
            )

        # -----------------------------------------------------
        # Historical diagnostic sample:
        #
        #   start <= t < T
        #
        # if start is None:
        #
        #   t < T
        #
        # -----------------------------------------------------

        historical_mask = (
            factor_data.index < plot_date
        )

        if start_date is not None:
            historical_mask &= (
                factor_data.index >= start_date
            )

        historical = (
            factor_data.loc[
                historical_mask,
                [
                    "z_pred",
                    "z_real",
                ],
            ]
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .dropna()
        )

        if historical.empty:

            period_text = (
                f"from {start_date.date()} "
                if start_date is not None
                else ""
            )

            raise ValueError(
                f"No historical z observations exist "
                f"{period_text}before {plot_date.date()} "
                f"for {factor!r}."
            )

        z_pred_hist = (
            historical["z_pred"]
            .astype(float)
        )

        z_real_hist = (
            historical["z_real"]
            .astype(float)
        )

        # =====================================================
        # 3. Compute historical forecast R_z^2
        #
        #              SSE
        # R_z^2 = 1 - -----
        #              SST
        #
        # SSE = sum((z_real - z_pred)^2)
        #
        # SST = sum((z_real - mean(z_real))^2)
        #
        # This is exactly the same definition used in
        # pooled_bl_forecast_evaluation_gen.
        #
        # It may be NEGATIVE.
        # =====================================================

        n_obs = len(
            historical
        )

        z_pred_array = (
            z_pred_hist
            .to_numpy(dtype=float)
        )

        z_real_array = (
            z_real_hist
            .to_numpy(dtype=float)
        )

        ss_res = float(
            np.sum(
                (
                    z_real_array
                    - z_pred_array
                ) ** 2
            )
        )

        z_real_mean = float(
            np.mean(
                z_real_array
            )
        )

        ss_tot = float(
            np.sum(
                (
                    z_real_array
                    - z_real_mean
                ) ** 2
            )
        )

        if ss_tot > 0:

            r2_z = (
                1.0
                - ss_res / ss_tot
            )

        else:

            r2_z = np.nan

        # =====================================================
        # 4. Determine support for C_T(z)
        #
        # Use the actual x values used to fit this exact
        # calibration function.
        # =====================================================

        if not hasattr(
            cal_fn,
            "x_train",
        ):
            raise AttributeError(
                f"Stored calibration function for "
                f"{factor!r} does not expose x_train."
            )

        x_train = np.asarray(
            cal_fn.x_train,
            dtype=float,
        )

        x_train = x_train[
            np.isfinite(x_train)
        ]

        if len(x_train) == 0:

            raise ValueError(
                f"Calibration function for {factor!r} at "
                f"{plot_date.date()} has no finite x_train values."
            )

        z_min = float(
            np.min(x_train)
        )

        z_max = float(
            np.max(x_train)
        )

        if np.isclose(
            z_min,
            z_max,
        ):

            margin = max(
                abs(z_min) * 0.05,
                0.1,
            )

            z_min -= margin
            z_max += margin

        z_grid = np.linspace(
            z_min,
            z_max,
            int(z_grid_points),
        )

        # =====================================================
        # 5. Evaluate ACTUAL stored C_T(z)
        # =====================================================

        c_grid = np.asarray(
            cal_fn(z_grid),
            dtype=float,
        ).reshape(-1)

        if len(c_grid) != len(z_grid):

            raise ValueError(
                f"C(z) for {factor!r} returned "
                f"{len(c_grid)} values for "
                f"{len(z_grid)} grid points."
            )

        valid_curve = (
            np.isfinite(z_grid)
            & np.isfinite(c_grid)
        )

        # =====================================================
        # LEFT y-axis: C_T(z)
        # =====================================================

        fig.add_trace(
            go.Scatter(
                x=z_grid[
                    valid_curve
                ],
                y=c_grid[
                    valid_curve
                ],
                mode="lines",
                name="C(z)",
                legendgroup="calibration_function",
                showlegend=(i == 0),
                line=dict(
                    width=3,
                ),
                hovertemplate=(
                    "z_pred = %{x:.3f}<br>"
                    "C(z) = %{y:.3f}"
                    "<extra></extra>"
                ),
            ),
            row=row,
            col=col,
            secondary_y=False,
        )

        # =====================================================
        # RIGHT y-axis: historical z_real vs z_pred
        # =====================================================

        historical_dates = np.array(
            [
                ts.strftime("%Y-%m-%d")
                for ts in historical.index
            ]
        )

        fig.add_trace(
            go.Scatter(
                x=z_pred_hist,
                y=z_real_hist,
                mode="markers",
                name="z_realized",
                legendgroup="z_realized",
                showlegend=(i == 0),
                marker=dict(
                    size=6,
                    opacity=0.32,
                    color="gray",
                ),
                customdata=historical_dates,
                hovertemplate=(
                    "Date = %{customdata}<br>"
                    "z_pred = %{x:.3f}<br>"
                    "z_realized = %{y:.3f}"
                    "<extra></extra>"
                ),
            ),
            row=row,
            col=col,
            secondary_y=True,
        )

        # =====================================================
        # 45-degree line
        #
        # Attached to RIGHT y-axis because it represents
        #
        #       z_real = z_pred
        # =====================================================

        if show_identity_line:

            identity_min = float(
                min(
                    z_pred_hist.min(),
                    z_real_hist.min(),
                )
            )

            identity_max = float(
                max(
                    z_pred_hist.max(),
                    z_real_hist.max(),
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=[
                        identity_min,
                        identity_max,
                    ],
                    y=[
                        identity_min,
                        identity_max,
                    ],
                    mode="lines",
                    name="z_real = z_pred",
                    legendgroup="identity",
                    showlegend=(i == 0),
                    line=dict(
                        width=1.5,
                        dash="dot",
                    ),
                    hoverinfo="skip",
                ),
                row=row,
                col=col,
                secondary_y=True,
            )

        # =====================================================
        # Reference lines
        # =====================================================

        if show_zero_lines:

            # C(z) = 0 on primary axis.
            fig.add_hline(
                y=0,
                line_width=1,
                line_dash="dash",
                opacity=0.30,
                row=row,
                col=col,
                secondary_y=False,
            )

            # z_pred = 0
            fig.add_vline(
                x=0,
                line_width=1,
                line_dash="dash",
                opacity=0.30,
                row=row,
                col=col,
            )

        # =====================================================
        # R_z^2 annotation
        # =====================================================

        if show_r2:

            if np.isfinite(r2_z):

                r2_text = (
                    f"R²<sub>z</sub> = {r2_z:.3f}"
                    f"<br>N = {n_obs}"
                )

            else:

                r2_text = (
                    "R²<sub>z</sub> = NA"
                    f"<br>N = {n_obs}"
                )

            # -------------------------------------------------
            # Place annotation in upper-left of current panel.
            #
            # Because every subplot uses secondary_y=True,
            # primary y-axis numbers advance as:
            #
            # panel 1 -> yaxis
            # panel 2 -> yaxis3
            # panel 3 -> yaxis5
            # ...
            # -------------------------------------------------

            subplot_number = i + 1

            xaxis_name = (
                "xaxis"
                if subplot_number == 1
                else f"xaxis{subplot_number}"
            )

            primary_yaxis_number = (
                2 * subplot_number - 1
            )

            yaxis_name = (
                "yaxis"
                if primary_yaxis_number == 1
                else f"yaxis{primary_yaxis_number}"
            )

            x_domain = fig.layout[
                xaxis_name
            ].domain

            y_domain = fig.layout[
                yaxis_name
            ].domain

            fig.add_annotation(
                x=x_domain[0] + 0.01,
                y=y_domain[1] - 0.01,
                xref="paper",
                yref="paper",
                text=r2_text,
                showarrow=False,
                xanchor="left",
                yanchor="top",
                align="left",
                bgcolor="rgba(255,255,255,0.75)",
                borderwidth=0,
                font=dict(
                    size=11,
                ),
            )


        # =====================================================
        # Axis labels
        # =====================================================
        
        fig.update_xaxes(
            title_text="z_pred",
            zeroline=False,
            row=row,
            col=col,
        )
        
        fig.update_yaxes(
            title_text="C(z)",
            zeroline=False,
            row=row,
            col=col,
            secondary_y=False,
        )
        
        fig.update_yaxes(
            title_text="z_realized",
            zeroline=False,
            row=row,
            col=col,
            secondary_y=True,
        )
        
        # =====================================================
        # Align zero level between left and right y-axes
        # =====================================================
        
        c_valid = c_grid[np.isfinite(c_grid)]
        
        left_abs_max = (
            float(np.max(np.abs(c_valid)))
            if len(c_valid) > 0
            else 1.0
        )
        
        right_abs_max = (
            float(np.max(np.abs(z_real_hist.to_numpy(dtype=float))))
            if len(z_real_hist) > 0
            else 1.0
        )
        
        left_limit = 1.05 * left_abs_max
        right_limit = 1.05 * right_abs_max
        
        if left_limit == 0:
            left_limit = 1.0
        
        if right_limit == 0:
            right_limit = 1.0
        
        fig.update_yaxes(
            range=[-left_limit, left_limit],
            row=row,
            col=col,
            secondary_y=False,
        )
        
        fig.update_yaxes(
            range=[-right_limit, right_limit],
            row=row,
            col=col,
            secondary_y=True,
        )
        

    # =========================================================
    # Figure title / metadata
    # =========================================================

    subtitle_parts = [
        f"T = {plot_date.strftime('%Y-%m-%d')}"
    ]

    if start_date is not None:
        subtitle_parts.append(
            f"evaluation start = {start_date.strftime('%Y-%m-%d')}"
        )
    else:
        subtitle_parts.append(
            "evaluation start = full history"
        )

    if bundle_target is not None:
        subtitle_parts.append(
            f"target = {bundle_target}"
        )

    if bundle_method is not None:
        subtitle_parts.append(
            f"method = {bundle_method}"
        )

    subtitle_parts.append(
        "gray points: start ≤ t < T"
        if start_date is not None
        else "gray points: t < T"
    )

    fig.update_layout(
        title=(
            "Calibration Function Diagnostics"
            "<br><sup>"
            + " | ".join(
                subtitle_parts
            )
            + "</sup>"
        ),
        width=width,
        height=row_height * n_rows,
        template="plotly_white",
        hovermode="closest",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
        ),
        margin=dict(
            l=70,
            r=70,
            t=105,
            b=60,
        ),
    )

    return fig
