"""
Generalized Random Forest walk-forward factor model pipeline.

Canonical REGIMES generalized module derived from rf_walkforward.py.  RF
training, BL-style objectives, monthly refit, strictly walk-forward empirical
calibration, confidence-calibrated views, and recovery architecture are kept in
the same overall structure, while equilibrium returns and factor covariances
are precomputed externally and passed through the full pipeline.

Every function defined in this module has the ``_gen`` suffix so the original
and generalized modules can be loaded in the same notebook without function-
name collisions.

Core generalized idea
---------------------
First build one or more equilibrium/covariance specifications with
``build_equilibrium_covariance_gen``.  Each specification stores Pi_t, Sigma_t,
sigma_t, its method, and its estimation period.  RF and calibration functions
then select a specification by ``equilibrium_label`` instead of recomputing
equilibrium statistics from ``half_life`` and ``equilibrium_method`` inputs.

Quick usage examples
--------------------

1) Build historical/EWMA and CAPM equilibrium bundles::

    periods = [None, 120, 180, 240]

    equilibrium_hist = build_equilibrium_covariance_gen(
        returns_df=ff6_df_rel,
        factor_cols=["MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM"],
        method="auto",
        periods=periods,
        min_periods=12,
    )

    equilibrium_capm = build_equilibrium_covariance_gen(
        returns_df=ff6_df_rel,
        factor_cols=["MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM"],
        method="CAPM",
        periods=periods,
        market_returns=ff6_df_rel["MKT_RF"],
        min_periods=12,
    )

    equilibrium_data = {**equilibrium_hist, **equilibrium_capm}

    # Example labels:
    # AUTO_expanding, AUTO_120, AUTO_180, AUTO_240
    # CAPM_expanding, CAPM_120, CAPM_180, CAPM_240

2) Yearly walk-forward over selected equilibrium specifications::

    grid_kwargs_rf = {
        "n_estimators_grid": [50],
        "max_depth_grid": [4],
        "min_samples_leaf_grid": [10],
        "min_samples_split_grid": [20],
        "max_features_grid": [2, 4, 7],
        "bootstrap_grid": [True],
        "max_samples_grid": [None],
        "use_distance_weights_grid": [True],
        "bandwidth_percentile_grid": [20, 40],
        "distance_power_grid": [1, 2],
        "return_weight_power_grid": [0.0, 0.5, 1.0, 2.0],
        "objective": ["ic_z", "da_centered", "dp_bl"],
        "objective_simplex_n": 4,
        "n_jobs": -1,
        "random_state": 42,
    }

    results_by_equilibrium_rf, combined_results_df_rf, combined_predictions_df_rf = (
        run_random_forest_walkforward_for_half_lives_parallel_gen(
            ff6_df_rel=ff6_df_rel,
            economic_variables_final=economic_variables_final,
            equilibrium_data=equilibrium_data,
            equilibrium_labels=[
                "CAPM_expanding",
                "CAPM_120",
                "CAPM_180",
                "CAPM_240",
            ],
            first_validation_year=2020,
            last_validation_year=2022,
            validation_window_years=3,
            train_start="1978-01-01",
            factor_cols=None,
            grid_kwargs=grid_kwargs_rf,
            recovery=True,
            recovery_dir="rf_recovery_gen",
            n_half_life_jobs=4,
        )
    )

3) Monthly refit from selected yearly best parameters::

    monthly_predictions_df, monthly_results_df = (
        refit_monthly_from_best_params_parallel_gen(
            best_model_params_df=combined_results_df_rf,
            ff6_df_rel=ff6_df_rel,
            economic_variables_final=economic_variables_final,
            equilibrium_data=equilibrium_data,
            train_start="1978-01-01",
            factor_cols=None,
            n_jobs=1,
            n_half_life_jobs=4,
        )
    )

4) Empirical calibration and confidence-calibrated BL views::

    cal_fns, cal_data, cal_summary = fit_empirical_calibration_functions_by_factor_gen(
        predictions_df=monthly_predictions_df,
        returns_df=ff6_df_rel,
        equilibrium_data=equilibrium_data,
        equilibrium_label="CAPM_120",
        method="equal_frequency_bins",
        calibration_target="sign_success",
        n_bins=5,
        min_bin_obs=6,
        confidence_transform="auto",
        confidence_transform_k=2.0,
        calibration_x="signed",
        calibration_min_history=24,
        calibration_window=None,
    )

    views_df, gamma_df, view_details_df = compute_confidence_calibrated_views_gen(
        predicted_returns_df=monthly_predictions_df,
        returns_df=ff6_df_rel,
        calibration_functions=cal_fns,
        equilibrium_data=equilibrium_data,
        equilibrium_label="CAPM_120",
    )

Recovery architecture
---------------------
With ``recovery=True``, each completed factor/year is stored incrementally
under ``<recovery_dir>/<equilibrium_label>_dataset`` as partitioned Parquet
files.  Small factor-level Excel workbooks are written under the dataset's
``excel_checkpoints`` folder.  The compact cumulative Excel workbook is written
only once at the end by default.

The optional Parquet dependency can be installed with::

    conda install -c conda-forge pyarrow

Full grid results and diagnostics remain available in Parquet and in the
returned DataFrames, but are deliberately excluded from the cumulative Excel
workbook.
"""

import os
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from itertools import product
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

from .tree_rf_common import (
    _month_end_index,
    _safe_ic,
    _effective_sample_size,
    save_walkforward_recovery_workbook,
    read_walkforward_recovery_workbook,
)


# ============================================================
# 1. Helpers: equilibrium statistics, z-scores, metrics, objectives
# ============================================================

from itertools import combinations_with_replacement
from joblib import Parallel, delayed


def _coerce_metric_name_gen(name):
    """Normalize metric aliases used in objective specifications."""
    aliases = {
        "ic": "ic",
        "raw_ic": "ic",
        "test_ic": "ic",
        "abs_ic": "abs_ic",
        "r2": "r2",
        "mse": "mse",
        "rmse": "rmse",

        "ic_z": "ic_z",
        "z_ic": "ic_z",
        "abs_ic_z": "abs_ic_z",
        "abs_z_ic": "abs_ic_z",

        "r2_z": "r2_z",
        "z_r2": "r2_z",

        "da": "da",
        "directional_accuracy": "da",
        "da_centered": "da_centered",
        "centered_da": "da_centered",

        "dp_bl": "dp_bl",
        "dp^{bl}": "dp_bl",
        "bl_directional_payoff": "dp_bl",

        "mse_z": "mse_z",
        "z_mse": "mse_z",
        "rmse_z": "rmse_z",
        "z_rmse": "rmse_z",
    }

    key = str(name).strip().lower()

    if key not in aliases:
        raise ValueError(
            f"Unknown objective/metric '{name}'. Supported metrics are: "
            "ic, abs_ic, r2, mse, rmse, ic_z, abs_ic_z, r2_z, "
            "da, da_centered, dp_bl, mse_z, rmse_z."
        )

    return aliases[key]


def _safe_corr_gen(a, b):
    """Correlation with NaN/constant protection."""
    x = pd.Series(a, dtype=float)
    y = pd.Series(b, dtype=float)
    common = x.dropna().index.intersection(y.dropna().index)
    if len(common) < 2:
        return np.nan
    x = x.loc[common]
    y = y.loc[common]
    if x.nunique(dropna=True) <= 1 or y.nunique(dropna=True) <= 1:
        return np.nan
    return float(x.corr(y))


def _equilibrium_label_gen(method, period):
    """Return the canonical label used by generalized equilibrium bundles."""
    method_key = str(method).strip().lower()
    method_name = "CAPM" if method_key == "capm" else method_key.upper()
    suffix = "expanding" if period is None else str(int(period) if float(period).is_integer() else period)
    return f"{method_name}_{suffix}"


def _covariance_sigma_gen(covariance_df, factor_cols, index):
    """Extract per-factor volatility from a date/factor MultiIndex covariance table."""
    sigma = pd.DataFrame(np.nan, index=index, columns=factor_cols, dtype=float)
    if covariance_df is None or covariance_df.empty:
        return sigma

    for factor in factor_cols:
        try:
            diag = covariance_df.loc[(slice(None), factor), factor]
            diag.index = diag.index.get_level_values(0)
            sigma.loc[diag.index, factor] = np.sqrt(diag.clip(lower=0.0))
        except (KeyError, IndexError):
            pass
    return sigma.replace(0.0, np.nan)


def build_equilibrium_covariance_gen(
    returns_df,
    factor_cols=None,
    method="auto",
    periods=(None, 120, 180, 240),
    market_returns=None,
    market_col="MKT_RF",
    min_periods=12,
    capm_estimation="rolling",
):
    """
    Precompute equilibrium returns and factor covariance matrices.

    Purpose
    -------
    This function separates equilibrium/covariance estimation from the RF,
    calibration, and later Black-Litterman stages. Every downstream function
    consumes the returned bundle rather than recomputing equilibrium statistics.

    The same Pi_t and Sigma_t objects can therefore be reused consistently by
    RF training, forecast evaluation, calibration, and BL.


    Timing convention
    -----------------
    Every object stored at month t uses information available through month t
    only. It can therefore be used with X_t to evaluate/predict r_{t+1}
    without look-ahead.


    Methods
    -------
    "auto"
        Historical equilibrium.

        period=None:
            Expanding historical mean and covariance.

        Numeric period H:
            EWMA historical mean and covariance using half-life H months.

        Thus under method="auto", numeric periods always represent EWMA
        half-lives.


    "ewma"
        Explicit EWMA historical equilibrium/covariance.

        Every supplied period must be numeric. period=None is invalid.

        This behaves like the numeric-period branch of method="auto".


    "CAPM" / "capm"
        CAPM-implied factor equilibrium:

            Pi_MKT,t = E_t[MKT_RF]

            beta_i,t =
                Cov_t(F_i, MKT_RF)
                -------------------
                   Var_t(MKT_RF)

            Pi_i,t = beta_i,t * Pi_MKT,t


        period=None:
            Expanding market mean,
            expanding factor/market covariance,
            expanding market variance,
            expanding full factor covariance matrix.

            capm_estimation is ignored because there is no finite estimation
            period.


        Numeric period H:
            The estimation method is controlled by capm_estimation.

            capm_estimation="rolling"
                H is interpreted as a rolling-window length.

                Uses:
                    rolling H-month market mean,
                    rolling H-month factor/market covariance,
                    rolling H-month market variance,
                    rolling H-month full factor covariance matrix.

            capm_estimation="ewma"
                H is interpreted as an EWMA half-life.

                Uses:
                    EWMA market mean,
                    EWMA factor/market covariance,
                    EWMA market variance,
                    EWMA full factor covariance matrix,

                with:

                    halflife=H
                    adjust=False
                    min_periods=min_periods


        If MKT_RF is included in factor_cols, its beta is exactly 1 and its
        equilibrium return is the estimated market equilibrium return.

        If MKT_RF is not in factor_cols, market_returns must be supplied, or
        market_col must exist in returns_df.


    Labels
    ------
    Labels are intentionally unchanged by capm_estimation.

    Examples:

        AUTO_expanding
        AUTO_120
        AUTO_180
        AUTO_240

        CAPM_expanding
        CAPM_120
        CAPM_180
        CAPM_240

    Therefore:

        CAPM_180

    can represent either rolling or EWMA CAPM estimation depending on the
    capm_estimation argument used when the equilibrium bundle was created.

    The chosen estimator is stored explicitly in the metadata field
    "capm_estimation".


    Parameters
    ----------
    returns_df : pandas.DataFrame
        Monthly factor returns indexed by date.

    factor_cols : sequence or None
        Factors for which equilibrium returns and covariance matrices are
        required. None uses every column in returns_df.

    method : {'auto', 'ewma', 'CAPM'}
        Equilibrium/covariance estimation method.

    periods : sequence
        Estimation periods, typically:

            [None, 120, 180, 240]

        Interpretation depends on method.

        For method="auto":
            numeric values are EWMA half-lives.

        For method="CAPM":
            numeric values are rolling-window lengths when
            capm_estimation="rolling", and EWMA half-lives when
            capm_estimation="ewma".

    market_returns : pandas.Series or None
        Market excess-return series used only for CAPM.

        If None and market_col exists in returns_df, that column is used.

    market_col : str, default 'MKT_RF'
        Name assigned to / used for the market excess-return series.

    min_periods : int, default 12
        Minimum observations required before estimates are available.

    capm_estimation : {'rolling', 'ewma'}, default 'rolling'
        Estimator used for numeric CAPM periods.

        "rolling":
            Ordinary rolling mean/covariance/variance.

        "ewma":
            Exponentially weighted mean/covariance/variance using period as
            the half-life.

        This parameter has no effect for method!="CAPM".

        It also has no effect on the period=None CAPM case, which remains
        expanding.


    Returns
    -------
    equilibrium_data : dict
        Dictionary keyed by labels such as:

            AUTO_expanding
            AUTO_120
            CAPM_expanding
            CAPM_120

        Each entry contains:

            equilibrium : DataFrame
                Pi_t, indexed by date with factor columns.

            covariance : DataFrame
                Sigma_t in pandas pairwise-covariance form, with row
                MultiIndex (date, factor) and columns=factor_cols.

            sigma : DataFrame
                Per-factor volatility sqrt(diag(Sigma_t)).

            beta : DataFrame or None
                CAPM beta series when method="CAPM"; otherwise None.

            method : str
                Main equilibrium method.

            effective_method : str
                Actual estimator used for the specification.

            capm_estimation : str or None
                "rolling" or "ewma" for CAPM specifications.
                None for non-CAPM specifications.

            period : int or None
                Estimation period.

            min_periods : int

            factor_cols : list

            market_col : str or None


    Notes
    -----
    The ``period`` metadata is also used by the generalized RF pipeline as the
    time-decay half-life for sample weights, preserving the original REGIMES
    linkage between the equilibrium specification and RF time weighting.

    Thus, even when:

        method="CAPM"
        capm_estimation="rolling"
        period=180

    the RF time-weighting layer still interprets period=180 as its EWMA
    sample-weight half-life, exactly as in the existing generalized
    architecture.

    This function does not alter that existing linkage.
    """

    # ========================================================
    # Normalize returns and factor columns
    # ========================================================

    returns = _month_end_index(
        returns_df
    ).astype(float)

    if factor_cols is None:

        factor_cols = list(
            returns.columns
        )

    else:

        factor_cols = list(
            factor_cols
        )


    missing = [
        c
        for c in factor_cols
        if c not in returns.columns
    ]

    if missing:

        raise KeyError(
            f"Factors missing from returns_df: {missing}"
        )


    x = returns[
        factor_cols
    ].copy()


    # ========================================================
    # Normalize method
    # ========================================================

    method_key = str(
        method or "auto"
    ).strip().lower()

    if method_key not in (
        "auto",
        "ewma",
        "capm",
    ):

        raise ValueError(
            "method must be 'auto', 'ewma', or 'CAPM'."
        )


    # ========================================================
    # Normalize CAPM estimator
    # ========================================================

    capm_estimation_key = str(
        capm_estimation or "rolling"
    ).strip().lower()

    if capm_estimation_key not in (
        "rolling",
        "ewma",
    ):

        raise ValueError(
            "capm_estimation must be 'rolling' or 'ewma'."
        )


    # ========================================================
    # Validate periods
    # ========================================================

    periods = list(
        periods
    )

    if not periods:

        raise ValueError(
            "periods must contain at least one value."
        )


    # ========================================================
    # Prepare CAPM market series
    # ========================================================

    market = None

    if method_key == "capm":

        if market_returns is not None:

            market = pd.Series(
                market_returns,
                dtype=float,
            ).copy()

            market.index = (
                pd.to_datetime(
                    market.index
                )
                .to_period("M")
                .to_timestamp("M")
            )

            market = (
                market
                .sort_index()
                .rename(market_col)
            )


        elif market_col in returns.columns:

            market = returns[
                market_col
            ].copy()


        else:

            raise ValueError(
                "method='CAPM' requires market_returns or a "
                f"market_col column ({market_col!r}) in returns_df."
            )


        market = market.reindex(
            returns.index
        )


    # ========================================================
    # Build equilibrium specifications
    # ========================================================

    out = {}


    for period in periods:

        # ----------------------------------------------------
        # Normalize period
        # ----------------------------------------------------

        if period is not None:

            period = int(
                period
            )

            if period <= 0:

                raise ValueError(
                    "Numeric periods must be positive integers."
                )


        # ----------------------------------------------------
        # Preserve existing label structure
        # ----------------------------------------------------

        label = _equilibrium_label_gen(
            method_key,
            period,
        )


        # ====================================================
        # HISTORICAL AUTO
        # ====================================================

        if method_key == "auto":

            if period is None:

                pi = (
                    x
                    .expanding(
                        min_periods=min_periods
                    )
                    .mean()
                )

                covariance = (
                    x
                    .expanding(
                        min_periods=min_periods
                    )
                    .cov()
                )

                effective_method = "expanding"


            else:

                pi = (
                    x
                    .ewm(
                        halflife=period,
                        min_periods=min_periods,
                        adjust=False,
                    )
                    .mean()
                )

                covariance = (
                    x
                    .ewm(
                        halflife=period,
                        min_periods=min_periods,
                        adjust=False,
                    )
                    .cov()
                )

                effective_method = "ewma"


            beta_df = None


        # ====================================================
        # EXPLICIT HISTORICAL EWMA
        # ====================================================

        elif method_key == "ewma":

            if period is None:

                raise ValueError(
                    "method='ewma' requires every period "
                    "to be numeric."
                )


            pi = (
                x
                .ewm(
                    halflife=period,
                    min_periods=min_periods,
                    adjust=False,
                )
                .mean()
            )

            covariance = (
                x
                .ewm(
                    halflife=period,
                    min_periods=min_periods,
                    adjust=False,
                )
                .cov()
            )

            effective_method = "ewma"

            beta_df = None


        # ====================================================
        # CAPM
        # ====================================================

        else:

            beta_df = pd.DataFrame(
                np.nan,
                index=x.index,
                columns=factor_cols,
                dtype=float,
            )

            pi = pd.DataFrame(
                np.nan,
                index=x.index,
                columns=factor_cols,
                dtype=float,
            )


            # ------------------------------------------------
            # CAPM expanding
            # ------------------------------------------------

            if period is None:

                market_mean = (
                    market
                    .expanding(
                        min_periods=min_periods
                    )
                    .mean()
                )

                market_var = (
                    market
                    .expanding(
                        min_periods=min_periods
                    )
                    .var(
                        ddof=1
                    )
                )

                covariance = (
                    x
                    .expanding(
                        min_periods=min_periods
                    )
                    .cov()
                )

                effective_method = "expanding_beta"


            # ------------------------------------------------
            # CAPM rolling
            # ------------------------------------------------

            elif capm_estimation_key == "rolling":

                market_mean = (
                    market
                    .rolling(
                        window=period,
                        min_periods=min_periods,
                    )
                    .mean()
                )

                market_var = (
                    market
                    .rolling(
                        window=period,
                        min_periods=min_periods,
                    )
                    .var(
                        ddof=1
                    )
                )

                covariance = (
                    x
                    .rolling(
                        window=period,
                        min_periods=min_periods,
                    )
                    .cov()
                )

                effective_method = "rolling_beta"


            # ------------------------------------------------
            # CAPM EWMA
            # ------------------------------------------------

            else:

                market_mean = (
                    market
                    .ewm(
                        halflife=period,
                        adjust=False,
                        min_periods=min_periods,
                    )
                    .mean()
                )

                market_var = (
                    market
                    .ewm(
                        halflife=period,
                        adjust=False,
                        min_periods=min_periods,
                    )
                    .var()
                )

                covariance = (
                    x
                    .ewm(
                        halflife=period,
                        adjust=False,
                        min_periods=min_periods,
                    )
                    .cov()
                )

                effective_method = "ewma_beta"


            # ------------------------------------------------
            # Factor betas and CAPM equilibrium returns
            # ------------------------------------------------

            for factor in factor_cols:

                # Market itself
                if factor == market_col:

                    beta = pd.Series(
                        1.0,
                        index=x.index,
                        dtype=float,
                    )


                # --------------------------------------------
                # Non-market factors
                # --------------------------------------------

                else:

                    if period is None:

                        cov_with_market = (
                            x[factor]
                            .expanding(
                                min_periods=min_periods
                            )
                            .cov(
                                market
                            )
                        )


                    elif capm_estimation_key == "rolling":

                        cov_with_market = (
                            x[factor]
                            .rolling(
                                window=period,
                                min_periods=min_periods,
                            )
                            .cov(
                                market
                            )
                        )


                    else:

                        cov_with_market = (
                            x[factor]
                            .ewm(
                                halflife=period,
                                adjust=False,
                                min_periods=min_periods,
                            )
                            .cov(
                                market
                            )
                        )


                    beta = (
                        cov_with_market
                        / market_var
                    )


                beta_df[
                    factor
                ] = beta


                pi[
                    factor
                ] = (
                    beta
                    * market_mean
                )


            # ------------------------------------------------
            # Enforce exact market identity
            # ------------------------------------------------

            if market_col in factor_cols:

                beta_df[
                    market_col
                ] = 1.0

                pi[
                    market_col
                ] = market_mean


        # ====================================================
        # Volatility from covariance diagonal
        # ====================================================

        sigma = _covariance_sigma_gen(
            covariance,
            factor_cols,
            x.index,
        )


        # ====================================================
        # Store specification
        # ====================================================

        out[
            label
        ] = {

            "label": label,

            "method": (
                "CAPM"
                if method_key == "capm"
                else method_key
            ),

            "effective_method": effective_method,

            "capm_estimation": (
                capm_estimation_key
                if method_key == "capm"
                else None
            ),

            "period": period,

            "min_periods": int(
                min_periods
            ),

            "factor_cols": list(
                factor_cols
            ),

            "market_col": (
                market_col
                if method_key == "capm"
                else None
            ),

            "equilibrium": pi,

            "covariance": covariance,

            "sigma": sigma,

            "beta": beta_df,
        }


    return out



def _get_equilibrium_spec_gen(equilibrium_data, equilibrium_label):
    """Validate and return one precomputed equilibrium/covariance specification."""
    if equilibrium_data is None:
        raise ValueError("equilibrium_data is required.")
    if equilibrium_label is None:
        if len(equilibrium_data) == 1:
            equilibrium_label = next(iter(equilibrium_data))
        else:
            raise ValueError(
                "equilibrium_label is required when equilibrium_data contains "
                "more than one specification."
            )
    if equilibrium_label not in equilibrium_data:
        raise KeyError(
            f"equilibrium_label={equilibrium_label!r} not found. "
            f"Available labels: {list(equilibrium_data.keys())}"
        )
    spec = equilibrium_data[equilibrium_label]
    required = {"equilibrium", "covariance", "sigma", "period", "method"}
    missing = required.difference(spec.keys())
    if missing:
        raise KeyError(f"Equilibrium specification {equilibrium_label!r} is missing: {sorted(missing)}")
    return spec


def compute_equilibrium_stats_gen(
    equilibrium_data,
    equilibrium_label,
    factor_cols=None,
):
    """
    Retrieve precomputed progressive equilibrium mean and volatility.

    This generalized version does not estimate Pi_t or sigma_t internally.
    They are selected from the bundle returned by
    :func:`build_equilibrium_covariance_gen`, ensuring that RF training,
    calibration, forecast evaluation, and later BL calculations use exactly
    the same precomputed equilibrium/covariance history.
    """
    spec = _get_equilibrium_spec_gen(equilibrium_data, equilibrium_label)
    pi = spec["equilibrium"]
    sigma = spec["sigma"]

    if factor_cols is not None:
        factor_cols = list(factor_cols)
        missing = [c for c in factor_cols if c not in pi.columns or c not in sigma.columns]
        if missing:
            raise KeyError(
                f"Factors missing from equilibrium specification {equilibrium_label!r}: {missing}"
            )
        pi = pi[factor_cols]
        sigma = sigma[factor_cols]

    return pi.copy(), sigma.copy()


def compute_forward_z_scores_gen(
    returns_df,
    equilibrium_data,
    equilibrium_label,
):
    """
    Precompute forward z-scores used by the RF pipeline.

    For each predictor month t:
        z_real,t+1 = (r_{t+1} - pi_t) / sigma_t

    The returned DataFrame is indexed by the predictor month t, matching X_t
    and y_forward = returns.shift(-1).  Pi_t and sigma_t are retrieved from the
    precomputed generalized equilibrium bundle rather than re-estimated here.
    """
    returns = _month_end_index(returns_df).astype(float)
    pi, sigma = compute_equilibrium_stats_gen(
        equilibrium_data=equilibrium_data,
        equilibrium_label=equilibrium_label,
        factor_cols=returns.columns,
    )
    pi = pi.reindex(returns.index)
    sigma = sigma.reindex(returns.index)
    y_forward = returns.shift(-1)
    z_forward = (y_forward - pi) / sigma
    return z_forward, pi, sigma

def compute_prediction_z_scores_gen(predicted_returns, realized_returns, pi, sigma):
    """
    Compute z_pred,t+1 and z_real,t+1 for prediction-month-indexed data.

    predicted_returns and realized_returns are indexed by the realized return
    month t+1. Equilibrium statistics pi and sigma are indexed by the
    information month t. Internally this function aligns each prediction month
    with the previous month-end equilibrium estimate.
    """
    pred = pd.Series(predicted_returns, dtype=float).dropna()
    real = pd.Series(realized_returns, dtype=float)
    pi_s = pd.Series(pi, dtype=float)
    sigma_s = pd.Series(sigma, dtype=float).replace(0.0, np.nan)

    rows = []
    for pred_date, pred_value in pred.items():
        info_date = (pd.Timestamp(pred_date) - pd.offsets.MonthEnd(1)).to_period("M").to_timestamp("M")
        if pred_date not in real.index or info_date not in pi_s.index or info_date not in sigma_s.index:
            continue
        denom = sigma_s.loc[info_date]
        if pd.isna(denom) or denom == 0:
            continue
        r_value = real.loc[pred_date]
        if pd.isna(r_value):
            continue
        rows.append({
            "prediction_date": pred_date,
            "info_date": info_date,
            "pred": pred_value,
            "real": r_value,
            "pi": pi_s.loc[info_date],
            "sigma": denom,
            "z_pred": (pred_value - pi_s.loc[info_date]) / denom,
            "z_real": (r_value - pi_s.loc[info_date]) / denom,
        })

    if not rows:
        return pd.DataFrame(columns=["prediction_date", "info_date", "pred", "real", "pi", "sigma", "z_pred", "z_real"])
    return pd.DataFrame(rows).set_index("prediction_date")


def compute_rf_forecast_metrics_gen(
    y_pred,
    y_real,
    pi=None,
    sigma=None,
    prefix="test_",
):
    """
    Compute raw and equilibrium-relative RF evaluation metrics.

    Raw metrics
    -----------
    mse
        Mean squared error in raw-return space.

    rmse
        Root mean squared error in raw-return space.

    r2
        Conventional coefficient of determination in raw-return space:

            R2 = 1 - sum((r_real - r_pred)^2)
                     / sum((r_real - mean(r_real))^2)

    ic
        Pearson correlation between predicted and realized raw returns.


    BL / equilibrium-relative metrics
    ---------------------------------
    ic_z
        Pearson correlation between predicted and realized equilibrium-relative
        z-scores.

    abs_ic_z
        Absolute value of ic_z.

    r2_z
        Coefficient of determination in equilibrium-relative z-space:

            R2_z =
                1
                - sum((z_real - z_pred)^2)
                  / sum((z_real - mean(z_real))^2)

        This uses the same definition as the pooled BL forecast-evaluation
        diagnostics elsewhere in the generalized REGIMES pipeline.

        R2_z = 1 indicates perfect prediction.

        R2_z = 0 indicates prediction error equal to that obtained from using
        the sample mean of z_real as the constant benchmark over the evaluation
        window.

        R2_z may be negative and is unbounded below.

    da
        Directional accuracy in z-space.

    da_centered
        Directional accuracy minus 0.5:

            DA_centered = DA - 0.5

    dp_bl
        Black-Litterman directional payoff:

            DP_BL = mean(sign(z_pred) * z_real)

    mse_z
        Mean squared error between z_real and z_pred.

    rmse_z
        Root mean squared error between z_real and z_pred.


    Notes
    -----
    If pi or sigma are not provided, all z-based metrics are returned as NaN.
    """

    pred = pd.Series(y_pred, dtype=float).dropna()
    real = pd.Series(y_real, dtype=float)

    idx = pred.index.intersection(real.dropna().index)

    pred = pred.loc[idx]
    real = real.loc[idx]

    out = {}

    n = len(idx)
    out[prefix + "n"] = n

    # ---------------------------------------------------------
    # No observations
    # ---------------------------------------------------------

    if n == 0:

        raw_names = [
            "mse",
            "rmse",
            "r2",
            "ic",
        ]

        z_names = [
            "ic_z",
            "abs_ic_z",
            "r2_z",
            "da",
            "da_centered",
            "dp_bl",
            "mse_z",
            "rmse_z",
        ]

        for name in raw_names + z_names:
            out[prefix + name] = np.nan

        return out

    # ---------------------------------------------------------
    # Raw-return metrics
    # ---------------------------------------------------------

    mse = mean_squared_error(real, pred)

    out[prefix + "mse"] = mse
    out[prefix + "rmse"] = float(np.sqrt(mse))

    out[prefix + "r2"] = (
        r2_score(real, pred)
        if n >= 2
        else np.nan
    )

    out[prefix + "ic"] = _safe_corr_gen(
        pred,
        real,
    )

    # ---------------------------------------------------------
    # Construct equilibrium-relative z-scores
    # ---------------------------------------------------------

    if pi is None or sigma is None:

        z_df = pd.DataFrame()

    else:

        z_df = compute_prediction_z_scores_gen(
            pred,
            real,
            pi,
            sigma,
        )

    # ---------------------------------------------------------
    # Missing z-score information
    # ---------------------------------------------------------

    if z_df.empty:

        out[prefix + "ic_z"] = np.nan
        out[prefix + "abs_ic_z"] = np.nan
        out[prefix + "r2_z"] = np.nan
        out[prefix + "da"] = np.nan
        out[prefix + "da_centered"] = np.nan
        out[prefix + "dp_bl"] = np.nan
        out[prefix + "mse_z"] = np.nan
        out[prefix + "rmse_z"] = np.nan

    # ---------------------------------------------------------
    # z-space metrics
    # ---------------------------------------------------------

    else:

        z_pred = z_df["z_pred"]
        z_real = z_df["z_real"]

        # Information coefficient in z-space.
        ic_z = _safe_corr_gen(
            z_pred,
            z_real,
        )

        # Conventional R2 in z-space.
        r2_z = (
            r2_score(z_real, z_pred)
            if len(z_df) >= 2
            else np.nan
        )

        # Directional accuracy.
        signs_valid = (
            z_pred.notna()
            & z_real.notna()
            & (z_pred != 0)
            & (z_real != 0)
        )

        if signs_valid.sum() == 0:

            da = np.nan

        else:

            da = float(
                (
                    np.sign(z_pred[signs_valid])
                    == np.sign(z_real[signs_valid])
                ).mean()
            )

        # BL directional payoff.
        dp_bl = (
            float(
                (
                    np.sign(z_pred)
                    * z_real
                )
                .dropna()
                .mean()
            )
            if len(z_df)
            else np.nan
        )

        # Squared-error metrics in z-space.
        mse_z = (
            mean_squared_error(
                z_real,
                z_pred,
            )
            if len(z_df)
            else np.nan
        )

        out[prefix + "ic_z"] = ic_z

        out[prefix + "abs_ic_z"] = (
            abs(ic_z)
            if pd.notna(ic_z)
            else np.nan
        )

        out[prefix + "r2_z"] = r2_z

        out[prefix + "da"] = da

        out[prefix + "da_centered"] = (
            da - 0.5
            if pd.notna(da)
            else np.nan
        )

        out[prefix + "dp_bl"] = dp_bl

        out[prefix + "mse_z"] = mse_z

        out[prefix + "rmse_z"] = (
            float(np.sqrt(mse_z))
            if pd.notna(mse_z)
            else np.nan
        )

    return out


def _metric_value_from_metrics_gen(metrics, metric_name, prefix="test_"):
    """Return a maximization-oriented metric value from a metrics dict/Series."""
    name = _coerce_metric_name_gen(metric_name)
    key = prefix + name
    if name == "mse":
        return -metrics.get(prefix + "mse", np.nan)
    if name == "rmse":
        return -metrics.get(prefix + "rmse", np.nan)
    if name == "mse_z":
        return -metrics.get(prefix + "mse_z", np.nan)
    if name == "rmse_z":
        return -metrics.get(prefix + "rmse_z", np.nan)
    if name == "abs_ic":
        value = metrics.get(prefix + "ic", np.nan)
        return abs(value) if pd.notna(value) else np.nan
    return metrics.get(key, np.nan)


def generate_objective_weight_lattice_gen(metric_names, objective_simplex_n=4, partition_n=None):
    """
    Generate non-negative objective weights on the simplex.

    If objective_simplex_n=4, the grid step is 1/4 = 0.25. For three metrics,
    the generated weights are all (a,b,c) with a+b+c=1 and each component
    in {0, 0.25, 0.50, 0.75, 1.00}.

    Backward compatibility
    ----------------------
    partition_n is accepted as an alias for objective_simplex_n.
    """
    if partition_n is not None:
        objective_simplex_n = partition_n

    metric_names = [_coerce_metric_name_gen(m) for m in metric_names]
    k = len(metric_names)
    n = int(objective_simplex_n)
    if n <= 0:
        raise ValueError("objective_simplex_n must be a positive integer.")

    weights = []

    def rec(remaining, slots, prefix):
        if slots == 1:
            weights.append(prefix + [remaining])
            return
        for v in range(remaining + 1):
            rec(remaining - v, slots - 1, prefix + [v])

    rec(n, k, [])
    rows = []
    for ints in weights:
        row = {m: v / n for m, v in zip(metric_names, ints)}
        row["objective_label"] = "+".join(f"{m}:{row[m]:.4g}" for m in metric_names)
        rows.append(row)
    return rows


def _build_objective_weight_grid_gen(objective, objective_simplex_n=4, objective_weights_grid=None, objective_partition_n=None):
    """
    Backward-compatible objective specification.

    objective can be:
        - str: legacy objective, e.g. "mse", "ic", "r2"
        - list/tuple of metric names: generate simplex lattice weights

    objective_weights_grid can override the generated lattice. It should be
    a list of dicts, e.g. [{"ic_z":0.5, "da_centered":0.25, "dp_bl":0.25}].
    """
    if isinstance(objective, str):
        metrics = [_coerce_metric_name_gen(objective)]
        return [{metrics[0]: 1.0, "objective_label": metrics[0]}], metrics

    metrics = [_coerce_metric_name_gen(m) for m in objective]
    if len(metrics) == 0:
        raise ValueError("objective metric list cannot be empty.")

    if objective_weights_grid is None:
        if objective_partition_n is not None:
            objective_simplex_n = objective_partition_n
        grid = generate_objective_weight_lattice_gen(metrics, objective_simplex_n=objective_simplex_n)
    else:
        grid = []
        for w in objective_weights_grid:
            row = {_coerce_metric_name_gen(k): float(v) for k, v in w.items() if k != "objective_label"}
            missing = [m for m in metrics if m not in row]
            if missing:
                raise ValueError(f"objective_weights_grid entry missing metrics: {missing}")
            total = sum(row[m] for m in metrics)
            if not np.isclose(total, 1.0):
                raise ValueError("Each objective_weights_grid entry must sum to 1.")
            row["objective_label"] = w.get("objective_label", "+".join(f"{m}:{row[m]:.4g}" for m in metrics))
            grid.append(row)
    return grid, metrics


def compute_objective_score_gen(metrics, objective_weights, metric_names, prefix="test_"):
    """Compute the linear-combination objective score from stored metrics."""
    score = 0.0
    valid_any = False
    for m in metric_names:
        val = _metric_value_from_metrics_gen(metrics, m, prefix=prefix)
        weight = objective_weights.get(m, 0.0)
        if pd.notna(val):
            score += weight * val
            valid_any = True
        else:
            return np.nan
    return score if valid_any else np.nan


def _summarize_grid_results_numeric_safe_gen(grid_results_df, group_cols):
    """
    Summarize grid-search rows while aggregating only numeric metric columns.

    This avoids pandas aggregation failures caused by non-numeric columns whose
    names begin with ``test_`` such as ``test_start`` and ``test_end``.
    """
    if grid_results_df is None or grid_results_df.empty:
        return pd.DataFrame()

    group_cols = [c for c in group_cols if c in grid_results_df.columns]

    agg_map = {
        "avg_score": ("score", "mean"),
        "median_score": ("score", "median"),
        "std_score": ("score", "std"),
        "n_windows": ("score", "count"),
    }

    numeric_cols = set(grid_results_df.select_dtypes(include=[np.number, "bool"]).columns)
    metric_cols = [
        c for c in grid_results_df.columns
        if c.startswith("test_") and c in numeric_cols
    ]

    for col in metric_cols:
        suffix = col.replace("test_", "")
        agg_map[f"avg_{suffix}"] = (col, "mean")
        agg_map[f"median_{suffix}"] = (col, "median")
        agg_map[f"std_{suffix}"] = (col, "std")

    return (
        grid_results_df
        .groupby(group_cols, as_index=False, dropna=False)
        .agg(**agg_map)
    )


def _best_params_from_param_summary_gen(param_summary_df):
    """Return the best parameter row per factor from a parameter summary."""
    if param_summary_df is None or param_summary_df.empty:
        return pd.DataFrame()
    return (
        param_summary_df
        .sort_values(["factor", "avg_score"], ascending=[True, False])
        .groupby("factor", as_index=False)
        .head(1)
        .set_index("factor")
        .sort_index()
    )


def _safe_path_component_gen(value):
    """Convert a factor/label value into a filesystem-safe path component."""
    value = str(value)
    for old, new in [("/", "_"), ("\\", "_"), (" ", "_"), (":", "_"), ("*", "_")]:
        value = value.replace(old, new)
    return value


def _require_parquet_engine_gen():
    """
    Verify that pandas can write Parquet files.

    The incremental recovery format requires either ``pyarrow`` or
    ``fastparquet``. The check is performed only when Parquet recovery is
    actually used, so importing this module does not require either package.
    """
    try:
        import pyarrow  # noqa: F401
        return "pyarrow"
    except ImportError:
        try:
            import fastparquet  # noqa: F401
            return "fastparquet"
        except ImportError as exc:
            raise ImportError(
                "Incremental Parquet recovery requires 'pyarrow' or "
                "'fastparquet'. Install one in the active environment, for "
                "example: conda install -c conda-forge pyarrow"
            ) from exc


def _atomic_write_parquet_gen(df, output_file, compression="snappy"):
    """Write a DataFrame atomically so interrupted writes do not corrupt recovery."""
    _require_parquet_engine_gen()
    output_file = os.fspath(output_file)
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    temp_file = output_file + ".tmp.parquet"
    df.to_parquet(temp_file, index=True, compression=compression)
    os.replace(temp_file, output_file)


def _recovery_partition_file_gen(
    recovery_dataset_dir,
    table_name,
    validation_year,
    final_test_year,
    factor,
):
    """Return the deterministic Parquet path for one factor/year/table unit."""
    return os.path.join(
        recovery_dataset_dir,
        table_name,
        f"validation_year={int(validation_year)}",
        f"final_test_year={int(final_test_year)}",
        f"factor={_safe_path_component_gen(factor)}.parquet",
    )


def _write_factor_parquet_recovery_gen(
    recovery_dataset_dir,
    validation_year,
    final_test_year,
    factor,
    predictions_df,
    results_df,
    diag_df,
    grid_results_df,
    param_summary_df,
    best_params_df,
    timing_df,
    metadata=None,
    compression="snappy",
):
    """
    Persist one completed factor/year unit as independent Parquet files.

    Each logical output table is stored separately. Existing files for the same
    factor/year are replaced atomically; files from earlier factors or years are
    never rewritten. This makes checkpoint time approximately independent of
    the total accumulated run size.
    """
    tables = {
        "predictions": predictions_df,
        "results": results_df,
        "diagnostics": diag_df,
        "grid_results": grid_results_df,
        "param_summary": param_summary_df,
        "best_params": best_params_df,
        "timing": timing_df,
    }
    for table_name, frame in tables.items():
        if frame is None:
            frame = pd.DataFrame()
        path = _recovery_partition_file_gen(
            recovery_dataset_dir,
            table_name,
            validation_year,
            final_test_year,
            factor,
        )
        _atomic_write_parquet_gen(frame, path, compression=compression)

    metadata_path = os.path.join(recovery_dataset_dir, "metadata.json")
    os.makedirs(recovery_dataset_dir, exist_ok=True)
    metadata_out = dict(metadata or {})
    metadata_out.update({
        "last_completed_validation_year": int(validation_year),
        "last_completed_final_test_year": int(final_test_year),
        "last_completed_factor": str(factor),
        "recovery_format": "partitioned_parquet",
    })
    temp_metadata = metadata_path + ".tmp"
    with open(temp_metadata, "w", encoding="utf-8") as fh:
        json.dump(metadata_out, fh, indent=2, default=str)
    os.replace(temp_metadata, metadata_path)


def _read_partitioned_recovery_table_gen(recovery_dataset_dir, table_name):
    """Read and concatenate every available Parquet partition for one table."""
    root = Path(recovery_dataset_dir) / table_name
    if not root.exists():
        return pd.DataFrame()
    files = sorted(root.rglob("*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(path) for path in files], axis=0, sort=False)


def _load_partitioned_recovery_gen(recovery_dataset_dir):
    """Load all currently completed factor/year partitions from recovery."""
    return {
        name: _read_partitioned_recovery_table_gen(recovery_dataset_dir, name)
        for name in (
            "predictions", "results", "diagnostics", "grid_results",
            "param_summary", "best_params", "timing",
        )
    }


def _write_grid_factor_checkpoint_gen(
    checkpoint_file,
    grid_results_df,
    group_cols,
    metadata=None,
):
    """
    Write a small, human-readable factor-level grid checkpoint.

    To keep checkpoint workbooks fast and compact, the full ``grid_results``
    table is not written to Excel. It is retained in the Parquet recovery
    dataset. The workbook contains only ``param_summary``, ``best_params``, and
    metadata, which are the tables normally inspected while a run is evolving.
    """
    if checkpoint_file is None or grid_results_df is None or grid_results_df.empty:
        return

    os.makedirs(os.path.dirname(checkpoint_file) or ".", exist_ok=True)
    param_summary_df = _summarize_grid_results_numeric_safe_gen(grid_results_df, group_cols)
    best_params_df = _best_params_from_param_summary_gen(param_summary_df)
    metadata_df = pd.DataFrame(list((metadata or {}).items()), columns=["key", "value"])

    with pd.ExcelWriter(checkpoint_file, engine="openpyxl") as writer:
        param_summary_df.to_excel(writer, sheet_name="param_summary", index=False)
        best_params_df.reset_index().to_excel(writer, sheet_name="best_params", index=False)
        metadata_df.to_excel(writer, sheet_name="metadata", index=False)


def _write_factor_review_workbook_gen(
    checkpoint_file,
    predictions_df,
    results_df,
    param_summary_df,
    best_params_df,
    timing_df,
    metadata=None,
):
    """
    Write one compact Excel workbook after a factor completes validation/test.

    The workbook is intended for visual inspection during a long run. It does
    not contain full grid results or diagnostics; those are stored in Parquet.
    """
    if checkpoint_file is None:
        return
    os.makedirs(os.path.dirname(checkpoint_file) or ".", exist_ok=True)
    metadata_df = pd.DataFrame(list((metadata or {}).items()), columns=["key", "value"])
    with pd.ExcelWriter(checkpoint_file, engine="openpyxl") as writer:
        predictions_df.to_excel(writer, sheet_name="predictions")
        results_df.to_excel(writer, sheet_name="results")
        param_summary_df.to_excel(writer, sheet_name="param_summary", index=False)
        best_params_df.to_excel(writer, sheet_name="best_params")
        timing_df.to_excel(writer, sheet_name="timing", index=False)
        metadata_df.to_excel(writer, sheet_name="metadata", index=False)


def _write_compact_recovery_workbook_gen(
    output_file,
    predictions_df,
    results_df,
    param_summary_df,
    best_params_df,
    timing_df,
    metadata=None,
):
    """
    Write the compact cumulative Excel workbook.

    Full ``grid_results`` and ``diagnostics`` are deliberately excluded. This
    workbook is normally written only once at the end of the run, avoiding the
    quadratic cost of repeatedly rewriting an ever-growing XLSX file.
    """
    if output_file is None:
        return
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        predictions_df.to_excel(writer, sheet_name="predictions")
        results_df.to_excel(writer, sheet_name="results")
        param_summary_df.to_excel(writer, sheet_name="param_summary", index=False)
        best_params_df.to_excel(writer, sheet_name="best_params")
        timing_df.to_excel(writer, sheet_name="timing", index=False)
        if metadata is not None:
            pd.DataFrame([metadata]).to_excel(writer, sheet_name="metadata", index=False)
    print(f"Compact recovery workbook saved: {output_file}")


# ============================================================
# 2. Unified Random Forest model: plain or weighted
# ============================================================

def fit_random_forest_factor_models_gen(
    ff6_df,
    economic_variables_final,
    factor_cols=None,
    train_start="1978-01-01",
    train_end="2005-12-31",
    test_start="2006-01-01",
    test_end="2010-12-31",
    n_estimators=50,
    max_depth=3,
    min_samples_leaf=20,
    min_samples_split=40,
    max_features=3,
    bootstrap=True,
    max_samples=None,
    oob_score=False,
    use_distance_weights=False,
    distance_power=2,
    bandwidth_percentile=25,
    equilibrium_data=None,
    equilibrium_label=None,
    return_weight_power=0.0,
    return_weight_epsilon=1e-8,
    exclusion_months=36,
    random_state=42,
    n_jobs=-1,
):
    """
    Fit one RandomForestRegressor per factor/target column.

    Backward compatibility
    ----------------------
    Defaults reproduce the previous behavior:
        return_weight_power = 0.0
    so the return-magnitude component equals 1 and sample weights reduce to
    the existing distance × time weighting when use_distance_weights=True.

    Timing convention
    -----------------
    X_t predicts r_{t+1}. Internally:
        y_forward = ff6_df.shift(-1)
    The prediction generated using X_T is stored at T+1.

    New weighting component
    -----------------------
    If return_weight_power=b>0, training observations receive an additional
    return-magnitude weight:
        w_return,i = (|z_real,i| + epsilon)^b
    where:
        z_real,i = (r_{i+1} - Pi_i) / sigma_i
    and Pi_i, sigma_i are progressive historical equilibrium estimates known
    at time i.

    Similarity exclusion
    --------------------
    When use_distance_weights=True, observations within exclusion_months before
    prediction month T are excluded from the RF training sample and therefore
    from distance, time-decay, and return-magnitude weights. The default is 36
    months. The plain use_distance_weights=False branch retains its existing
    non-similarity training behavior and does not apply this exclusion.

    Returns
    -------
    predictions_df, results_df, diagnostics_df
    """
    if factor_cols is None:
        factor_cols = list(ff6_df.columns)

    exclusion_months = int(exclusion_months)
    if exclusion_months < 0:
        raise ValueError("exclusion_months must be a non-negative integer.")

    equilibrium_spec = _get_equilibrium_spec_gen(
        equilibrium_data, equilibrium_label
    )
    if equilibrium_label is None:
        equilibrium_label = equilibrium_spec.get("label")
    # The precomputed specification owns the equilibrium/covariance method and
    # estimation period.  The period also preserves the original RF time-decay
    # linkage: None means no time decay; numeric H means EWMA sample-weight
    # half-life H months.
    time_decay_period = equilibrium_spec.get("period", None)
    equilibrium_method = equilibrium_spec.get("method", None)
    equilibrium_min_periods = equilibrium_spec.get("min_periods", None)

    econ = _month_end_index(economic_variables_final).dropna()
    target = _month_end_index(ff6_df[factor_cols])

    y_forward = target.shift(-1)

    common_idx = econ.index.intersection(y_forward.index)
    econ = econ.loc[common_idx]
    y_forward = y_forward.loc[common_idx]

    # Precompute progressive equilibrium stats and forward z_real values once.
    z_forward, pi_df, sigma_df = compute_forward_z_scores_gen(
        target,
        equilibrium_data=equilibrium_data,
        equilibrium_label=equilibrium_label,
    )
    z_forward = z_forward.reindex(common_idx)

    train_start = pd.to_datetime(train_start).to_period("M").to_timestamp("M")
    train_end = pd.to_datetime(train_end).to_period("M").to_timestamp("M")
    test_start = pd.to_datetime(test_start).to_period("M").to_timestamp("M")
    test_end = pd.to_datetime(test_end).to_period("M").to_timestamp("M")

    train_idx = econ.index[(econ.index >= train_start) & (econ.index <= train_end)]
    test_idx = econ.index[(econ.index >= test_start) & (econ.index <= test_end)]

    predictions_df = pd.DataFrame(
        index=test_idx + pd.offsets.MonthEnd(1),
        columns=factor_cols,
        dtype=float,
    )

    diagnostics_rows = []

    for factor in factor_cols:
        factor_z_forward = z_forward[factor].reindex(econ.index)

        if not use_distance_weights:
            X_train_all = econ.loc[train_idx]
            y_train_all = y_forward.loc[train_idx, factor]

            if return_weight_power and float(return_weight_power) != 0.0:
                return_weights = (factor_z_forward.loc[train_idx].abs() + return_weight_epsilon) ** float(return_weight_power)
            else:
                return_weights = pd.Series(1.0, index=train_idx)

            data = pd.concat(
                [X_train_all, y_train_all.rename("y"), return_weights.rename("w")],
                axis=1,
            ).dropna()

            if len(data) < min_samples_split:
                continue

            X_train = data[econ.columns]
            y_train = data["y"]
            sample_weight = data["w"] if (return_weight_power and float(return_weight_power) != 0.0) else None

            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                min_samples_split=min_samples_split,
                max_features=max_features,
                bootstrap=bootstrap,
                max_samples=max_samples,
                oob_score=oob_score,
                random_state=random_state,
                n_jobs=n_jobs,
            )
            if sample_weight is None:
                model.fit(X_train, y_train)
            else:
                model.fit(X_train, y_train, sample_weight=sample_weight)

            X_test = econ.loc[test_idx]
            pred_values = model.predict(X_test)
            predictions_df.loc[X_test.index + pd.offsets.MonthEnd(1), factor] = pred_values

            oob_value = getattr(model, "oob_score_", np.nan) if oob_score else np.nan
            for T in X_test.index:
                diagnostics_rows.append({
                    "date_T": T,
                    "predicted_return_date": T + pd.offsets.MonthEnd(1),
                    "factor": factor,
                    "bandwidth": np.nan,
                    "effective_n": _effective_sample_size(data["w"]) if sample_weight is not None else np.nan,
                    "max_weight": data["w"].max() if sample_weight is not None else np.nan,
                    "min_weight": data["w"].min() if sample_weight is not None else np.nan,
                    "mean_weight": data["w"].mean() if sample_weight is not None else np.nan,
                    "mean_distance_weight": np.nan,
                    "mean_time_weight": np.nan,
                    "mean_return_weight": data["w"].mean() if sample_weight is not None else np.nan,
                    "return_weight_power": return_weight_power,
                    "exclusion_months": exclusion_months,
                    "exclusion_applied": False,
                    "eligible_train_n": len(data),
                    "equilibrium_label": equilibrium_label,
                    "equilibrium_method": equilibrium_method,
                    "equilibrium_period": time_decay_period,
                    "oob_score": oob_value,
                })

        else:
            for T in test_idx:
                x_T = econ.loc[T]

                exclusion_start = (
                    pd.Timestamp(T)
                    - pd.DateOffset(months=exclusion_months)
                )
                eligible_train_idx = train_idx[
                    train_idx < exclusion_start
                ]

                if len(eligible_train_idx) == 0:
                    continue

                X_train_all = econ.loc[eligible_train_idx]

                distances = np.sqrt(((X_train_all - x_T) ** 2).sum(axis=1))
                bandwidth = np.percentile(distances, bandwidth_percentile)

                if bandwidth <= 0 or pd.isna(bandwidth):
                    positive_distances = distances[distances > 0]
                    bandwidth = 1.0 if len(positive_distances) == 0 else positive_distances.median()

                distance_weights = np.exp(-(distances / bandwidth) ** distance_power)

                if time_decay_period is None:
                    time_weights = pd.Series(1.0, index=X_train_all.index)
                else:
                    age_months = ((T.year - X_train_all.index.year) * 12 + (T.month - X_train_all.index.month))
                    time_weights = pd.Series(2.0 ** (-age_months / time_decay_period), index=X_train_all.index)

                if return_weight_power and float(return_weight_power) != 0.0:
                    return_weights = (factor_z_forward.loc[eligible_train_idx].abs() + return_weight_epsilon) ** float(return_weight_power)
                else:
                    return_weights = pd.Series(1.0, index=X_train_all.index)

                weights = distance_weights * time_weights * return_weights
                y_train_all = y_forward.loc[eligible_train_idx, factor]

                data = pd.concat(
                    [X_train_all, y_train_all.rename("y"), weights.rename("w"),
                     distance_weights.rename("w_distance"), time_weights.rename("w_time"),
                     return_weights.rename("w_return")],
                    axis=1,
                ).dropna()

                if len(data) < min_samples_split:
                    continue

                X_train = data[econ.columns]
                y_train = data["y"]
                sample_weight = data["w"]

                model = RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    min_samples_split=min_samples_split,
                    max_features=max_features,
                    bootstrap=bootstrap,
                    max_samples=max_samples,
                    oob_score=oob_score,
                    random_state=random_state,
                    n_jobs=n_jobs,
                )

                model.fit(X_train, y_train, sample_weight=sample_weight)

                pred = model.predict(pd.DataFrame([x_T], columns=econ.columns))[0]
                prediction_date = T + pd.offsets.MonthEnd(1)
                predictions_df.loc[prediction_date, factor] = pred

                diagnostics_rows.append({
                    "date_T": T,
                    "predicted_return_date": prediction_date,
                    "factor": factor,
                    "bandwidth": bandwidth,
                    "effective_n": _effective_sample_size(sample_weight),
                    "max_weight": sample_weight.max(),
                    "min_weight": sample_weight.min(),
                    "mean_weight": sample_weight.mean(),
                    "mean_distance_weight": data["w_distance"].mean(),
                    "mean_time_weight": data["w_time"].mean(),
                    "mean_return_weight": data["w_return"].mean(),
                    "return_weight_power": return_weight_power,
                    "exclusion_months": exclusion_months,
                    "exclusion_applied": True,
                    "eligible_train_n": len(data),
                    "equilibrium_label": equilibrium_label,
                    "equilibrium_method": equilibrium_method,
                    "equilibrium_period": time_decay_period,
                    "oob_score": getattr(model, "oob_score_", np.nan) if oob_score else np.nan,
                })

    diagnostics_df = pd.DataFrame(diagnostics_rows)
    if diagnostics_df.empty:
        diagnostics_df = pd.DataFrame(columns=[
            "date_T", "predicted_return_date", "factor", "bandwidth", "effective_n",
            "max_weight", "min_weight", "mean_weight", "mean_distance_weight",
            "mean_time_weight", "mean_return_weight", "return_weight_power",
            "exclusion_months", "exclusion_applied", "eligible_train_n",
            "equilibrium_label", "equilibrium_method", "equilibrium_period", "oob_score",
        ])

    results_rows = []

    for factor in factor_cols:
        y_pred = predictions_df[factor].dropna()
        y_real = target[factor].copy()
        metrics = compute_rf_forecast_metrics_gen(
            y_pred,
            y_real,
            pi=pi_df[factor],
            sigma=sigma_df[factor],
            prefix="test_",
        )
        factor_diag = diagnostics_df[diagnostics_df["factor"] == factor]

        row = {
            "factor": factor,
            "model_type": "RandomForestRegressor",
            "train_n": len(train_idx),
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "min_samples_split": min_samples_split,
            "max_features": max_features,
            "bootstrap": bootstrap,
            "max_samples": max_samples,
            "oob_score_enabled": oob_score,
            "oob_score": factor_diag["oob_score"].mean() if len(factor_diag) and "oob_score" in factor_diag else np.nan,
            "n_jobs": n_jobs,
            "use_distance_weights": use_distance_weights,
            "distance_power": distance_power if use_distance_weights else np.nan,
            "bandwidth_percentile": bandwidth_percentile if use_distance_weights else np.nan,
            "equilibrium_label": equilibrium_label,
            "equilibrium_period": time_decay_period,
            "return_weight_power": return_weight_power,
            "return_weight_epsilon": return_weight_epsilon,
            "exclusion_months": exclusion_months,
            "exclusion_applied": bool(use_distance_weights),
            "eligible_train_n": factor_diag["eligible_train_n"].mean() if len(factor_diag) and "eligible_train_n" in factor_diag else np.nan,
            "equilibrium_method": equilibrium_method,
            "equilibrium_min_periods": equilibrium_min_periods,
            "bandwidth": factor_diag["bandwidth"].mean() if len(factor_diag) else np.nan,
            "effective_n": factor_diag["effective_n"].mean() if len(factor_diag) else np.nan,
            "max_weight": factor_diag["max_weight"].mean() if len(factor_diag) else np.nan,
            "min_weight": factor_diag["min_weight"].mean() if len(factor_diag) else np.nan,
            "mean_weight": factor_diag["mean_weight"].mean() if len(factor_diag) else np.nan,
            "mean_distance_weight": factor_diag["mean_distance_weight"].mean() if len(factor_diag) and "mean_distance_weight" in factor_diag else np.nan,
            "mean_time_weight": factor_diag["mean_time_weight"].mean() if len(factor_diag) and "mean_time_weight" in factor_diag else np.nan,
            "mean_return_weight": factor_diag["mean_return_weight"].mean() if len(factor_diag) and "mean_return_weight" in factor_diag else np.nan,
        }
        row.update(metrics)
        # Backward-compatible aliases expected by earlier notebooks.
        row["test_n"] = row.get("test_n", metrics.get("test_n", np.nan))
        results_rows.append(row)

    results_df = pd.DataFrame(results_rows).set_index("factor")
    return predictions_df, results_df, diagnostics_df


# ============================================================
# 3. Rolling validation grid search
# ============================================================

def rolling_random_forest_ic_grid_search_gen(
    ff6_df,
    economic_variables_final,
    factor_cols=None,
    windows=None,
    n_estimators_grid=(50,),
    max_depth_grid=(3,),
    min_samples_leaf_grid=(10, 20, 30),
    min_samples_split_grid=(40,),
    max_features_grid=(2, 3, 4),
    bootstrap_grid=(True,),
    max_samples_grid=(None,),
    oob_score_grid=(False,),
    bandwidth_percentile_grid=(20, 30),
    distance_power_grid=(2,),
    use_distance_weights_grid=(True,),
    return_weight_power_grid=(0.0,),
    return_weight_epsilon=1e-8,
    exclusion_months=36,
    equilibrium_data=None,
    equilibrium_label=None,
    objective="mse",
    objective_simplex_n=4,
    objective_partition_n=None,
    objective_weights_grid=None,
    random_state=42,
    n_jobs=-1,
    verbose=True,
    factor_recovery_file=None,
    factor_recovery_metadata=None,
):
    """
    Grid search over Random Forest parameters using rolling validation windows.

    ``exclusion_months`` is a fixed similarity-sample convention, not a grid
    hyperparameter. It is passed unchanged to every weighted RF fit.

    Backward compatibility
    ----------------------
    Existing calls with objective='mse', 'ic', 'abs_ic', or 'r2' continue to
    work. New BL-style objectives can be requested by passing a list, e.g.:

        objective=["ic_z","da_centered","dp_bl","r2_z"]
        objective_simplex_n=4

    This creates all non-negative coefficient combinations on the simplex
    using step 1/n and evaluates:

        J = a*IC_z + b*DA_centered + c*DP_BL + d*R2_z

    Parameter scan parallelization
    ------------------------------
    n_jobs controls the hyperparameter-grid parallelism in this function.
    To avoid nested parallelism, each individual RandomForestRegressor is fit
    with n_jobs=1 whenever the grid search itself runs in parallel.

    Factor-level recovery
    ---------------------
    If factor_recovery_file is supplied, a lightweight checkpoint workbook is
    written after each factor finishes. This workbook contains grid_results,
    param_summary, best_params, and metadata for the factors completed so far.

    Returns
    -------
    grid_results_df, param_summary_df, best_params_df
    """
    if factor_cols is None:
        factor_cols = list(ff6_df.columns)

    equilibrium_spec = _get_equilibrium_spec_gen(equilibrium_data, equilibrium_label)
    if equilibrium_label is None:
        equilibrium_label = equilibrium_spec.get("label")
    time_decay_period = equilibrium_spec.get("period", None)
    equilibrium_method = equilibrium_spec.get("method", None)
    equilibrium_min_periods = equilibrium_spec.get("min_periods", None)

    if windows is None:
        windows = [{
            "train_start": "1978-01-01",
            "train_end": "1995-12-31",
            "test_start": "1996-01-01",
            "test_end": "2000-12-31",
        }]

    objective_grid, objective_metric_names = _build_objective_weight_grid_gen(
        objective,
        objective_simplex_n=objective_simplex_n,
        objective_weights_grid=objective_weights_grid,
        objective_partition_n=objective_partition_n,
    )

    param_grid = list(product(
        n_estimators_grid,
        max_depth_grid,
        min_samples_leaf_grid,
        min_samples_split_grid,
        max_features_grid,
        bootstrap_grid,
        max_samples_grid,
        oob_score_grid,
        use_distance_weights_grid,
        bandwidth_percentile_grid,
        distance_power_grid,
        return_weight_power_grid,
    ))

    rf_n_jobs = 1 if n_jobs != 1 else 1
    # If user explicitly asks serial n_jobs=1, keep RF also serial for determinism.
    # If n_jobs=-1 or >1, parallelize the parameter grid and avoid nested RF parallelism.

    rows = []
    total_start = time.perf_counter()

    for factor in factor_cols:
        factor_start = time.perf_counter()
        if verbose:
            print("\n" + "=" * 80)
            print(f"FACTOR: {factor}")
            print(f"Parameter settings: {len(param_grid)} | objective lattice: {len(objective_grid)}")
            print("=" * 80)

        def run_one_param(param_tuple):
            (
                n_estimators,
                max_depth,
                min_samples_leaf,
                min_samples_split,
                max_features,
                bootstrap,
                max_samples,
                oob_score,
                use_distance_weights,
                bandwidth_percentile,
                distance_power,
                return_weight_power,
            ) = param_tuple

            if oob_score and not bootstrap:
                return []

            local_rows = []
            for w_i, window in enumerate(windows):
                preds, summary_df, diag_df = fit_random_forest_factor_models_gen(
                    ff6_df=ff6_df,
                    economic_variables_final=economic_variables_final,
                    factor_cols=[factor],
                    train_start=window["train_start"],
                    train_end=window["train_end"],
                    test_start=window["test_start"],
                    test_end=window["test_end"],
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    min_samples_split=min_samples_split,
                    max_features=max_features,
                    bootstrap=bootstrap,
                    max_samples=max_samples,
                    oob_score=oob_score,
                    use_distance_weights=use_distance_weights,
                    bandwidth_percentile=bandwidth_percentile,
                    equilibrium_data=equilibrium_data,
                    equilibrium_label=equilibrium_label,
                    distance_power=distance_power,
                    return_weight_power=return_weight_power,
                    return_weight_epsilon=return_weight_epsilon,
                    exclusion_months=exclusion_months,
                    random_state=random_state,
                    n_jobs=rf_n_jobs,
                )

                base = {
                    "factor": factor,
                    "window": w_i,
                    "train_start": window["train_start"],
                    "train_end": window["train_end"],
                    "test_start": window["test_start"],
                    "test_end": window["test_end"],
                    "model_type": "RandomForestRegressor",
                    "n_estimators": n_estimators,
                    "max_depth": max_depth,
                    "min_samples_leaf": min_samples_leaf,
                    "min_samples_split": min_samples_split,
                    "max_features": max_features,
                    "bootstrap": bootstrap,
                    "max_samples": max_samples,
                    "oob_score_enabled": oob_score,
                    "use_distance_weights": use_distance_weights,
                    "bandwidth_percentile": bandwidth_percentile,
                    "distance_power": distance_power,
                    "return_weight_power": return_weight_power,
                    "return_weight_epsilon": return_weight_epsilon,
                    "exclusion_months": exclusion_months,
                    "equilibrium_label": equilibrium_label,
                    "equilibrium_method": equilibrium_method,
                    "equilibrium_period": time_decay_period,
                    "equilibrium_min_periods": equilibrium_min_periods,
                }

                if factor in summary_df.index:
                    metrics = summary_df.loc[factor].to_dict()
                    for k, v in metrics.items():
                        if k.startswith("test_"):
                            base[k] = v
                    base["effective_n"] = metrics.get("effective_n", np.nan)
                    base["mean_weight"] = metrics.get("mean_weight", np.nan)
                    base["mean_return_weight"] = metrics.get("mean_return_weight", np.nan)
                else:
                   
                    for m in [
                        "test_n",
                        "test_mse",
                        "test_rmse",
                        "test_r2",
                        "test_ic",
                        "test_ic_z",
                        "test_abs_ic_z",
                        "test_r2_z",
                        "test_da",
                        "test_da_centered",
                        "test_dp_bl",
                        "test_mse_z",
                        "test_rmse_z",
                    ]:
                        base[m] = np.nan

                for obj_i, obj_weights in enumerate(objective_grid):
                    row = dict(base)
                    row["objective_combo_id"] = obj_i
                    row["objective_label"] = obj_weights["objective_label"]
                    for metric in objective_metric_names:
                        row[f"objective_weight_{metric}"] = obj_weights[metric]
                    row["score"] = compute_objective_score_gen(base, obj_weights, objective_metric_names, prefix="test_")
                    local_rows.append(row)

            return local_rows

        if n_jobs == 1:
            factor_rows_nested = [run_one_param(p) for p in param_grid]
        else:
            factor_rows_nested = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
                delayed(run_one_param)(p) for p in param_grid
            )

        factor_rows = [row for sub in factor_rows_nested for row in sub]
        rows.extend(factor_rows)

        if verbose:
            factor_elapsed = time.perf_counter() - factor_start
            print(f"Finished factor {factor}: {len(factor_rows)} rows in {factor_elapsed:.1f}s")
            obj_counts = pd.DataFrame(factor_rows).groupby("objective_combo_id")["score"].count() if factor_rows else pd.Series(dtype=int)
            for obj_i, obj_weights in enumerate(objective_grid):
                print(
                    f"  Objective lattice {obj_i + 1}/{len(objective_grid)} "
                    f"[{obj_weights['objective_label']}]: completed "
                    f"{int(obj_counts.get(obj_i, 0))} window/parameter scores"
                )

        # Lightweight recovery after each completed factor.
        if factor_recovery_file is not None:
            checkpoint_metadata = {
                "last_completed_factor": factor,
                "completed_factor_count": len(set([r["factor"] for r in rows])) if rows else 0,
                "objective": str(objective),
                "objective_simplex_n": objective_simplex_n,
                "equilibrium_label": equilibrium_label,
                "equilibrium_method": equilibrium_method,
                "equilibrium_period": time_decay_period,
                "exclusion_months": exclusion_months,
            }
            if factor_recovery_metadata is not None:
                checkpoint_metadata.update(factor_recovery_metadata)
            _write_grid_factor_checkpoint_gen(
                checkpoint_file=factor_recovery_file,
                grid_results_df=pd.DataFrame(rows),
                group_cols=[
                    "factor",
                    "objective_combo_id",
                    "objective_label",
                    *[f"objective_weight_{m}" for m in objective_metric_names],
                    "n_estimators",
                    "max_depth",
                    "min_samples_leaf",
                    "min_samples_split",
                    "max_features",
                    "bootstrap",
                    "max_samples",
                    "oob_score_enabled",
                    "use_distance_weights",
                    "bandwidth_percentile",
                    "distance_power",
                    "return_weight_power",
                    "return_weight_epsilon",
                    "exclusion_months",
                    "equilibrium_label",
                    "equilibrium_method",
                    "equilibrium_period",
                    "equilibrium_min_periods",
                ],
                metadata=checkpoint_metadata,
            )
            if verbose:
                print(f"  Wrote factor-level grid checkpoint: {factor_recovery_file}")

    grid_results_df = pd.DataFrame(rows)

    group_cols = [
        "factor",
        "objective_combo_id",
        "objective_label",
        *[f"objective_weight_{m}" for m in objective_metric_names],
        "n_estimators",
        "max_depth",
        "min_samples_leaf",
        "min_samples_split",
        "max_features",
        "bootstrap",
        "max_samples",
        "oob_score_enabled",
        "use_distance_weights",
        "bandwidth_percentile",
        "distance_power",
        "return_weight_power",
        "return_weight_epsilon",
        "exclusion_months",
        "equilibrium_label",
        "equilibrium_method",
        "equilibrium_period",
        "equilibrium_min_periods",
    ]

    param_summary_df = _summarize_grid_results_numeric_safe_gen(grid_results_df, group_cols)
    best_params_df = _best_params_from_param_summary_gen(param_summary_df)

    if verbose:
        total_elapsed = time.perf_counter() - total_start
        print("\n" + "=" * 80)
        print(f"Completed RF grid search in {total_elapsed:.1f}s")
        print("=" * 80)

    return grid_results_df, param_summary_df, best_params_df


# ============================================================
# 4. Fit best parameters out-of-sample
# ============================================================

def fit_best_random_forests_from_grid_gen(
    ff6_df,
    economic_variables_final,
    best_params_df,
    final_train_start="1978-01-01",
    final_train_end="2010-12-31",
    final_test_start="2011-01-01",
    final_test_end="2025-12-31",
    equilibrium_data=None,
    equilibrium_label=None,
    exclusion_months=36,
    random_state=42,
    n_jobs=-1,
):
    """
    Fit final Random Forests using factor-specific best parameters.

    The returned results include all raw and BL/equilibrium-relative metrics
    computed on the final test period. If the selected parameter row contains
    objective weights, the corresponding test objective value is also reported.
    ``exclusion_months`` is passed unchanged to the weighted RF fit.
    """
    all_preds = []
    all_results = []
    all_diag = []

    for factor, row in best_params_df.iterrows():
        preds, results, diag = fit_random_forest_factor_models_gen(
            ff6_df=ff6_df,
            economic_variables_final=economic_variables_final,
            factor_cols=[factor],
            train_start=final_train_start,
            train_end=final_train_end,
            test_start=final_test_start,
            test_end=final_test_end,
            n_estimators=int(row["n_estimators"]),
            max_depth=None if pd.isna(row["max_depth"]) else int(row["max_depth"]),
            min_samples_leaf=int(row["min_samples_leaf"]),
            min_samples_split=int(row["min_samples_split"]),
            max_features=row["max_features"],
            bootstrap=bool(row["bootstrap"]),
            max_samples=None if pd.isna(row["max_samples"]) else row["max_samples"],
            oob_score=bool(row.get("oob_score_enabled", False)),
            use_distance_weights=bool(row["use_distance_weights"]),
            bandwidth_percentile=float(row["bandwidth_percentile"]),
            distance_power=float(row["distance_power"]),
            equilibrium_data=equilibrium_data,
            equilibrium_label=equilibrium_label,
            return_weight_power=float(row.get("return_weight_power", 0.0)),
            return_weight_epsilon=float(row.get("return_weight_epsilon", 1e-8)),
            exclusion_months=exclusion_months,
            random_state=random_state,
            n_jobs=n_jobs,
        )

        # Carry selected objective metadata into the final test results.
        results = results.copy()
        obj_weight_cols = [c for c in row.index if str(c).startswith("objective_weight_")]
        metric_names = [c.replace("objective_weight_", "") for c in obj_weight_cols]
        if obj_weight_cols:
            objective_weights = {m: row[f"objective_weight_{m}"] for m in metric_names}
            for m in metric_names:
                results[f"objective_weight_{m}"] = objective_weights[m]
            results["objective_combo_id"] = row.get("objective_combo_id", np.nan)
            results["objective_label"] = row.get("objective_label", "")
            for idx in results.index:
                results.loc[idx, "test_objective"] = compute_objective_score_gen(
                    results.loc[idx].to_dict(),
                    objective_weights,
                    metric_names,
                    prefix="test_",
                )
        else:
            results["test_objective"] = np.nan

        all_preds.append(preds)
        all_results.append(results)
        all_diag.append(diag)

    predicted_df = pd.concat(all_preds, axis=1).sort_index()
    results_df = pd.concat(all_results, axis=0).sort_index()
    diag_df = pd.concat(all_diag, axis=0, ignore_index=True)

    return predicted_df, results_df, diag_df
# ============================================================
# 4. Yearly walk-forward grid search with timing logs
# ============================================================

import ast

def _normalize_recovered_factor_year_df_gen(df):
    """
    Convert recovered factor/year outputs back to the internal working format:
        index = factor
        final_test_year = column

    Handles both proper MultiIndex recovery and accidental tuple/string factor labels.
    """
    if df is None or df.empty:
        return df

    out = df.copy()

    if isinstance(out.index, pd.MultiIndex):
        out = out.reset_index()
    elif not isinstance(out.index, pd.RangeIndex):
        out = out.reset_index()

    if "index" in out.columns and "factor" not in out.columns:
        out = out.rename(columns={"index": "factor"})

    if "level_0" in out.columns and "factor" not in out.columns:
        out = out.rename(columns={"level_0": "factor"})

    if "level_1" in out.columns and "final_test_year" not in out.columns:
        out = out.rename(columns={"level_1": "final_test_year"})

    def parse_factor_year(x):
        if isinstance(x, tuple) and len(x) == 2:
            return x[0], x[1]

        if isinstance(x, str) and x.startswith("("):
            try:
                v = ast.literal_eval(x)
                if isinstance(v, tuple) and len(v) == 2:
                    return v[0], v[1]
            except Exception:
                pass

        return x, np.nan

    if "factor" in out.columns and "final_test_year" in out.columns:
        mask = out["final_test_year"].isna()
        if mask.any():
            parsed = out.loc[mask, "factor"].map(parse_factor_year)
            out.loc[mask, "factor"] = parsed.map(lambda x: x[0])
            out.loc[mask, "final_test_year"] = parsed.map(lambda x: x[1])

    return out.set_index("factor")



def yearly_walk_forward_random_forest_grid_search_timed_recoverable_gen(
    ff6_target_df,
    economic_variables_final,
    first_validation_year=1997,
    last_validation_year=None,
    validation_window_years=1,
    train_start="1978-01-01",
    factor_cols=None,
    grid_kwargs=None,
    equilibrium_data=None,
    equilibrium_label=None,
    exclusion_months=36,
    recovery=False,
    recovery_file=None,
    recovery_metadata=None,
    save_recovery_after_each_factor=True,
    recovery_dataset_dir=None,
    write_factor_excel_checkpoints=True,
    write_compact_excel_during_run=False,
    write_compact_excel_at_end=True,
    parquet_compression="snappy",
):
    """
    Yearly walk-forward Random Forest estimation with incremental recovery.

    ``exclusion_months`` is applied consistently in both validation-grid fits
    and final test fits whenever similarity weighting is enabled.

    Recovery architecture
    ---------------------
    After each factor completes validation and final test fitting, the function
    writes independent Parquet files for predictions, results, diagnostics,
    grid results, parameter summaries, best parameters, and timing. Previous
    factor/year files are not rewritten.

    A small Excel review workbook may also be written for each factor. It
    contains predictions, final results, parameter summary, best parameters,
    timing, and metadata, but excludes the large grid-results and diagnostics
    tables.

    The cumulative Excel workbook specified by ``recovery_file`` is not
    rewritten after every factor by default. A compact version excluding grid
    results and diagnostics is written once at the end of the run. Set
    ``write_compact_excel_during_run=True`` only when cumulative Excel snapshots
    are specifically required.

    Parquet dependency
    ------------------
    Incremental recovery requires ``pyarrow`` or ``fastparquet``. The function
    checks for an engine only when recovery is enabled.

    Backward compatibility
    ----------------------
    If no partitioned dataset exists but a legacy recovery workbook exists,
    the old workbook is loaded once through ``read_walkforward_recovery_workbook``.
    Subsequent checkpoints use the new partitioned format.
    """
    target = _month_end_index(ff6_target_df)
    factor_cols = list(target.columns) if factor_cols is None else list(factor_cols)

    if last_validation_year is None:
        last_validation_year = target.index.max().year - validation_window_years
    grid_kwargs = {} if grid_kwargs is None else grid_kwargs

    equilibrium_spec = _get_equilibrium_spec_gen(equilibrium_data, equilibrium_label)
    if equilibrium_label is None:
        equilibrium_label = equilibrium_spec.get("label")
    equilibrium_period = equilibrium_spec.get("period", None)
    equilibrium_method = equilibrium_spec.get("method", None)

    if recovery_dataset_dir is None and recovery_file is not None:
        base, _ = os.path.splitext(recovery_file)
        recovery_dataset_dir = base + "_dataset"
    if recovery_dataset_dir is None:
        recovery_dataset_dir = "rf_recovery_dataset"

    factor_checkpoint_dir = os.path.join(recovery_dataset_dir, "excel_checkpoints")
    if recovery:
        _require_parquet_engine_gen()
        os.makedirs(recovery_dataset_dir, exist_ok=True)

    all_predictions, all_results, all_diag = [], [], []
    all_grid_results, all_param_summary, all_best_params = [], [], []
    timing_rows = []

    def _combine_predictions(frames):
        valid = [x for x in frames if x is not None and not x.empty]
        if not valid:
            return pd.DataFrame()
        return pd.concat(valid, axis=0, sort=False).sort_index().groupby(level=0).first()

    def _combine_results(frames):
        valid = [x for x in frames if x is not None and not x.empty]
        if not valid:
            return pd.DataFrame()
        out = pd.concat(valid, axis=0, sort=False)
        if isinstance(out.index, pd.MultiIndex) and list(out.index.names)[:2] == ["factor", "final_test_year"]:
            return out[~out.index.duplicated(keep="last")].sort_index()
        return (
            out.reset_index().rename(columns={"index": "factor"})
            .drop_duplicates(subset=["factor", "final_test_year"], keep="last")
            .sort_values(["factor", "final_test_year"])
            .set_index(["factor", "final_test_year"])
        )

    def _combine_best_params(frames):
        return _combine_results(frames)

    def _current_cumulative_outputs():
        predictions = _combine_predictions(all_predictions)
        results = _combine_results(all_results)
        diagnostics = pd.concat([x for x in all_diag if x is not None and not x.empty], ignore_index=True) if all_diag else pd.DataFrame()
        grid_results = pd.concat([x for x in all_grid_results if x is not None and not x.empty], ignore_index=True) if all_grid_results else pd.DataFrame()
        param_summary = pd.concat([x for x in all_param_summary if x is not None and not x.empty], ignore_index=True) if all_param_summary else pd.DataFrame()
        best_params = _combine_best_params(all_best_params)
        timing = pd.DataFrame(timing_rows)
        return predictions, results, diagnostics, grid_results, param_summary, best_params, timing

    completed_pairs = set()
    start_validation_year = first_validation_year

    # Prefer partitioned recovery. Fall back to the old workbook only when the
    # new dataset has not yet been created.
    if recovery and os.path.isdir(recovery_dataset_dir) and any(Path(recovery_dataset_dir).rglob("*.parquet")):
        print(f"Loading partitioned recovery dataset: {recovery_dataset_dir}")
        recovered = _load_partitioned_recovery_gen(recovery_dataset_dir)
        all_predictions.append(recovered["predictions"])
        all_results.append(recovered["results"])
        all_diag.append(recovered["diagnostics"])
        all_grid_results.append(recovered["grid_results"])
        all_param_summary.append(recovered["param_summary"])
        all_best_params.append(recovered["best_params"])
        if not recovered["timing"].empty:
            timing_rows.extend(recovered["timing"].reset_index(drop=True).to_dict("records"))
    elif recovery and recovery_file is not None and os.path.exists(recovery_file):
        print(f"Loading legacy recovery workbook once: {recovery_file}")
        recovered_tuple = read_walkforward_recovery_workbook(recovery_file)
        recovered_predictions, recovered_results, recovered_diag, recovered_grid_results, recovered_param_summary, recovered_best_params, recovered_timing, _ = recovered_tuple
        recovered_results = _normalize_recovered_factor_year_df_gen(recovered_results)
        recovered_best_params = _normalize_recovered_factor_year_df_gen(recovered_best_params)
        all_predictions.append(recovered_predictions)
        all_results.append(recovered_results)
        all_diag.append(recovered_diag)
        all_grid_results.append(recovered_grid_results)
        all_param_summary.append(recovered_param_summary)
        all_best_params.append(recovered_best_params)
        if recovered_timing is not None and not recovered_timing.empty:
            timing_rows.extend(recovered_timing.to_dict("records"))

    recovered_results_cum = _combine_results(all_results)
    if recovered_results_cum is not None and not recovered_results_cum.empty:
        tmp = recovered_results_cum.reset_index()
        for _, row in tmp[["factor", "final_test_year"]].dropna().iterrows():
            completed_pairs.add((str(row["factor"]), int(row["final_test_year"])))

    for y in range(first_validation_year, last_validation_year + 1):
        final_y = y + validation_window_years
        done = {f for f, fy in completed_pairs if fy == final_y}
        if set(map(str, factor_cols)).issubset(done):
            start_validation_year = y + 1
        else:
            start_validation_year = y
            break

    if completed_pairs:
        print(f"Recovered {len(completed_pairs)} factor/test-year units; resuming at validation year {start_validation_year}.")

    total_start = time.perf_counter()

    for validation_year in range(start_validation_year, last_validation_year + 1):
        year_start = time.perf_counter()
        validation_end_year = validation_year + validation_window_years - 1
        final_test_year = validation_end_year + 1
        print("\n" + "=" * 100)
        print(f"VALIDATION YEAR: {validation_year} | FINAL TEST YEAR: {final_test_year}")
        print("=" * 100)

        windows = [{
            "train_start": train_start,
            "train_end": f"{validation_year - 1}-12-31",
            "test_start": f"{validation_year}-01-01",
            "test_end": f"{validation_end_year}-12-31",
        }]

        for factor in factor_cols:
            pair_key = (str(factor), int(final_test_year))
            if pair_key in completed_pairs:
                print(f"Skipping {factor}, final test year {final_test_year}: already recovered.")
                continue

            factor_start = time.perf_counter()
            print("\n" + "-" * 100)
            print(f"FACTOR {factor} | VALIDATION YEAR {validation_year} | FINAL TEST YEAR {final_test_year}")
            print("-" * 100)

            grid_checkpoint_file = None
            if recovery and write_factor_excel_checkpoints:
                grid_checkpoint_file = os.path.join(
                    factor_checkpoint_dir,
                    f"validation_{validation_year}",
                    f"{_safe_path_component_gen(factor)}_grid_summary.xlsx",
                )

            grid_start = time.perf_counter()
            grid_results_df, param_summary_df, best_params_df = rolling_random_forest_ic_grid_search_gen(
                ff6_df=target,
                economic_variables_final=economic_variables_final,
                factor_cols=[factor],
                windows=windows,
                equilibrium_data=equilibrium_data,
                equilibrium_label=equilibrium_label,
                exclusion_months=exclusion_months,
                factor_recovery_file=grid_checkpoint_file,
                factor_recovery_metadata={
                    "validation_year": validation_year,
                    "validation_end_year": validation_end_year,
                    "final_test_year": final_test_year,
                    "train_start": train_start,
                    "factor": factor,
                    "exclusion_months": exclusion_months,
                },
                **grid_kwargs,
            )
            grid_elapsed = time.perf_counter() - grid_start

            fit_start = time.perf_counter()
            predicted_df, results_df, diag_df = fit_best_random_forests_from_grid_gen(
                ff6_df=target,
                economic_variables_final=economic_variables_final,
                best_params_df=best_params_df,
                final_train_start=train_start,
                final_train_end=f"{validation_end_year}-12-31",
                final_test_start=f"{final_test_year}-01-01",
                final_test_end=f"{final_test_year}-12-31",
                equilibrium_data=equilibrium_data,
                equilibrium_label=equilibrium_label,
                exclusion_months=exclusion_months,
                random_state=grid_kwargs.get("random_state", 42),
                n_jobs=grid_kwargs.get("n_jobs", -1),
            )
            fit_elapsed = time.perf_counter() - fit_start

            results_df = results_df.copy()
            results_df["validation_year"] = validation_year
            results_df["final_test_year"] = final_test_year
            results_df["final_test_end"] = pd.Timestamp(f"{final_test_year}-12-31")
            diag_df = diag_df.assign(validation_year=validation_year, final_test_year=final_test_year)
            grid_results_df = grid_results_df.assign(validation_year=validation_year, final_test_year=final_test_year)
            param_summary_df = param_summary_df.assign(validation_year=validation_year, final_test_year=final_test_year)
            best_params_df = best_params_df.assign(validation_year=validation_year, final_test_year=final_test_year)

            validation_cols = {"avg_score": "validation_score", "n_windows": "validation_n_windows"}
            for col in best_params_df.columns:
                if str(col).startswith("avg_") and col not in validation_cols:
                    validation_cols[col] = "validation_" + str(col).replace("avg_", "")
            available = [c for c in validation_cols if c in best_params_df.columns]
            results_df = results_df.join(best_params_df[available].rename(columns={c: validation_cols[c] for c in available}), how="left")

            factor_elapsed = time.perf_counter() - factor_start
            timing_factor = pd.DataFrame([{
                "validation_year": validation_year,
                "final_test_year": final_test_year,
                "factor": factor,
                "grid_elapsed_sec": grid_elapsed,
                "fit_elapsed_sec": fit_elapsed,
                "factor_elapsed_sec": factor_elapsed,
            }])
            timing_rows.extend(timing_factor.to_dict("records"))

            all_predictions.append(predicted_df)
            all_results.append(results_df)
            all_diag.append(diag_df)
            all_grid_results.append(grid_results_df)
            all_param_summary.append(param_summary_df)
            all_best_params.append(best_params_df)
            completed_pairs.add(pair_key)

            metadata = {
                "model_type": "RandomForestRegressor",
                "first_validation_year": first_validation_year,
                "last_validation_year": last_validation_year,
                "train_start": train_start,
                "equilibrium_label": equilibrium_label,
                "equilibrium_method": equilibrium_method,
                "equilibrium_period": equilibrium_period,
                "exclusion_months": exclusion_months,
            }
            if recovery_metadata:
                metadata.update(recovery_metadata)

            if recovery and save_recovery_after_each_factor:
                _write_factor_parquet_recovery_gen(
                    recovery_dataset_dir=recovery_dataset_dir,
                    validation_year=validation_year,
                    final_test_year=final_test_year,
                    factor=factor,
                    predictions_df=predicted_df,
                    results_df=results_df,
                    diag_df=diag_df,
                    grid_results_df=grid_results_df,
                    param_summary_df=param_summary_df,
                    best_params_df=best_params_df,
                    timing_df=timing_factor,
                    metadata=metadata,
                    compression=parquet_compression,
                )
                print(f"Saved incremental Parquet recovery for {factor}, test year {final_test_year}.")

            if recovery and write_factor_excel_checkpoints:
                factor_review_file = os.path.join(
                    factor_checkpoint_dir,
                    f"validation_{validation_year}",
                    f"{_safe_path_component_gen(factor)}_completed.xlsx",
                )
                _write_factor_review_workbook_gen(
                    factor_review_file,
                    predicted_df,
                    results_df,
                    param_summary_df,
                    best_params_df,
                    timing_factor,
                    metadata={**metadata, "validation_year": validation_year, "final_test_year": final_test_year, "factor": factor},
                )

            if recovery and write_compact_excel_during_run and recovery_file is not None:
                cum = _current_cumulative_outputs()
                _write_compact_recovery_workbook_gen(
                    recovery_file, cum[0], cum[1], cum[4], cum[5], cum[6], metadata,
                )

            print(f"Completed {factor} in {factor_elapsed:.1f}s (grid {grid_elapsed:.1f}s, fit {fit_elapsed:.1f}s)")

        print(f"Completed validation year {validation_year} in {time.perf_counter() - year_start:.1f}s")

    total_elapsed = time.perf_counter() - total_start
    predictions_df, results_df, diag_df, grid_results_df, param_summary_df, best_params_df, timing_df = _current_cumulative_outputs()
    timing_df["total_elapsed_sec_this_session"] = total_elapsed

    if recovery and write_compact_excel_at_end and recovery_file is not None:
        final_metadata = {
            "model_type": "RandomForestRegressor",
            "first_validation_year": first_validation_year,
            "last_validation_year": last_validation_year,
            "train_start": train_start,
            "equilibrium_label": equilibrium_label,
            "equilibrium_method": equilibrium_method,
            "equilibrium_period": equilibrium_period,
            "exclusion_months": exclusion_months,
            "recovery_dataset_dir": recovery_dataset_dir,
            "grid_results_storage": "Parquet only",
            "diagnostics_storage": "Parquet only",
        }
        if recovery_metadata:
            final_metadata.update(recovery_metadata)
        _write_compact_recovery_workbook_gen(
            recovery_file,
            predictions_df,
            results_df,
            param_summary_df,
            best_params_df,
            timing_df,
            final_metadata,
        )

    print("\n" + "=" * 100)
    print(f"TOTAL ELAPSED TIME THIS SESSION: {total_elapsed:.1f}s")
    print("=" * 100)
    return predictions_df, results_df, diag_df, grid_results_df, param_summary_df, best_params_df, timing_df


# ============================================================
# 5. Wrapper over multiple half-lives
# ============================================================

def run_random_forest_walkforward_for_half_lives_gen(
    ff6_df_rel,
    economic_variables_final,
    equilibrium_data,
    equilibrium_labels=None,
    first_validation_year=1997,
    last_validation_year=None,
    validation_window_years=1,
    train_start="1978-01-01",
    factor_cols=None,
    grid_kwargs=None,
    exclusion_months=36,
    recovery=False,
    recovery_dir="rf_recovery_gen",
):
    """
    Run yearly walk-forward Random Forest grid search for multiple precomputed
    equilibrium/covariance specifications.

    Generalized equilibrium architecture
    ------------------------------------
    This function retains the structure of the original half-life wrapper, but
    it no longer constructs equilibrium statistics internally and does not take
    ``half_lives`` or ``equilibrium_method`` arguments.  Instead it iterates
    over labels in ``equilibrium_data`` returned by
    :func:`build_equilibrium_covariance_gen`.

    For each specification, the prediction target remains the raw one-month-
    ahead factor return:

        X_t -> r_{t+1}

    The specification's stored ``period`` preserves the original REGIMES
    linkage to sample time decay:

        period = None
            No exponential time-decay weight.

        period = H
            Training observations receive time weight

                2^(-Delta_t / H).

    The precomputed Pi_t and Sigma_t are otherwise independent of the RF code.
    For example, ``AUTO_120`` can contain EWMA equilibrium/covariance while
    ``CAPM_120`` can contain rolling-beta CAPM equilibrium and rolling
    covariance; all downstream RF logic sees only the selected stored objects.

    Parameters
    ----------
    equilibrium_data : dict
        Output of :func:`build_equilibrium_covariance_gen`, or a merged dict
        containing specifications from multiple calls.

    equilibrium_labels : sequence or None
        Labels to run.  None runs every key in equilibrium_data, preserving
        dictionary insertion order.

    exclusion_months : int, default 36
        Recent months excluded from similarity-weighted RF training.

    Returns
    -------
    results_by_equilibrium : dict
        Dictionary keyed by equilibrium label.  Each entry contains target_df,
        predictions, results, diagnostics, grid_results, param_summary,
        best_params, and timing.

    combined_results_df : DataFrame
        Summary results across all equilibrium specifications.

    combined_predictions_df : DataFrame
        Predictions with MultiIndex columns ``(equilibrium_label, factor)``.
    """
    if equilibrium_labels is None:
        equilibrium_labels = list(equilibrium_data.keys())
    else:
        equilibrium_labels = list(equilibrium_labels)

    if not equilibrium_labels:
        raise ValueError("equilibrium_labels must contain at least one label.")

    results_by_equilibrium = {}
    combined_results = []
    combined_predictions = []
    grand_start = time.perf_counter()

    for label in equilibrium_labels:
        spec = _get_equilibrium_spec_gen(equilibrium_data, label)
        period = spec.get("period", None)
        method = spec.get("method", None)

        recovery_file = os.path.join(recovery_dir, f"{_safe_path_component_gen(label)}.xlsx")

        print("\n" + "#" * 100)
        print(f"STARTING RF EQUILIBRIUM CASE: {label}")
        print("#" * 100)

        case_start = time.perf_counter()
        target_df = _month_end_index(ff6_df_rel)

        (
            predictions_df,
            results_df,
            diag_df,
            grid_results_df,
            param_summary_df,
            best_params_df,
            timing_df,
        ) = yearly_walk_forward_random_forest_grid_search_timed_recoverable_gen(
            ff6_target_df=target_df,
            economic_variables_final=economic_variables_final,
            first_validation_year=first_validation_year,
            last_validation_year=last_validation_year,
            validation_window_years=validation_window_years,
            train_start=train_start,
            factor_cols=factor_cols,
            grid_kwargs=grid_kwargs,
            equilibrium_data=equilibrium_data,
            equilibrium_label=label,
            exclusion_months=exclusion_months,
            recovery=recovery,
            recovery_file=recovery_file,
            recovery_metadata={
                "equilibrium_label": label,
                "equilibrium_method": method,
                "equilibrium_period": period,
                "equilibrium_min_periods": spec.get("min_periods", None),
                "exclusion_months": exclusion_months,
            },
        )

        case_elapsed = time.perf_counter() - case_start

        results_df_labeled = results_df.copy()
        results_df_labeled["train_start"] = train_start
        results_df_labeled["first_validation_year"] = first_validation_year
        results_df_labeled["equilibrium_label"] = label
        results_df_labeled["equilibrium_method"] = method
        results_df_labeled["equilibrium_period"] = period
        results_df_labeled["exclusion_months"] = exclusion_months

        predictions_labeled = predictions_df.copy()
        predictions_labeled.columns = pd.MultiIndex.from_product(
            [[label], predictions_labeled.columns],
            names=["equilibrium_label", "factor"],
        )

        combined_results.append(results_df_labeled)
        combined_predictions.append(predictions_labeled)

        results_by_equilibrium[label] = {
            "equilibrium_label": label,
            "equilibrium_method": method,
            "equilibrium_period": period,
            "exclusion_months": exclusion_months,
            "equilibrium_spec": spec,
            "target_df": target_df,
            "predictions": predictions_df,
            "results": results_df_labeled,
            "diagnostics": diag_df,
            "grid_results": grid_results_df,
            "param_summary": param_summary_df,
            "best_params": best_params_df,
            "timing": timing_df,
        }

        print(f"Completed RF equilibrium case {label} in {case_elapsed:.1f}s")

    combined_results_df = pd.concat(combined_results).sort_index()
    combined_predictions_df = pd.concat(combined_predictions, axis=1).sort_index()

    grand_elapsed = time.perf_counter() - grand_start
    print("\n" + "#" * 100)
    print(f"ALL RF EQUILIBRIUM CASES COMPLETE. TOTAL ELAPSED: {grand_elapsed:.1f}s")
    print("#" * 100)

    return results_by_equilibrium, combined_results_df, combined_predictions_df


# ============================================================
# 6. Parallel equilibrium-specification version
# ============================================================

from joblib import Parallel, delayed
import copy
import os
import time
import pandas as pd


def _run_one_half_life_case_gen(
    equilibrium_label,
    equilibrium_data,
    ff6_df_rel,
    economic_variables_final,
    first_validation_year,
    last_validation_year,
    validation_window_years,
    train_start,
    factor_cols,
    grid_kwargs,
    exclusion_months,
    recovery,
    recovery_dir,
):
    """Worker for one precomputed equilibrium specification."""
    spec = _get_equilibrium_spec_gen(equilibrium_data, equilibrium_label)
    period = spec.get("period", None)
    method = spec.get("method", None)

    recovery_file = os.path.join(
        recovery_dir,
        f"{_safe_path_component_gen(equilibrium_label)}.xlsx",
    )
    target_df = _month_end_index(ff6_df_rel)

    (
        predictions_df,
        results_df,
        diag_df,
        grid_results_df,
        param_summary_df,
        best_params_df,
        timing_df,
    ) = yearly_walk_forward_random_forest_grid_search_timed_recoverable_gen(
        ff6_target_df=target_df,
        economic_variables_final=economic_variables_final,
        first_validation_year=first_validation_year,
        last_validation_year=last_validation_year,
        validation_window_years=validation_window_years,
        train_start=train_start,
        factor_cols=factor_cols,
        grid_kwargs=grid_kwargs,
        equilibrium_data=equilibrium_data,
        equilibrium_label=equilibrium_label,
        exclusion_months=exclusion_months,
        recovery=recovery,
        recovery_file=recovery_file,
        recovery_metadata={
            "equilibrium_label": equilibrium_label,
            "equilibrium_method": method,
            "equilibrium_period": period,
            "equilibrium_min_periods": spec.get("min_periods", None),
            "exclusion_months": exclusion_months,
        },
    )

    results_df_labeled = results_df.copy()
    results_df_labeled["train_start"] = train_start
    results_df_labeled["first_validation_year"] = first_validation_year
    results_df_labeled["equilibrium_label"] = equilibrium_label
    results_df_labeled["equilibrium_method"] = method
    results_df_labeled["equilibrium_period"] = period
    results_df_labeled["exclusion_months"] = exclusion_months

    predictions_labeled = predictions_df.copy()
    predictions_labeled.columns = pd.MultiIndex.from_product(
        [[equilibrium_label], predictions_labeled.columns],
        names=["equilibrium_label", "factor"],
    )

    return equilibrium_label, {
        "equilibrium_label": equilibrium_label,
        "equilibrium_method": method,
        "equilibrium_period": period,
        "exclusion_months": exclusion_months,
        "equilibrium_spec": spec,
        "target_df": target_df,
        "predictions": predictions_df,
        "results": results_df_labeled,
        "diagnostics": diag_df,
        "grid_results": grid_results_df,
        "param_summary": param_summary_df,
        "best_params": best_params_df,
        "timing": timing_df,
        "predictions_labeled": predictions_labeled,
    }


def run_random_forest_walkforward_for_half_lives_parallel_gen(
    ff6_df_rel,
    economic_variables_final,
    equilibrium_data,
    equilibrium_labels=None,
    first_validation_year=1997,
    last_validation_year=None,
    validation_window_years=1,
    train_start="1978-01-01",
    factor_cols=None,
    grid_kwargs=None,
    exclusion_months=36,
    recovery=False,
    recovery_dir="rf_recovery_gen",
    n_half_life_jobs=2,
):
    """
    Parallel generalized wrapper, parallelized across equilibrium labels.

    ``n_half_life_jobs`` retains its historical parameter name so notebook
    calling patterns remain familiar; in this generalized module the parallel
    unit is an equilibrium specification rather than a raw half-life value.

    ``exclusion_months`` defaults to 36 and is propagated unchanged through
    validation and final similarity-weighted RF fits.
    """
    if equilibrium_labels is None:
        equilibrium_labels = list(equilibrium_data.keys())
    else:
        equilibrium_labels = list(equilibrium_labels)

    grid_kwargs_local = copy.deepcopy(grid_kwargs or {})

    # Equilibrium construction is external in this module.  Reject/remove old
    # internal equilibrium controls if they were carried over from a notebook.
    for obsolete in ("equilibrium_method", "equilibrium_min_periods", "half_life"):
        grid_kwargs_local.pop(obsolete, None)

    if n_half_life_jobs != 1 and len(equilibrium_labels) > 1:
        grid_kwargs_local["n_jobs"] = 1

    out = Parallel(n_jobs=n_half_life_jobs, backend="loky")(
        delayed(_run_one_half_life_case_gen)(
            label,
            equilibrium_data,
            ff6_df_rel,
            economic_variables_final,
            first_validation_year,
            last_validation_year,
            validation_window_years,
            train_start,
            factor_cols,
            grid_kwargs_local,
            exclusion_months,
            recovery,
            recovery_dir,
        )
        for label in equilibrium_labels
    )

    results_by_equilibrium = {label: obj for label, obj in out}

    combined_results_df = pd.concat(
        [obj["results"] for _, obj in out]
    ).sort_index()

    combined_predictions_df = pd.concat(
        [obj["predictions_labeled"] for _, obj in out],
        axis=1,
    ).sort_index()

    return results_by_equilibrium, combined_results_df, combined_predictions_df


# ============================================================
# 6.Monthly refit of trained models
# ============================================================


import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score


# Serial version

def refit_monthly_from_best_params_gen(
    best_model_params_df,
    ff6_df_rel,
    economic_variables_final,
    equilibrium_data,
    train_start="1978-01-01",
    factor_cols=None,
    year_col="final_test_year",
    equilibrium_label_col="equilibrium_label",
    exclusion_months=36,
    random_state=42,
    n_jobs=-1,
):
    """
    Refit the selected Random Forest model month-by-month using fixed
    hyperparameters selected by the yearly walk-forward grid search.

    Generalized equilibrium input
    -----------------------------
    The equilibrium method and estimation period are not recomputed here.
    Each selected row identifies an ``equilibrium_label`` whose Pi_t, Sigma_t,
    sigma_t, method, and period are retrieved from ``equilibrium_data``.

    For each final test year Y, equilibrium label, and factor:

        1. Use the best hyperparameters already selected for that
           factor / year / equilibrium case.
        2. Predict January of year Y using information available up to
           December of Y-1.
        3. Then include January once it has passed.
        4. Continue month by month through December.

    Timing convention
    -----------------
    The model uses X_t -> r_{t+1}. Therefore, to predict return month M,
    the predictor month is M-1 and the training sample only includes return
    observations known through month M-1. When similarity weighting is enabled,
    the most recent ``exclusion_months`` before each predictor month are also
    excluded from the RF training sample.

    Returns
    -------
    combined_predictions_df : DataFrame
        Monthly predictions with index = predicted return month and columns
        = MultiIndex(equilibrium_label, factor).

    combined_results_df : DataFrame
        One row per factor / final_test_year / equilibrium_label. Includes all
        raw and BL/equilibrium-relative test metrics, selected objective
        weights, and test_objective when applicable.
    """
    params = best_model_params_df.copy()

    if isinstance(params.index, pd.MultiIndex):
        params = params.reset_index()
    else:
        params = params.reset_index().rename(columns={"index": "factor"})

    if equilibrium_label_col != "equilibrium_label":
        params = params.rename(columns={equilibrium_label_col: "equilibrium_label"})
        equilibrium_label_col = "equilibrium_label"

    if equilibrium_label_col not in params.columns:
        raise KeyError("best_model_params_df must contain an equilibrium_label column.")

    if factor_cols is not None:
        params = params[params["factor"].isin(factor_cols)].copy()

    ff6 = _month_end_index(ff6_df_rel)
    econ = _month_end_index(economic_variables_final)

    all_predictions = []
    result_rows = []

    labels = list(pd.unique(params[equilibrium_label_col].dropna()))

    for label in labels:
        spec = _get_equilibrium_spec_gen(equilibrium_data, label)
        params_label = params[params[equilibrium_label_col] == label].copy()
        label_predictions = []

        for _, row in params_label.iterrows():
            factor = row["factor"]
            final_test_year = int(row[year_col])
            return_weight_power = float(row.get("return_weight_power", 0.0))
            return_weight_epsilon = float(row.get("return_weight_epsilon", 1e-8))

            monthly_preds = []

            for month in range(1, 13):
                target_month = (
                    pd.Timestamp(final_test_year, month, 1)
                    .to_period("M")
                    .to_timestamp("M")
                )

                predictor_month = target_month - pd.offsets.MonthEnd(1)
                train_end = predictor_month - pd.offsets.MonthEnd(1)

                preds, _, _ = fit_random_forest_factor_models_gen(
                    ff6_df=ff6,
                    economic_variables_final=econ,
                    factor_cols=[factor],
                    train_start=train_start,
                    train_end=train_end,
                    test_start=predictor_month,
                    test_end=predictor_month,
                    n_estimators=int(row["n_estimators"]),
                    max_depth=None if pd.isna(row["max_depth"]) else int(row["max_depth"]),
                    min_samples_leaf=int(row["min_samples_leaf"]),
                    min_samples_split=int(row["min_samples_split"]),
                    max_features=row["max_features"],
                    bootstrap=bool(row["bootstrap"]),
                    max_samples=None if pd.isna(row["max_samples"]) else row["max_samples"],
                    oob_score=bool(row.get("oob_score_enabled", False)),
                    use_distance_weights=bool(row["use_distance_weights"]),
                    bandwidth_percentile=float(row["bandwidth_percentile"]),
                    distance_power=float(row["distance_power"]),
                    equilibrium_data=equilibrium_data,
                    equilibrium_label=label,
                    return_weight_power=return_weight_power,
                    return_weight_epsilon=return_weight_epsilon,
                    exclusion_months=exclusion_months,
                    random_state=random_state,
                    n_jobs=n_jobs,
                )

                monthly_preds.append(preds)

            factor_pred = pd.concat(monthly_preds).sort_index()
            label_predictions.append(factor_pred)

            y_pred = factor_pred[factor].dropna()
            y_real = ff6[factor].copy()

            pi_df, sigma_df = compute_equilibrium_stats_gen(
                equilibrium_data=equilibrium_data,
                equilibrium_label=label,
                factor_cols=[factor],
            )
            metrics = compute_rf_forecast_metrics_gen(
                y_pred,
                y_real,
                pi=pi_df[factor],
                sigma=sigma_df[factor],
                prefix="test_",
            )

            result = {
                "factor": factor,
                "final_test_year": final_test_year,
                "model_type": row.get("model_type", "RandomForestRegressor"),
                "n_estimators": int(row["n_estimators"]),
                "max_depth": None if pd.isna(row["max_depth"]) else int(row["max_depth"]),
                "min_samples_leaf": int(row["min_samples_leaf"]),
                "min_samples_split": int(row["min_samples_split"]),
                "max_features": row["max_features"],
                "bootstrap": bool(row["bootstrap"]),
                "max_samples": None if pd.isna(row["max_samples"]) else row["max_samples"],
                "oob_score_enabled": bool(row.get("oob_score_enabled", False)),
                "use_distance_weights": bool(row["use_distance_weights"]),
                "bandwidth_percentile": float(row["bandwidth_percentile"]),
                "distance_power": float(row["distance_power"]),
                "return_weight_power": return_weight_power,
                "return_weight_epsilon": return_weight_epsilon,
                "exclusion_months": exclusion_months,
                "equilibrium_label": label,
                "equilibrium_method": spec.get("method"),
                "equilibrium_period": spec.get("period"),
                "equilibrium_min_periods": spec.get("min_periods"),
            }
            result.update(metrics)

            obj_weight_cols = [c for c in row.index if str(c).startswith("objective_weight_")]
            metric_names = [c.replace("objective_weight_", "") for c in obj_weight_cols]
            if obj_weight_cols:
                objective_weights = {m: row[f"objective_weight_{m}"] for m in metric_names}
                for m in metric_names:
                    result[f"objective_weight_{m}"] = objective_weights[m]
                result["objective_combo_id"] = row.get("objective_combo_id", np.nan)
                result["objective_label"] = row.get("objective_label", "")
                result["test_objective"] = compute_objective_score_gen(
                    result,
                    objective_weights,
                    metric_names,
                    prefix="test_",
                )
            else:
                result["test_objective"] = np.nan

            result_rows.append(result)

        label_pred_df = (
            pd.concat(label_predictions, axis=0)
            .sort_index()
            .groupby(level=0)
            .first()
        )
        label_pred_df.columns = pd.MultiIndex.from_product(
            [[label], label_pred_df.columns],
            names=["equilibrium_label", "factor"],
        )

        all_predictions.append(label_pred_df)

    combined_predictions_df = pd.concat(all_predictions, axis=1).sort_index()

    combined_results_df = (
        pd.DataFrame(result_rows)
        .sort_values(["factor", "final_test_year", "equilibrium_label"])
        .set_index(["factor", "final_test_year"])
    )

    return combined_predictions_df, combined_results_df


# Parallel version

from joblib import Parallel, delayed
import copy


def _refit_one_half_life_label_monthly_gen(
    label,
    params,
    ff6,
    econ,
    equilibrium_data,
    train_start,
    factor_cols,
    year_col,
    exclusion_months,
    random_state,
    n_jobs,
    verbose=True,
):
    """
    Worker for :func:`refit_monthly_from_best_params_parallel_gen`.

    The historical function name is retained with ``_gen`` for structural
    continuity, but ``label`` now denotes a precomputed equilibrium label.
    """
    spec = _get_equilibrium_spec_gen(equilibrium_data, label)
    params_label = params[params["equilibrium_label"] == label].copy()

    if factor_cols is not None:
        params_label = params_label[params_label["factor"].isin(factor_cols)].copy()

    label_predictions = []
    result_rows = []
    years = sorted(params_label[year_col].dropna().astype(int).unique())

    for final_test_year in years:
        params_year = params_label[params_label[year_col].astype(int) == final_test_year]

        for _, row in params_year.iterrows():
            factor = row["factor"]
            return_weight_power = float(row.get("return_weight_power", 0.0))
            return_weight_epsilon = float(row.get("return_weight_epsilon", 1e-8))
            monthly_preds = []

            for month in range(1, 13):
                target_month = (
                    pd.Timestamp(final_test_year, month, 1)
                    .to_period("M")
                    .to_timestamp("M")
                )
                predictor_month = target_month - pd.offsets.MonthEnd(1)
                train_end = predictor_month - pd.offsets.MonthEnd(1)

                preds, _, _ = fit_random_forest_factor_models_gen(
                    ff6_df=ff6,
                    economic_variables_final=econ,
                    factor_cols=[factor],
                    train_start=train_start,
                    train_end=train_end,
                    test_start=predictor_month,
                    test_end=predictor_month,
                    n_estimators=int(row["n_estimators"]),
                    max_depth=None if pd.isna(row["max_depth"]) else int(row["max_depth"]),
                    min_samples_leaf=int(row["min_samples_leaf"]),
                    min_samples_split=int(row["min_samples_split"]),
                    max_features=row["max_features"],
                    bootstrap=bool(row["bootstrap"]),
                    max_samples=None if pd.isna(row["max_samples"]) else row["max_samples"],
                    oob_score=bool(row.get("oob_score_enabled", False)),
                    use_distance_weights=bool(row["use_distance_weights"]),
                    bandwidth_percentile=float(row["bandwidth_percentile"]),
                    distance_power=float(row["distance_power"]),
                    equilibrium_data=equilibrium_data,
                    equilibrium_label=label,
                    return_weight_power=return_weight_power,
                    return_weight_epsilon=return_weight_epsilon,
                    exclusion_months=exclusion_months,
                    random_state=random_state,
                    n_jobs=n_jobs,
                )
                monthly_preds.append(preds)

            factor_pred = pd.concat(monthly_preds).sort_index()
            label_predictions.append(factor_pred)

            y_pred = factor_pred[factor].dropna()
            y_real = ff6[factor].copy()

            pi_df, sigma_df = compute_equilibrium_stats_gen(
                equilibrium_data=equilibrium_data,
                equilibrium_label=label,
                factor_cols=[factor],
            )
            metrics = compute_rf_forecast_metrics_gen(
                y_pred,
                y_real,
                pi=pi_df[factor],
                sigma=sigma_df[factor],
                prefix="test_",
            )

            result = {
                "factor": factor,
                "final_test_year": final_test_year,
                "model_type": row.get("model_type", "RandomForestRegressor"),
                "n_estimators": int(row["n_estimators"]),
                "max_depth": None if pd.isna(row["max_depth"]) else int(row["max_depth"]),
                "min_samples_leaf": int(row["min_samples_leaf"]),
                "min_samples_split": int(row["min_samples_split"]),
                "max_features": row["max_features"],
                "bootstrap": bool(row["bootstrap"]),
                "max_samples": None if pd.isna(row["max_samples"]) else row["max_samples"],
                "oob_score_enabled": bool(row.get("oob_score_enabled", False)),
                "use_distance_weights": bool(row["use_distance_weights"]),
                "bandwidth_percentile": float(row["bandwidth_percentile"]),
                "distance_power": float(row["distance_power"]),
                "return_weight_power": return_weight_power,
                "return_weight_epsilon": return_weight_epsilon,
                "exclusion_months": exclusion_months,
                "equilibrium_label": label,
                "equilibrium_method": spec.get("method"),
                "equilibrium_period": spec.get("period"),
                "equilibrium_min_periods": spec.get("min_periods"),
            }
            result.update(metrics)

            obj_weight_cols = [c for c in row.index if str(c).startswith("objective_weight_")]
            metric_names = [c.replace("objective_weight_", "") for c in obj_weight_cols]
            if obj_weight_cols:
                objective_weights = {m: row[f"objective_weight_{m}"] for m in metric_names}
                for m in metric_names:
                    result[f"objective_weight_{m}"] = objective_weights[m]
                result["objective_combo_id"] = row.get("objective_combo_id", np.nan)
                result["objective_label"] = row.get("objective_label", "")
                result["test_objective"] = compute_objective_score_gen(
                    result,
                    objective_weights,
                    metric_names,
                    prefix="test_",
                )
            else:
                result["test_objective"] = np.nan

            result_rows.append(result)

        if verbose:
            print(f"[{label}] completed year {final_test_year}")

    label_pred_df = (
        pd.concat(label_predictions, axis=0)
        .sort_index()
        .groupby(level=0)
        .first()
    )
    label_pred_df.columns = pd.MultiIndex.from_product(
        [[label], label_pred_df.columns],
        names=["equilibrium_label", "factor"],
    )

    return label_pred_df, result_rows


def refit_monthly_from_best_params_parallel_gen(
    best_model_params_df,
    ff6_df_rel,
    economic_variables_final,
    equilibrium_data,
    train_start="1978-01-01",
    factor_cols=None,
    year_col="final_test_year",
    equilibrium_label_col="equilibrium_label",
    exclusion_months=36,
    random_state=42,
    n_jobs=1,
    n_half_life_jobs=4,
    verbose=True,
):
    """
    Refit selected RF models month-by-month, parallelized by equilibrium label.

    The parameter ``n_half_life_jobs`` retains its historical name for
    continuity with existing notebooks; each worker now processes one
    ``equilibrium_label`` from the precomputed generalized bundle.
    ``exclusion_months`` defaults to 36 and is propagated to every monthly
    similarity-weighted RF refit.
    """
    params = best_model_params_df.copy()

    if isinstance(params.index, pd.MultiIndex):
        params = params.reset_index()
    else:
        params = params.reset_index().rename(columns={"index": "factor"})

    if equilibrium_label_col != "equilibrium_label":
        params = params.rename(columns={equilibrium_label_col: "equilibrium_label"})

    if "equilibrium_label" not in params.columns:
        raise KeyError("best_model_params_df must contain an equilibrium_label column.")

    ff6 = _month_end_index(ff6_df_rel)
    econ = _month_end_index(economic_variables_final)
    labels = list(pd.unique(params["equilibrium_label"].dropna()))

    out = Parallel(n_jobs=n_half_life_jobs, backend="loky", verbose=10)(
        delayed(_refit_one_half_life_label_monthly_gen)(
            label,
            params,
            ff6,
            econ,
            equilibrium_data,
            train_start,
            factor_cols,
            year_col,
            exclusion_months,
            random_state,
            n_jobs,
            verbose,
        )
        for label in labels
    )

    combined_predictions_df = pd.concat(
        [x[0] for x in out],
        axis=1,
    ).sort_index()

    combined_results_df = (
        pd.DataFrame([row for _, rows in out for row in rows])
        .sort_values(["factor", "final_test_year", "equilibrium_label"])
        .set_index(["factor", "final_test_year"])
    )

    return combined_predictions_df, combined_results_df


# ============================================================
# 8. Empirical confidence calibration and BL view construction
# ============================================================

class EmpiricalCalibrationFunction:
    """
    Callable empirical calibration function ``C_f(x)``.

    The object is returned by :func:`fit_empirical_calibration_function_gen` and
    can be called directly on scalars, NumPy arrays, or pandas Series.

    Conceptual role
    ---------------
    The Random Forest produces a raw return forecast for month ``t+1``. The
    forecast is standardized relative to the equilibrium estimate available at
    month ``t``:

        z_pred,t+1 = (r_hat_t+1 - Pi_t) / sigma_t

    The calibration input ``x`` is selected by ``calibration_x``:

        calibration_x='signed'   -> x = z_pred
        calibration_x='absolute' -> x = |z_pred|

    The fitted function maps ``x`` into an empirical performance score:

        x -> C_f,t(x)

    In walk-forward use, a different object is fitted for each factor and
    prediction date. The object associated with prediction date ``t+1`` uses
    only completed prediction/realization pairs dated strictly before ``t+1``.

    The score is intentionally distinct from Black-Litterman confidence.
    :meth:`to_confidence` converts the fitted score into ``gamma`` in [0, 1].
    The calibrated view is then:

        Q_t = Pi_t + gamma_t * (r_hat_t+1 - Pi_t)

    Supported fitted methods
    ------------------------
    equal_width_bins
        Divide the calibration-input range into equal-width bins and estimate
        the mean target inside each retained bin.

    equal_frequency_bins / quantile_bins
        Divide the observations into approximately equal-sized groups and
        estimate the mean target inside each retained bin.

    kernel
        Nadaraya-Watson Gaussian-kernel smoother.

    spline
        Univariate spline/interpolation smoother. Uses SciPy when available;
        otherwise falls back to linear interpolation.

    isotonic
        Monotone calibration curve using ``sklearn.isotonic.IsotonicRegression``.

    Notes
    -----
    ``calibration_x='signed'`` permits confidence to differ between positive
    and negative forecast deviations. ``calibration_x='absolute'`` treats
    signal magnitude as the calibration variable and assumes that positive and
    negative forecasts of the same strength share a common reliability curve.
    """

    def __init__(
        self,
        method,
        calibration_target,
        x_train,
        y_train,
        fitted_data,
        confidence_transform="auto",
        confidence_transform_k=2.0,
        metadata=None,
    ):
        self.method = method
        self.calibration_target = calibration_target
        self.x_train = np.asarray(x_train, dtype=float)
        self.y_train = np.asarray(y_train, dtype=float)
        self.fitted_data = fitted_data or {}
        self.confidence_transform = confidence_transform
        self.confidence_transform_k = float(confidence_transform_k)
        self.metadata = metadata or {}

    def __call__(self, x_value):
        """Evaluate ``C_f(x)`` on a scalar, array, or pandas Series."""
        is_series = isinstance(x_value, pd.Series)
        index = x_value.index if is_series else None
        x = np.asarray(pd.Series(x_value, dtype=float), dtype=float)

        if self.method in ("equal_width_bins", "equal_frequency_bins", "quantile_bins"):
            centers = np.asarray(self.fitted_data["centers"], dtype=float)
            scores = np.asarray(self.fitted_data["scores"], dtype=float)
            if len(centers) == 0:
                out = np.full_like(x, np.nan, dtype=float)
            elif len(centers) == 1:
                out = np.full_like(x, scores[0], dtype=float)
            else:
                out = np.interp(x, centers, scores, left=scores[0], right=scores[-1])

        elif self.method == "kernel":
            bw = float(self.fitted_data["bandwidth"])
            xt = self.x_train
            yt = self.y_train
            out = []
            for xi in x:
                if pd.isna(xi) or len(xt) == 0 or bw <= 0:
                    out.append(np.nan)
                    continue
                u = (xi - xt) / bw
                w = np.exp(-0.5 * u * u)
                denom = np.sum(w)
                out.append(np.nan if denom <= 0 else float(np.sum(w * yt) / denom))
            out = np.asarray(out, dtype=float)

        elif self.method == "spline":
            spline_obj = self.fitted_data.get("spline_obj", None)
            centers = np.asarray(self.fitted_data.get("centers", []), dtype=float)
            scores = np.asarray(self.fitted_data.get("scores", []), dtype=float)
            if spline_obj is not None:
                out = np.asarray(spline_obj(x), dtype=float)
            elif len(centers) == 0:
                out = np.full_like(x, np.nan, dtype=float)
            elif len(centers) == 1:
                out = np.full_like(x, scores[0], dtype=float)
            else:
                out = np.interp(x, centers, scores, left=scores[0], right=scores[-1])

        elif self.method == "isotonic":
            iso = self.fitted_data["isotonic_obj"]
            out = np.asarray(iso.predict(x), dtype=float)

        else:
            raise ValueError(f"Unknown fitted calibration method: {self.method}")

        if is_series:
            return pd.Series(out, index=index, name="calibration_score")
        return out[0] if np.ndim(x_value) == 0 else out

    def to_confidence(self, score):
        """
        Transform a calibration score into Black-Litterman confidence gamma.

        The empirical calibration score and confidence are deliberately kept
        separate. ``C_f,t(x)`` estimates the selected historical performance
        target, while this method maps that target to a bounded confidence
        value used for view shrinkage and/or the Idzorek Omega calculation.

        confidence_transform options
        ----------------------------
        auto
            Select a target-appropriate mapping:

            ``sign_success`` / probability / hit_rate
                ``gamma = clip(score, 0, 1)``. The score is already an
                estimated success probability.

            ``da_centered`` / centered_da
                ``gamma = clip(score + 0.5, 0, 1)`` because the target is
                directional accuracy minus 0.5.

            ``dp_bl`` / bl_directional_payoff
                Use the zero-anchored smooth transform
                ``gamma = max(0, tanh(k * score / 2))``. The default is
                ``k=2``, so zero or negative expected directional payoff maps
                to zero confidence, while positive payoff increases smoothly
                toward one.

            ``negative_abs_error`` and ``negative_squared_error`` aliases
                ``gamma = clip(exp(score), 0, 1)``. These targets are zero for
                a perfect forecast and negative for errors, so confidence is
                one at zero error and decays smoothly as error increases.

            ``abs_realized_z`` / abs_z_real
                Min-max scale using the target range in the calibration
                training sample.

            Unknown/custom targets
                Min-max scale using the fitted target range.

        identity_clip
            ``gamma = clip(score, 0, 1)``.

        da_centered_to_confidence
            ``gamma = clip(score + 0.5, 0, 1)``.

        minmax
            ``gamma = clip((score - y_min) / (y_max - y_min), 0, 1)`` using
            the target range of the calibration training sample.

        logistic
            ``gamma = 1 / (1 + exp(-score))``. This is centered at 0.5 when
            the score is zero.

        zero_anchored_logistic / zero_anchored_tanh
            ``gamma = max(0, tanh(k * score / 2))``. This is equivalent to
            ``max(0, 2*logistic(k*score)-1)``. It maps zero and negative scores
            to zero confidence and positive scores smoothly into ``(0, 1)``.
            The steepness parameter ``k`` defaults to 2.

        exponential
            ``gamma = clip(exp(score), 0, 1)``. Intended for targets expressed
            as a negative loss, such as ``-|error|`` or ``-error^2``.

        Returns
        -------
        scalar, numpy.ndarray, or pandas.Series
            Confidence values in [0, 1], preserving Series indices.
        """
        is_series = isinstance(score, pd.Series)
        index = score.index if is_series else None
        s = np.asarray(pd.Series(score, dtype=float), dtype=float)
        transform = str(self.confidence_transform or "auto").lower()
        target = str(self.calibration_target).lower()

        def _minmax(values):
            y_min = float(self.metadata.get("target_min", np.nanmin(self.y_train)))
            y_max = float(self.metadata.get("target_max", np.nanmax(self.y_train)))
            if not np.isfinite(y_min) or not np.isfinite(y_max) or np.isclose(y_max, y_min):
                return np.full_like(values, np.nan, dtype=float)
            return np.clip((values - y_min) / (y_max - y_min), 0.0, 1.0)

        def _logistic(values):
            # Clipping avoids numerical overflow without changing practical values.
            v = np.clip(values, -700.0, 700.0)
            return 1.0 / (1.0 + np.exp(-v))

        def _zero_anchored_logistic(values):
            # Equivalent to max(0, 2*logistic(k*score)-1), written as tanh
            # for numerical stability. Zero and negative scores imply zero
            # confidence; positive scores rise smoothly toward one.
            k = float(self.confidence_transform_k)
            if not np.isfinite(k) or k <= 0:
                raise ValueError("confidence_transform_k must be a positive finite number.")
            v = np.clip(0.5 * k * values, -350.0, 350.0)
            return np.clip(np.maximum(0.0, np.tanh(v)), 0.0, 1.0)

        def _exponential(values):
            # Negative-loss targets should be <= 0. Positive spline overshoot is
            # conservatively capped at confidence one.
            return np.clip(np.exp(np.clip(values, -700.0, 0.0)), 0.0, 1.0)

        if transform == "auto":
            if target in ("sign_success", "probability", "hit_rate"):
                gamma = np.clip(s, 0.0, 1.0)
            elif target in ("da_centered", "centered_da"):
                gamma = np.clip(s + 0.5, 0.0, 1.0)
            elif target in ("dp_bl", "bl_directional_payoff"):
                gamma = _zero_anchored_logistic(s)
            elif target in (
                "negative_abs_error", "neg_abs_error", "minus_abs_error",
                "negative_squared_error", "neg_squared_error", "minus_squared_error",
            ):
                gamma = _exponential(s)
            elif target in ("abs_realized_z", "abs_z_real"):
                gamma = _minmax(s)
            else:
                gamma = _minmax(s)
        elif transform == "identity_clip":
            gamma = np.clip(s, 0.0, 1.0)
        elif transform == "da_centered_to_confidence":
            gamma = np.clip(s + 0.5, 0.0, 1.0)
        elif transform == "minmax":
            gamma = _minmax(s)
        elif transform == "logistic":
            gamma = _logistic(s)
        elif transform in (
            "zero_anchored_logistic", "zero-anchored-logistic",
            "zero_anchored_tanh", "zero-anchored-tanh", "positive_tanh",
        ):
            gamma = _zero_anchored_logistic(s)
        elif transform in ("exponential", "exp"):
            gamma = _exponential(s)
        else:
            raise ValueError(
                "confidence_transform must be 'auto', 'identity_clip', "
                "'da_centered_to_confidence', 'minmax', 'logistic', or "
                "'exponential'."
            )

        if is_series:
            return pd.Series(gamma, index=index, name="gamma")
        return gamma[0] if np.ndim(score) == 0 else gamma

    def summary(self):
        """Return a compact summary dictionary for logging and auditing."""
        out = dict(self.metadata)
        out.update({
            "method": self.method,
            "calibration_target": self.calibration_target,
            "confidence_transform": self.confidence_transform,
            "confidence_transform_k": self.confidence_transform_k,
            "n_obs": len(self.x_train),
        })
        return out


def _calibration_target_values_gen(z_df, calibration_target="sign_success"):
    """Create observation-level targets used to fit ``C_f,t(x)``."""
    target = str(calibration_target).lower()
    z_pred = z_df["z_pred"].astype(float)
    z_real = z_df["z_real"].astype(float)

    valid_sign = z_pred.notna() & z_real.notna() & (z_pred != 0) & (z_real != 0)

    if target in ("sign_success", "probability", "hit_rate"):
        y = pd.Series(np.nan, index=z_df.index, dtype=float)
        y.loc[valid_sign] = (
            np.sign(z_pred.loc[valid_sign]) == np.sign(z_real.loc[valid_sign])
        ).astype(float)
    elif target in ("da_centered", "centered_da"):
        y = pd.Series(np.nan, index=z_df.index, dtype=float)
        y.loc[valid_sign] = (
            np.sign(z_pred.loc[valid_sign]) == np.sign(z_real.loc[valid_sign])
        ).astype(float) - 0.5
    elif target in ("dp_bl", "bl_directional_payoff"):
        y = np.sign(z_pred) * z_real
    elif target in ("negative_abs_error", "neg_abs_error", "minus_abs_error"):
        y = -(z_pred - z_real).abs()
    elif target in ("negative_squared_error", "neg_squared_error", "minus_squared_error"):
        y = -((z_pred - z_real) ** 2)
    elif target in ("abs_realized_z", "abs_z_real"):
        y = z_real.abs()
    else:
        raise ValueError(
            "calibration_target must be one of: sign_success, da_centered, "
            "dp_bl, negative_abs_error, negative_squared_error, abs_realized_z."
        )

    return pd.Series(y, index=z_df.index, dtype=float, name="calibration_target")


def _normalize_calibration_x_gen(calibration_x):
    """Validate and normalize the calibration-input specification."""
    value = str(calibration_x or "signed").strip().lower()
    aliases = {
        "signed": "signed",
        "z_pred": "signed",
        "raw": "signed",
        "absolute": "absolute",
        "abs": "absolute",
        "abs_z_pred": "absolute",
        "magnitude": "absolute",
    }
    if value not in aliases:
        raise ValueError("calibration_x must be 'signed' or 'absolute'.")
    return aliases[value]


def _prepare_calibration_dataframe_gen(
    predicted_returns,
    realized_returns,
    pi,
    sigma,
    calibration_target,
    calibration_x,
):
    """Build the aligned observation-level z-score and target table."""
    z_df = compute_prediction_z_scores_gen(
        predicted_returns=predicted_returns,
        realized_returns=realized_returns,
        pi=pi,
        sigma=sigma,
    )
    if z_df.empty:
        return z_df

    calibration_x = _normalize_calibration_x_gen(calibration_x)
    out = z_df.copy()
    out["z_abs"] = out["z_pred"].abs()
    out["calibration_x"] = calibration_x
    out["calibration_x_value"] = (
        out["z_pred"] if calibration_x == "signed" else out["z_abs"]
    )
    out["target"] = _calibration_target_values_gen(
        out,
        calibration_target=calibration_target,
    )
    out = out.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["calibration_x_value", "target"]
    )
    return out


def _fit_empirical_calibration_from_dataframe_gen(
    calibration_df,
    method,
    calibration_target,
    calibration_x,
    n_bins,
    min_bin_obs,
    bandwidth,
    spline_smoothing,
    enforce_monotonic,
    confidence_transform,
    confidence_transform_k,
    factor,
    metadata_extra=None,
):
    """Fit one calibration object from a prepared historical sample."""
    if calibration_df is None or calibration_df.empty:
        raise ValueError("No valid calibration target observations after filtering.")

    method = str(method).lower()
    if method == "quantile_bins":
        method = "equal_frequency_bins"
    calibration_x = _normalize_calibration_x_gen(calibration_x)

    x = calibration_df["calibration_x_value"].astype(float).values
    y = calibration_df["target"].astype(float).values
    fitted_data = {}
    fitted_bandwidth = bandwidth

    if method in ("equal_width_bins", "equal_frequency_bins"):
        tmp = calibration_df[["calibration_x_value", "target"]].copy()
        if method == "equal_width_bins":
            tmp["bin"] = pd.cut(tmp["calibration_x_value"], bins=int(n_bins), duplicates="drop")
        else:
            tmp["bin"] = pd.qcut(tmp["calibration_x_value"], q=int(n_bins), duplicates="drop")

        grouped = (
            tmp.groupby("bin", observed=True)
            .agg(
                center=("calibration_x_value", "mean"),
                score=("target", "mean"),
                count=("target", "count"),
                x_min=("calibration_x_value", "min"),
                x_max=("calibration_x_value", "max"),
            )
            .reset_index(drop=True)
        )
        grouped = grouped[grouped["count"] >= int(min_bin_obs)].sort_values("center")
        if grouped.empty:
            raise ValueError("All calibration bins were dropped. Lower min_bin_obs or n_bins.")
        centers = grouped["center"].astype(float).values
        scores = grouped["score"].astype(float).values
        if enforce_monotonic:
            scores = np.maximum.accumulate(scores)
            grouped["score"] = scores
        fitted_data = {
            "centers": centers,
            "scores": scores,
            "bin_summary": grouped,
        }

    elif method == "kernel":
        if fitted_bandwidth is None:
            x_std = np.nanstd(x, ddof=1) if len(x) > 1 else 0.0
            fitted_bandwidth = (
                1.06 * x_std * (len(x) ** (-1 / 5))
                if x_std > 0
                else max(float(np.nanmedian(np.abs(x))), 1.0)
            )
        fitted_data = {"bandwidth": float(fitted_bandwidth)}

    elif method == "spline":
        grouped = (
            calibration_df.groupby("calibration_x_value", as_index=False)
            .agg(score=("target", "mean"), count=("target", "count"))
            .sort_values("calibration_x_value")
        )
        centers = grouped["calibration_x_value"].astype(float).values
        scores = grouped["score"].astype(float).values
        if enforce_monotonic:
            scores = np.maximum.accumulate(scores)
            grouped["score"] = scores
        spline_obj = None
        if len(centers) >= 4:
            try:
                from scipy.interpolate import UnivariateSpline
                smoothing = 0.0 if spline_smoothing is None else spline_smoothing
                spline_obj = UnivariateSpline(centers, scores, s=smoothing, ext=3)
            except Exception:
                spline_obj = None
        fitted_data = {
            "centers": centers,
            "scores": scores,
            "spline_obj": spline_obj,
            "bin_summary": grouped,
        }

    elif method == "isotonic":
        try:
            from sklearn.isotonic import IsotonicRegression
        except Exception as exc:
            raise ImportError(
                "method='isotonic' requires sklearn.isotonic.IsotonicRegression."
            ) from exc
        y_min = float(np.nanmin(y))
        y_max = float(np.nanmax(y))
        iso = IsotonicRegression(
            y_min=y_min,
            y_max=y_max,
            increasing=True,
            out_of_bounds="clip",
        )
        iso.fit(x, y)
        fitted_data = {"isotonic_obj": iso}

    else:
        raise ValueError(
            "method must be 'equal_width_bins', 'equal_frequency_bins', "
            "'quantile_bins', 'kernel', 'spline', or 'isotonic'."
        )

    metadata = {
        "factor": factor,
        "calibration_x": calibration_x,
        "target_min": float(np.nanmin(y)),
        "target_max": float(np.nanmax(y)),
        "target_mean": float(np.nanmean(y)),
        "x_min": float(np.nanmin(x)),
        "x_max": float(np.nanmax(x)),
        "z_pred_min": float(calibration_df["z_pred"].min()),
        "z_pred_max": float(calibration_df["z_pred"].max()),
        "n_bins": n_bins,
        "min_bin_obs": min_bin_obs,
        "bandwidth": fitted_bandwidth,
        "spline_smoothing": spline_smoothing,
        "enforce_monotonic": enforce_monotonic,
        "confidence_transform_k": float(confidence_transform_k),
    }
    metadata.update(dict(metadata_extra or {}))

    calibration_function = EmpiricalCalibrationFunction(
        method=method,
        calibration_target=calibration_target,
        x_train=x,
        y_train=y,
        fitted_data=fitted_data,
        confidence_transform=confidence_transform,
        confidence_transform_k=confidence_transform_k,
        metadata=metadata,
    )
    return calibration_function


def fit_empirical_calibration_function_gen(
    predicted_returns,
    realized_returns,
    pi,
    sigma,
    method="equal_frequency_bins",
    calibration_target="sign_success",
    n_bins=5,
    min_bin_obs=5,
    bandwidth=None,
    spline_smoothing=None,
    enforce_monotonic=False,
    confidence_transform="auto",
    confidence_transform_k=2.0,
    factor=None,
    calibration_x="signed",
):
    """
    Fit one empirical calibration function from one supplied historical sample.

    This is the low-level fitting utility used by the walk-forward factor
    wrapper. It does not choose the historical window itself. The caller is
    responsible for supplying only the observations that are permissible for
    the intended prediction date.

    Parameters
    ----------
    predicted_returns, realized_returns : pandas.Series
        Forecasted and realized raw returns indexed by realized-return month.

    pi, sigma : pandas.Series
        Progressive equilibrium mean and volatility indexed by information
        month. For a prediction dated ``t+1``, ``compute_prediction_z_scores_gen``
        uses ``Pi_t`` and ``sigma_t``.

    method : str
        ``equal_width_bins``, ``equal_frequency_bins``/``quantile_bins``,
        ``kernel``, ``spline``, or ``isotonic``.

    calibration_target : str
        Observation-level performance target:

        ``sign_success``
            1 when ``sign(z_pred) == sign(z_real)``, otherwise 0.

        ``da_centered``
            ``sign_success - 0.5``.

        ``dp_bl``
            ``sign(z_pred) * z_real``.

        ``negative_abs_error``
            ``-|z_pred-z_real|``.

        ``negative_squared_error``
            ``-(z_pred-z_real)^2``.

        ``abs_realized_z``
            ``|z_real|``.

    calibration_x : {'signed', 'absolute'}
        Input on the x-axis of the fitted function:

        ``signed``
            ``x = z_pred``. Reliability may differ between negative and
            positive forecast deviations.

        ``absolute``
            ``x = |z_pred|``. Reliability depends only on signal magnitude.

    confidence_transform : str
        Stored on the fitted object and applied later by
        :meth:`EmpiricalCalibrationFunction.to_confidence`. Under ``auto``,
        ``dp_bl`` uses the zero-anchored smooth mapping.

    confidence_transform_k : float, default 2.0
        Positive steepness parameter for ``zero_anchored_logistic`` /
        ``zero_anchored_tanh``:
        ``gamma = max(0, tanh(k * score / 2))``.

    Returns
    -------
    calibration_function : EmpiricalCalibrationFunction
    calibration_df : pandas.DataFrame
        Observation-level aligned data used in the fit.
    """
    calibration_x = _normalize_calibration_x_gen(calibration_x)
    calibration_df = _prepare_calibration_dataframe_gen(
        predicted_returns=predicted_returns,
        realized_returns=realized_returns,
        pi=pi,
        sigma=sigma,
        calibration_target=calibration_target,
        calibration_x=calibration_x,
    )
    if calibration_df.empty:
        raise ValueError("No valid aligned prediction/equilibrium observations for calibration.")

    calibration_function = _fit_empirical_calibration_from_dataframe_gen(
        calibration_df=calibration_df,
        method=method,
        calibration_target=calibration_target,
        calibration_x=calibration_x,
        n_bins=n_bins,
        min_bin_obs=min_bin_obs,
        bandwidth=bandwidth,
        spline_smoothing=spline_smoothing,
        enforce_monotonic=enforce_monotonic,
        confidence_transform=confidence_transform,
        confidence_transform_k=confidence_transform_k,
        factor=factor,
    )
    return calibration_function, calibration_df


def fit_empirical_calibration_functions_by_factor_gen(
    predictions_df,
    returns_df,
    equilibrium_data,
    equilibrium_label=None,
    factor_cols=None,
    method="equal_frequency_bins",
    calibration_target="sign_success",
    n_bins=5,
    min_bin_obs=5,
    bandwidth=None,
    spline_smoothing=None,
    enforce_monotonic=False,
    confidence_transform="auto",
    confidence_transform_k=2.0,
    calibration_x="signed",
    calibration_min_history=24,
    calibration_window=None,
):
    """
    Fit factor-specific empirical calibration functions without look-ahead.

    Intended purpose
    ----------------
    The Random Forest predictions are already generated out of sample. This
    function adds a second, separate walk-forward layer that estimates how
    reliable those historical predictions were. For each factor ``f`` and each
    prediction month ``d``, it builds a date-specific calibration function:

        C_f,d(x)

    using only completed prediction/realization pairs with dates strictly
    earlier than ``d``. This strict-prior rule is essential: fitting one curve
    on the full set of out-of-sample RF predictions and applying it
    retrospectively would leak future realized outcomes into historical
    confidence estimates.

    Timing convention
    -----------------
    Predictions and realized returns are indexed by realized-return month
    ``t+1``. Equilibrium statistics are indexed by information month ``t``:

        z_pred,t+1 = (r_hat_t+1 - Pi_t) / sigma_t
        z_real,t+1 = (r_t+1     - Pi_t) / sigma_t

    For a calibration function associated with prediction date ``d``, the
    training sample is restricted to rows satisfying:

        historical_prediction_date < d

    Thus the realization at ``d`` is not used until the calibration function
    for the following month.

    Walk-forward process for each factor and prediction date
    --------------------------------------------------------
    1. Select one equilibrium-label prediction block when ``predictions_df`` has
       MultiIndex columns ``(equilibrium_label, factor)``.
    2. Retrieve progressive ``Pi`` and ``sigma`` from the precomputed
       generalized equilibrium specification.
    3. Build one observation-level table containing predictions, realizations,
       information dates, ``Pi``, ``sigma``, ``z_pred``, ``z_real``, the
       calibration x-value, and the calibration target.
    4. For current prediction date ``d``, retain only rows dated before ``d``.
    5. If ``calibration_window`` is numeric, keep only the most recent number
       of valid historical rows; otherwise use the full expanding history.
    6. Require at least ``calibration_min_history`` valid observations.
    7. Fit the requested bins/kernel/spline/isotonic estimator on that strictly
       historical sample and store it under
       ``calibration_functions[factor][d]``.
    8. Record a date-level audit row, including training start/end, sample
       count, status, and the ``strictly_prior`` check.

    Calibration input
    -----------------
    ``calibration_x='signed'``
        Fit against ``z_pred``. The reliability curve may be asymmetric across
        negative and positive signals.

    ``calibration_x='absolute'``
        Fit against ``|z_pred|``. Positive and negative signals of the same
        magnitude share a calibration curve.

    Minimum history and optional window
    -----------------------------------
    ``calibration_min_history=24`` means that the first 24 completed valid
    prediction outcomes are used only to initialize calibration. The first
    confidence-calibrated view occurs at the next valid prediction month.

    ``calibration_window=None`` uses an expanding history. A positive integer,
    for example 120, uses only the latest 120 valid completed observations.

    No full-sample, backfilled, or arbitrary-confidence fallback is used when
    history is insufficient. The corresponding stored function is ``None`` and
    downstream calibrated views remain NaN for those dates.

    Parameters
    ----------
    predictions_df : pandas.DataFrame
        Predicted raw returns indexed by prediction month. Columns may be
        factors directly or a MultiIndex ``(equilibrium_label, factor)``.

    returns_df : pandas.DataFrame
        Realized raw factor/view returns indexed by month.

    equilibrium_data : dict
        Precomputed generalized equilibrium/covariance bundle returned by
        :func:`build_equilibrium_covariance_gen`.

    equilibrium_label : str or None
        Label selecting the Pi_t / Sigma_t specification. Required when the
        bundle or prediction DataFrame contains multiple labels.

    factor_cols : sequence or None
        Factors to calibrate. Defaults to common prediction/return columns.

    method, calibration_target, n_bins, min_bin_obs, bandwidth,
    spline_smoothing, enforce_monotonic, confidence_transform
        Passed to the low-level empirical calibration fitter.

    calibration_x : {'signed', 'absolute'}, default 'signed'
        Definition of the calibration x-axis.

    calibration_min_history : int, default 24
        Minimum valid strictly historical observations required to fit a
        date-specific function.

    calibration_window : int or None, default None
        Number of most recent strictly historical observations used. ``None``
        means expanding history.

    Returns
    -------
    calibration_functions : dict
        A nested mapping ``factor -> prediction_date -> calibration function``.
        Dates with insufficient history or failed fits map to ``None``. A
        ``'__metadata__'`` entry stores global configuration.

    calibration_data : dict
        Mapping factor -> full observation-level calibration DataFrame. These
        tables are descriptive inputs; each date-specific fit selects only the
        rows allowed by the strict walk-forward rule.

    summary_df : pandas.DataFrame
        MultiIndex ``(factor, prediction_date)`` audit table containing status,
        training dates, number of observations, strict-prior validation, fit
        metadata, and any fitting error.

    Notes
    -----
    This function does not recompute or retrain Random Forest forecasts. It
    consumes the existing out-of-sample prediction DataFrame and corrects only
    the empirical confidence-calibration layer.
    """
    calibration_x = _normalize_calibration_x_gen(calibration_x)
    calibration_min_history = int(calibration_min_history)
    if calibration_min_history <= 0:
        raise ValueError("calibration_min_history must be a positive integer.")
    if calibration_window is not None:
        calibration_window = int(calibration_window)
        if calibration_window <= 0:
            raise ValueError("calibration_window must be None or a positive integer.")
        if calibration_window < calibration_min_history:
            raise ValueError(
                "calibration_window cannot be smaller than calibration_min_history."
            )

    preds = predictions_df.copy()
    if isinstance(preds.columns, pd.MultiIndex):
        labels = list(preds.columns.get_level_values(0).unique())
        if equilibrium_label is None:
            if len(labels) != 1:
                raise ValueError("predictions_df has MultiIndex columns. Provide equilibrium_label.")
            equilibrium_label = labels[0]
        if equilibrium_label not in labels:
            raise KeyError(
                f"equilibrium_label={equilibrium_label!r} not found. Available labels: {labels}"
            )
        preds = preds.xs(equilibrium_label, axis=1, level=0)

    returns = _month_end_index(returns_df).astype(float)
    preds = _month_end_index(preds).astype(float)

    if factor_cols is None:
        factor_cols = [c for c in preds.columns if c in returns.columns]
    else:
        factor_cols = list(factor_cols)
    if not factor_cols:
        raise ValueError("No common factors were found between predictions_df and returns_df.")

    missing_pred = [f for f in factor_cols if f not in preds.columns]
    missing_real = [f for f in factor_cols if f not in returns.columns]
    if missing_pred:
        raise KeyError(f"Factors missing from predictions_df: {missing_pred}")
    if missing_real:
        raise KeyError(f"Factors missing from returns_df: {missing_real}")

    equilibrium_spec = _get_equilibrium_spec_gen(equilibrium_data, equilibrium_label)
    if equilibrium_label is None:
        equilibrium_label = equilibrium_spec.get("label")
    pi_df, sigma_df = compute_equilibrium_stats_gen(
        equilibrium_data=equilibrium_data,
        equilibrium_label=equilibrium_label,
        factor_cols=factor_cols,
    )

    calibration_functions = {
        "__metadata__": {
            "walk_forward": True,
            "equilibrium_label": equilibrium_label,
            "equilibrium_method": equilibrium_spec.get("method"),
            "equilibrium_period": equilibrium_spec.get("period"),
            "equilibrium_min_periods": equilibrium_spec.get("min_periods"),
            "method": method,
            "calibration_target": calibration_target,
            "calibration_x": calibration_x,
            "calibration_min_history": calibration_min_history,
            "calibration_window": calibration_window,
            "confidence_transform": confidence_transform,
            "confidence_transform_k": float(confidence_transform_k),
        }
    }
    calibration_data = {}
    summary_rows = []

    for factor in factor_cols:
        full_cal_df = _prepare_calibration_dataframe_gen(
            predicted_returns=preds[factor],
            realized_returns=returns[factor],
            pi=pi_df[factor],
            sigma=sigma_df[factor],
            calibration_target=calibration_target,
            calibration_x=calibration_x,
        )
        calibration_data[factor] = full_cal_df
        calibration_functions[factor] = {}

        prediction_dates = pd.DatetimeIndex(preds[factor].dropna().index).sort_values()
        for prediction_date in prediction_dates:
            prediction_date = pd.Timestamp(prediction_date).to_period("M").to_timestamp("M")
            historical = full_cal_df.loc[full_cal_df.index < prediction_date].copy()
            if calibration_window is not None:
                historical = historical.tail(calibration_window)

            n_history = int(len(historical))
            training_start = historical.index.min() if n_history else pd.NaT
            training_end = historical.index.max() if n_history else pd.NaT
            strictly_prior = bool(pd.isna(training_end) or training_end < prediction_date)

            base_summary = {
                "factor": factor,
                "prediction_date": prediction_date,
                "info_date": (
                    prediction_date - pd.offsets.MonthEnd(1)
                ).to_period("M").to_timestamp("M"),
                "method": str(method).lower(),
                "calibration_target": calibration_target,
                "calibration_x": calibration_x,
                "confidence_transform": confidence_transform,
                "confidence_transform_k": float(confidence_transform_k),
                "calibration_min_history": calibration_min_history,
                "calibration_window": calibration_window,
                "n_training_obs": n_history,
                "training_start": training_start,
                "training_end": training_end,
                "strictly_prior": strictly_prior,
                "status": None,
                "error": None,
            }

            if prediction_date not in full_cal_df.index:
                calibration_functions[factor][prediction_date] = None
                base_summary["status"] = "current_z_or_target_unavailable"
                summary_rows.append(base_summary)
                continue

            if n_history < calibration_min_history:
                calibration_functions[factor][prediction_date] = None
                base_summary["status"] = "insufficient_history"
                summary_rows.append(base_summary)
                continue

            if not strictly_prior:
                calibration_functions[factor][prediction_date] = None
                base_summary["status"] = "timing_violation"
                base_summary["error"] = "Calibration training end is not strictly before prediction date."
                summary_rows.append(base_summary)
                continue

            try:
                cal_fn = _fit_empirical_calibration_from_dataframe_gen(
                    calibration_df=historical,
                    method=method,
                    calibration_target=calibration_target,
                    calibration_x=calibration_x,
                    n_bins=n_bins,
                    min_bin_obs=min_bin_obs,
                    bandwidth=bandwidth,
                    spline_smoothing=spline_smoothing,
                    enforce_monotonic=enforce_monotonic,
                    confidence_transform=confidence_transform,
                    confidence_transform_k=confidence_transform_k,
                    factor=factor,
                    metadata_extra={
                        "prediction_date": prediction_date,
                        "training_start": training_start,
                        "training_end": training_end,
                        "n_training_obs": n_history,
                        "strictly_prior": strictly_prior,
                        "calibration_min_history": calibration_min_history,
                        "calibration_window": calibration_window,
                        "equilibrium_label": equilibrium_label,
                        "equilibrium_method": equilibrium_spec.get("method"),
                        "equilibrium_period": equilibrium_spec.get("period"),
                        "equilibrium_min_periods": equilibrium_spec.get("min_periods"),
                    },
                )
                calibration_functions[factor][prediction_date] = cal_fn
                base_summary.update(cal_fn.summary())
                base_summary["status"] = "ok"
            except Exception as exc:
                calibration_functions[factor][prediction_date] = None
                base_summary["status"] = "fit_failed"
                base_summary["error"] = str(exc)

            summary_rows.append(base_summary)

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df = (
            summary_df
            .set_index(["factor", "prediction_date"])
            .sort_index()
        )
    return calibration_functions, calibration_data, summary_df


def compute_confidence_calibrated_views_gen(
    predicted_returns_df,
    returns_df,
    calibration_functions,
    equilibrium_data,
    equilibrium_label=None,
    factor_cols=None,
    clip_gamma=True,
):
    """
    Evaluate walk-forward calibration functions and construct BL-style views.

    Purpose
    -------
    This function is the application stage of empirical calibration. The
    fitting stage has already created a factor/date-specific object
    ``C_f,d(x)`` using only completed outcomes strictly before prediction date
    ``d``. This function does not refit calibration curves. For each current
    factor/date it:

    1. computes the equilibrium-relative RF signal ``z_pred``;
    2. applies the signed or absolute x-transform recorded by the fitted object;
    3. retrieves and evaluates ``calibration_functions[factor][date]``;
    4. maps the empirical score into confidence ``gamma`` through
       ``cal_fn.to_confidence``;
    5. shrinks the raw RF forecast toward equilibrium:

           Q_d = Pi_{d-1} + gamma_d * (r_hat_d - Pi_{d-1}).

    What changed from the earlier implementation
    --------------------------------------------
    The previous implementation used one full-sample calibration function per
    factor for every historical date. The revised implementation retrieves a
    date-specific function, eliminating look-ahead in the confidence layer.
    It also reads ``calibration_x`` from the fitted object so signed/absolute
    fitting and evaluation cannot become inconsistent.

    Timing convention
    -----------------
    Predictions are indexed by realized-return month ``t+1``. For each
    prediction date, ``Pi_t`` and ``sigma_t`` are taken from the preceding
    month-end. The realized return at ``t+1`` is not used to compute the view;
    it is included in ``details_df`` only for historical diagnostics.

    Confidence transformation
    -------------------------
    The raw calibration score is target-specific. ``to_confidence`` applies
    the transform stored on the calibration object. Under ``auto``:

    - sign_success -> identity clip;
    - da_centered -> add 0.5 and clip;
    - dp_bl -> zero-anchored smooth transform
      ``max(0, tanh(k*score/2))`` with default ``k=2``;
    - negative absolute/squared error -> exponential decay;
    - abs_realized_z -> min-max.

    Parameters
    ----------
    predicted_returns_df : pandas.DataFrame
        Raw RF predictions indexed by realized-return month. Columns may be
        factors or MultiIndex ``(equilibrium_label, factor)``.

    returns_df : pandas.DataFrame
        Historical realized returns used to compute equilibrium statistics and
        optional realized-z diagnostics. The current realization is never used
        in the current view calculation.

    calibration_functions : dict
        Nested mapping returned by
        :func:`fit_empirical_calibration_functions_by_factor_gen`.

    equilibrium_data : dict
        Precomputed generalized equilibrium/covariance bundle.

    equilibrium_label : str or None
        Label selecting the same Pi_t / Sigma_t specification used when fitting
        the calibration functions.

    factor_cols : sequence or None
        Factors to process. Defaults to common prediction/return/calibration
        factors.

    clip_gamma : bool
        Apply a final numerical clip to [0, 1].

    Returns
    -------
    views_df : pandas.DataFrame
        Confidence-calibrated views, indexed by prediction month.

    gamma_df : pandas.DataFrame
        Empirical confidence values.

    details_df : pandas.DataFrame
        Long-form audit table with prediction, realized return, equilibrium
        inputs, z-scores, calibration x-value, score, gamma, final view,
        calibration training dates, sample count, status, and strict-prior flag.

    Notes
    -----
    Dates without a valid date-specific function remain NaN. In particular,
    the initial ``calibration_min_history`` observations are intentionally not
    backfilled with full-sample or arbitrary confidence values.
    """
    preds = predicted_returns_df.copy()
    if isinstance(preds.columns, pd.MultiIndex):
        labels = list(preds.columns.get_level_values(0).unique())
        if equilibrium_label is None:
            if len(labels) != 1:
                raise ValueError("predicted_returns_df has MultiIndex columns. Provide equilibrium_label.")
            equilibrium_label = labels[0]
        if equilibrium_label not in labels:
            raise KeyError(
                f"equilibrium_label={equilibrium_label!r} not found. Available labels: {labels}"
            )
        preds = preds.xs(equilibrium_label, axis=1, level=0)

    preds = _month_end_index(preds).astype(float)
    returns = _month_end_index(returns_df).astype(float)

    metadata = calibration_functions.get("__metadata__", {})
    if metadata.get("equilibrium_label") is not None and equilibrium_label is not None:
        if metadata.get("equilibrium_label") != equilibrium_label:
            raise ValueError(
                "equilibrium_label does not match the label used to fit calibration_functions."
            )
    if metadata and not metadata.get("walk_forward", False):
        raise ValueError("calibration_functions does not declare walk-forward calibration metadata.")

    available_calibration_factors = [
        k for k in calibration_functions.keys() if k != "__metadata__"
    ]
    if factor_cols is None:
        factor_cols = [
            c for c in preds.columns
            if c in returns.columns and c in available_calibration_factors
        ]
    else:
        factor_cols = list(factor_cols)
    if not factor_cols:
        raise ValueError("No common calibrated factors were found.")

    equilibrium_spec = _get_equilibrium_spec_gen(equilibrium_data, equilibrium_label)
    if equilibrium_label is None:
        equilibrium_label = equilibrium_spec.get("label")
    pi_df, sigma_df = compute_equilibrium_stats_gen(
        equilibrium_data=equilibrium_data,
        equilibrium_label=equilibrium_label,
        factor_cols=factor_cols,
    )

    views_df = pd.DataFrame(index=preds.index, columns=factor_cols, dtype=float)
    gamma_df = pd.DataFrame(index=preds.index, columns=factor_cols, dtype=float)
    detail_rows = []

    for factor in factor_cols:
        if factor not in calibration_functions:
            raise KeyError(f"Missing calibration functions for factor '{factor}'.")
        factor_functions = calibration_functions[factor]

        for pred_date, pred_value in preds[factor].dropna().items():
            pred_date = pd.Timestamp(pred_date).to_period("M").to_timestamp("M")
            info_date = (
                pred_date - pd.offsets.MonthEnd(1)
            ).to_period("M").to_timestamp("M")

            row = {
                "prediction_date": pred_date,
                "info_date": info_date,
                "factor": factor,
                "prediction": float(pred_value),
                "realized_return": (
                    float(returns.loc[pred_date, factor])
                    if pred_date in returns.index and pd.notna(returns.loc[pred_date, factor])
                    else np.nan
                ),
                "pi": np.nan,
                "sigma": np.nan,
                "z_pred": np.nan,
                "z_real": np.nan,
                "calibration_x": None,
                "calibration_x_value": np.nan,
                "calibration_score": np.nan,
                "gamma": np.nan,
                "view": np.nan,
                "calibration_method": None,
                "calibration_target": None,
                "confidence_transform": None,
                "confidence_transform_k": np.nan,
                "calibration_training_start": pd.NaT,
                "calibration_training_end": pd.NaT,
                "calibration_n_obs": np.nan,
                "strictly_prior": np.nan,
                "status": None,
            }

            if info_date not in pi_df.index or info_date not in sigma_df.index:
                row["status"] = "equilibrium_date_unavailable"
                detail_rows.append(row)
                continue

            pi_t = pi_df.loc[info_date, factor]
            sigma_t = sigma_df.loc[info_date, factor]
            row["pi"] = pi_t
            row["sigma"] = sigma_t
            if pd.isna(pi_t) or pd.isna(sigma_t) or sigma_t == 0:
                row["status"] = "equilibrium_stats_unavailable"
                detail_rows.append(row)
                continue

            z_pred = (pred_value - pi_t) / sigma_t
            row["z_pred"] = z_pred
            if pred_date in returns.index and pd.notna(returns.loc[pred_date, factor]):
                row["z_real"] = (returns.loc[pred_date, factor] - pi_t) / sigma_t

            cal_fn = factor_functions.get(pred_date, None)
            if cal_fn is None:
                row["status"] = "calibration_function_unavailable"
                detail_rows.append(row)
                continue

            calibration_x = _normalize_calibration_x_gen(
                cal_fn.metadata.get("calibration_x", metadata.get("calibration_x", "signed"))
            )
            x_value = z_pred if calibration_x == "signed" else abs(z_pred)
            score = cal_fn(x_value)
            gamma = cal_fn.to_confidence(score)
            if clip_gamma and pd.notna(gamma):
                gamma = float(np.clip(gamma, 0.0, 1.0))
            view = pi_t + gamma * (pred_value - pi_t) if pd.notna(gamma) else np.nan

            training_start = cal_fn.metadata.get("training_start", pd.NaT)
            training_end = cal_fn.metadata.get("training_end", pd.NaT)
            strictly_prior = bool(pd.isna(training_end) or pd.Timestamp(training_end) < pred_date)

            views_df.loc[pred_date, factor] = view
            gamma_df.loc[pred_date, factor] = gamma

            row.update({
                "calibration_x": calibration_x,
                "calibration_x_value": x_value,
                "calibration_score": score,
                "gamma": gamma,
                "view": view,
                "calibration_method": cal_fn.method,
                "calibration_target": cal_fn.calibration_target,
                "confidence_transform": cal_fn.confidence_transform,
                "confidence_transform_k": cal_fn.confidence_transform_k,
                "calibration_training_start": training_start,
                "calibration_training_end": training_end,
                "calibration_n_obs": cal_fn.metadata.get("n_training_obs", len(cal_fn.x_train)),
                "strictly_prior": strictly_prior,
                "status": "ok" if strictly_prior else "timing_violation",
            })
            detail_rows.append(row)

    details_df = pd.DataFrame(detail_rows)
    if not details_df.empty:
        details_df = details_df.sort_values(["factor", "prediction_date"]).reset_index(drop=True)

    return views_df, gamma_df, details_df


# ============================================================
# 9. Pooled equilibrium-relative forecast evaluation
# ============================================================

def pooled_bl_forecast_evaluation_gen(
    predictions_df,
    ff6_df_rel,
    equilibrium_data,
    equilibrium_label=None,
    factors=None,
    start=None,
    end=None,
    n_quantiles=10,
    drop_zero_signs=True,
):
    """
    Evaluate pooled out-of-sample forecasts in raw-return and
    Black-Litterman equilibrium-relative space.

    This function extends ``pooled_rmse_vs_realized_std`` by evaluating the
    forecast relative to the progressive equilibrium mean and volatility.
    Predictions are indexed by realized return month ``t+1`` and are compared
    with equilibrium statistics known at the previous month-end ``t``:

        z_pred,t+1 = (r_hat_{t+1} - Pi_t) / sigma_t
        z_real,t+1 = (r_{t+1}     - Pi_t) / sigma_t

    ``Pi_t`` and ``sigma_t`` are computed using only information available
    through month ``t``.  Pi_t and sigma_t are retrieved from the selected
    precomputed generalized equilibrium/covariance specification.

    Returned metrics, in column order
    ---------------------------------
    IC_z
        Pearson Information Coefficient between ``z_pred`` and ``z_real``.

    IC
        Safe Pearson Information Coefficient between raw predicted and
        realized returns.

    rank_IC
        Spearman rank correlation between raw predicted and realized returns.

    bias
        Mean raw forecast error, ``mean(predicted - realized)``.

    rmse
        Root Mean Squared Error of raw predicted returns relative to realized
        returns.

    realized_std
        Sample standard deviation of the aligned realized raw returns, using
        ``ddof=1``.

    rmse_over_realized_std
        Scale-free raw-return forecast error, ``rmse / realized_std``. Values
        below 1 indicate that RMSE is smaller than the realized return
        volatility over the same aligned observations.

    corr_pred_real
        Ordinary Pearson correlation between raw predicted and realized
        returns. It is normally numerically identical to ``IC`` but is kept as
        an explicit descriptive alias.

    DA_centered
        Equilibrium-relative directional accuracy minus 0.5.

    DP_BL
        Black-Litterman directional payoff,
        ``mean(sign(z_pred) * z_real)``.

    mean_zpred_times_zreal
        Mean product ``mean(z_pred * z_real)``. Unlike ``DP_BL``, this metric
        also uses the magnitude of the predicted standardized signal.

    corr_zpred_zreal
        Pearson correlation between ``z_pred`` and ``z_real``. It is the same
        underlying statistic as ``IC_z`` but is retained as an explicit alias.

    R2_z
        Coefficient of determination in z-space:

            1 - sum((z_real-z_pred)^2) / sum((z_real-mean(z_real))^2)

    decile_01_mean_abs_zreal ... decile_10_mean_abs_zreal
        Mean ``abs(z_real)`` in ascending quantiles of ``abs(z_pred)``. These
        columns form the requested monotonicity profile. If duplicate signal
        strengths prevent ten unique cuts, some high-numbered columns remain
        NaN.

    decile_monotonicity_spearman
        Spearman correlation between quantile number and mean ``abs(z_real)``.

    decile_monotonicity_increase_fraction
        Fraction of adjacent quantile means that are non-decreasing.

    n_obs
        Number of aligned observations used.

    Parameters
    ----------
    predictions_df : DataFrame
        Raw predicted returns indexed by realized return month. Columns must be
        factor names. Select one half-life level before calling if the input has
        MultiIndex columns.

    ff6_df_rel : DataFrame
        Raw realized factor or factor-spread returns.

    equilibrium_data : dict
        Precomputed generalized equilibrium/covariance bundle.

    equilibrium_label : str or None
        Label selecting the Pi_t / Sigma_t specification.

    factors : sequence or None
        Factors to evaluate. Defaults to the common prediction/return columns.

    start, end : date-like or None
        Inclusive bounds applied to prediction dates.

    n_quantiles : int, default 10
        Number of ascending ``abs(z_pred)`` quantiles.

    drop_zero_signs : bool, default True
        Exclude zero standardized signs from directional accuracy. ``DP_BL``
        still uses all valid observations, with ``sign(0)=0``.

    Returns
    -------
    summary_df : DataFrame
        One row per factor with the metrics documented above.
    """
    pred = _month_end_index(predictions_df).astype(float)
    real = _month_end_index(ff6_df_rel).astype(float)

    if isinstance(pred.columns, pd.MultiIndex):
        raise ValueError(
            "predictions_df has MultiIndex columns. Select one half-life label "
            "first, for example predictions_df[label]."
        )

    if start is not None:
        start = pd.Timestamp(start).to_period("M").to_timestamp("M")
        pred = pred.loc[pred.index >= start]
    if end is not None:
        end = pd.Timestamp(end).to_period("M").to_timestamp("M")
        pred = pred.loc[pred.index <= end]

    if factors is None:
        factors = list(pred.columns.intersection(real.columns))
    else:
        factors = [f for f in factors if f in pred.columns and f in real.columns]

    if not factors:
        raise ValueError("No common factors were found between predictions_df and ff6_df_rel.")

    n_quantiles = int(n_quantiles)
    if n_quantiles < 2:
        raise ValueError("n_quantiles must be at least 2.")

    # Compute the full historical equilibrium series before restricting the
    # evaluation period, preserving all information available before `start`.
    equilibrium_spec = _get_equilibrium_spec_gen(equilibrium_data, equilibrium_label)
    if equilibrium_label is None:
        equilibrium_label = equilibrium_spec.get("label")
    pi_df, sigma_df = compute_equilibrium_stats_gen(
        equilibrium_data=equilibrium_data,
        equilibrium_label=equilibrium_label,
        factor_cols=factors,
    )

    rows = []
    q_width = max(2, len(str(n_quantiles)))

    for factor in factors:
        z_df = compute_prediction_z_scores_gen(
            predicted_returns=pred[factor].dropna(),
            realized_returns=real[factor],
            pi=pi_df[factor],
            sigma=sigma_df[factor],
        )
        z_df = z_df.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["pred", "real", "z_pred", "z_real"]
        )

        if z_df.empty:
            row = {
                "factor": factor,
                "IC_z": np.nan,
                "IC": np.nan,
                "rank_IC": np.nan,
                "bias": np.nan,
                "rmse": np.nan,
                "realized_std": np.nan,
                "rmse_over_realized_std": np.nan,
                "corr_pred_real": np.nan,
                "DA_centered": np.nan,
                "DP_BL": np.nan,
                "mean_zpred_times_zreal": np.nan,
                "corr_zpred_zreal": np.nan,
                "R2_z": np.nan,
            }
            for q in range(1, n_quantiles + 1):
                row[f"decile_{q:0{q_width}d}_mean_abs_zreal"] = np.nan
            row["decile_monotonicity_spearman"] = np.nan
            row["decile_monotonicity_increase_fraction"] = np.nan
            row["n_obs"] = 0
            rows.append(row)
            continue

        raw_pred = z_df["pred"].astype(float)
        raw_real = z_df["real"].astype(float)
        z_pred = z_df["z_pred"].astype(float)
        z_real = z_df["z_real"].astype(float)

        ic_z = _safe_corr_gen(z_pred, z_real)
        ic_raw = _safe_ic(raw_pred, raw_real)
        rank_ic = raw_pred.corr(raw_real, method="spearman") if len(z_df) >= 2 else np.nan
        bias = float((raw_pred - raw_real).mean())
        rmse = float(np.sqrt(np.mean((raw_pred - raw_real) ** 2)))
        realized_std = float(raw_real.std(ddof=1)) if len(raw_real) >= 2 else np.nan
        rmse_over_realized_std = (
            rmse / realized_std
            if pd.notna(realized_std) and realized_std > 0
            else np.nan
        )
        corr_raw = _safe_corr_gen(raw_pred, raw_real)

        sign_mask = z_pred.notna() & z_real.notna()
        if drop_zero_signs:
            sign_mask &= (z_pred != 0) & (z_real != 0)
        da = (
            float((np.sign(z_pred[sign_mask]) == np.sign(z_real[sign_mask])).mean())
            if sign_mask.any()
            else np.nan
        )
        da_centered = da - 0.5 if pd.notna(da) else np.nan

        dp_bl = float((np.sign(z_pred) * z_real).mean())
        mean_product = float((z_pred * z_real).mean())
        corr_z = _safe_corr_gen(z_pred, z_real)

        ss_res = float(((z_real - z_pred) ** 2).sum())
        ss_tot = float(((z_real - z_real.mean()) ** 2).sum())
        r2_z = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

        quantile_means = pd.Series(dtype=float)
        q_data = pd.DataFrame({
            "abs_z_pred": z_pred.abs(),
            "abs_z_real": z_real.abs(),
        }).dropna()
        if not q_data.empty:
            try:
                q_data["quantile"] = pd.qcut(
                    q_data["abs_z_pred"],
                    q=n_quantiles,
                    labels=False,
                    duplicates="drop",
                )
                q_data = q_data.dropna(subset=["quantile"])
                q_data["quantile"] = q_data["quantile"].astype(int) + 1
                quantile_means = (
                    q_data.groupby("quantile")["abs_z_real"].mean().sort_index()
                )
            except ValueError:
                quantile_means = pd.Series(dtype=float)

        row = {
            "factor": factor,
            "IC_z": ic_z,
            "IC": ic_raw,
            "rank_IC": rank_ic,
            "bias": bias,
            "rmse": rmse,
            "realized_std": realized_std,
            "rmse_over_realized_std": rmse_over_realized_std,
            "corr_pred_real": corr_raw,
            "DA_centered": da_centered,
            "DP_BL": dp_bl,
            "mean_zpred_times_zreal": mean_product,
            "corr_zpred_zreal": corr_z,
            "R2_z": r2_z,
        }

        for q in range(1, n_quantiles + 1):
            row[f"decile_{q:0{q_width}d}_mean_abs_zreal"] = float(
                quantile_means.get(q, np.nan)
            )

        valid_q = quantile_means.dropna()
        if len(valid_q) >= 2:
            q_number = pd.Series(np.arange(1, len(valid_q) + 1), dtype=float)
            q_mean = pd.Series(valid_q.to_numpy(dtype=float))
            row["decile_monotonicity_spearman"] = q_number.corr(
                q_mean, method="spearman"
            )
            row["decile_monotonicity_increase_fraction"] = float(
                np.mean(np.diff(q_mean.to_numpy()) >= 0)
            )
        else:
            row["decile_monotonicity_spearman"] = np.nan
            row["decile_monotonicity_increase_fraction"] = np.nan

        row["n_obs"] = int(len(z_df))
        rows.append(row)

    return pd.DataFrame(rows).set_index("factor").sort_index()


def pooled_rmse_raw_gen(
    predictions_df,
    ff6_df,
    start=None,
    end=None,
):
    """
    Compute pooled RMSE and RMSE/std(realized returns)
    for each factor.

    Parameters
    ----------
    predictions_df : DataFrame
        Predicted raw returns.
    ff6_df : DataFrame
        Realized factor returns.
    start, end : str or None
        Optional evaluation period.

    Returns
    -------
    DataFrame
        Index = factor
        Columns:
            rmse
            realized_std
            rmse_over_std
            n_obs
    """

    pred = predictions_df.copy()
    real = ff6_df[pred.columns].copy()

    if start is not None:
        pred = pred.loc[start:]
        real = real.loc[start:]

    if end is not None:
        pred = pred.loc[:end]
        real = real.loc[:end]

    rows = []

    for factor in pred.columns:

        df = pd.concat(
            [pred[factor], real[factor]],
            axis=1,
            keys=["pred", "real"],
        ).dropna()

        rmse = np.sqrt(
            np.mean((df["pred"] - df["real"]) ** 2)
        )

        realized_std = df["real"].std(ddof=1)

        rows.append(
            {
                "factor": factor,
                "rmse": rmse,
                "realized_std": realized_std,
                "rmse_over_std": rmse / realized_std,
                "n_obs": len(df),
            }
        )

    return (
        pd.DataFrame(rows)
        .set_index("factor")
        .sort_index()
    )


def compare_raw_vs_calibrated_metrics_gen(
    raw_metrics_df,
    calibrated_metrics_df,
):
    """
    Compare selected pooled forecast metrics before and after view calibration.

    Parameters
    ----------
    raw_metrics_df : DataFrame
        Output from ``pooled_bl_forecast_evaluation_gen`` for raw RF predictions.

    calibrated_metrics_df : DataFrame
        Output from ``pooled_bl_forecast_evaluation_gen`` for confidence-calibrated
        views.

    Returns
    -------
    comparison_df : DataFrame
        DataFrame with three top-level column groups:

            Raw RF
            Calibrated Views
            Change

        ``Change`` is computed as calibrated minus raw. A negative change is
        favorable for ``rmse_over_realized_std``. Positive changes are
        generally favorable for ``R2_z``, ``DP_BL``, ``IC``, ``IC_z``, and
        ``DA_centered``. Only rows present in both input DataFrames are used.
    """
    selected_metrics = [
        "rmse_over_realized_std",
        "R2_z",
        "DP_BL",
        "IC",
        "IC_z",
        "DA_centered",
    ]

    missing_raw = [
        metric for metric in selected_metrics
        if metric not in raw_metrics_df.columns
    ]
    missing_calibrated = [
        metric for metric in selected_metrics
        if metric not in calibrated_metrics_df.columns
    ]

    if missing_raw:
        raise KeyError(f"Missing columns in raw_metrics_df: {missing_raw}")
    if missing_calibrated:
        raise KeyError(
            "Missing columns in calibrated_metrics_df: "
            f"{missing_calibrated}"
        )

    common_index = raw_metrics_df.index.intersection(
        calibrated_metrics_df.index
    )

    raw = raw_metrics_df.loc[common_index, selected_metrics].copy()
    calibrated = calibrated_metrics_df.loc[
        common_index, selected_metrics
    ].copy()
    change = calibrated - raw

    return pd.concat(
        {
            "Raw RF": raw,
            "Calibrated Views": calibrated,
            "Change": change,
        },
        axis=1,
    )

