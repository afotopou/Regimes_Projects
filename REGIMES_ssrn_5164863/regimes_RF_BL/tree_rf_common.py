"""
Common utilities for tree / random-forest walk-forward factor models.

This module contains functions that are unchanged between the original
DecisionTreeRegressor pipeline and the RandomForestRegressor pipeline.

Unchanged / common functions
----------------------------
- _month_end_index
- _safe_ic
- _effective_sample_size
- create_ff6_df_rel
- compute_target_average_df
- save_walkforward_recovery_workbook
- read_walkforward_recovery_workbook
- plot_walkforward_tree_results
- save_tree_half_life_results_to_excel
- read_tree_half_life_results_from_excel
- half_life_from_label
- compare_prediction_sign_to_realized
- prediction_percent_difference_vs_realized
- prediction_percent_difference_vs_target_by_label
- compare_prediction_sign_to_target_by_label
"""

import os
import re
import numpy as np
import pandas as pd


# ============================================================
# 0. Utilities
# ============================================================

def _month_end_index(df):
    """
    Convert a DataFrame index to month-end timestamps and sort by date.

    Parameters
    ----------
    df : DataFrame
        Input dataframe with a date-like index.

    Returns
    -------
    out : DataFrame
        Copy of df with month-end DatetimeIndex.
    """
    out = df.copy()
    out.index = pd.to_datetime(out.index).to_period("M").to_timestamp("M")
    return out.sort_index()


def _safe_ic(y_pred, y_real):
    """
    Compute a safe Pearson Information Coefficient.

    Returns NaN when there are too few observations, non-finite values,
    or effectively zero variance in either series.
    """
    df = pd.DataFrame({
        "pred": pd.Series(y_pred),
        "real": pd.Series(y_real),
    }).dropna()

    if len(df) < 3:
        return np.nan

    pred = df["pred"].astype(float)
    real = df["real"].astype(float)

    if not np.isfinite(pred).all() or not np.isfinite(real).all():
        return np.nan

    pred_std = pred.std(ddof=1)
    real_std = real.std(ddof=1)

    if (
        pd.isna(pred_std)
        or pd.isna(real_std)
        or pred_std <= 1e-12
        or real_std <= 1e-12
    ):
        return np.nan

    return np.corrcoef(pred, real)[0, 1]


def _effective_sample_size(weights):
    """
    Compute Kish effective sample size for a vector of sample weights.

    ESS = (sum w)^2 / sum(w^2)
    """
    weights = pd.Series(weights).dropna()
    if len(weights) == 0:
        return np.nan
    denom = np.sum(weights ** 2)
    if denom == 0:
        return np.nan
    return (weights.sum() ** 2) / denom


# ============================================================
# 1. Create FF-plus-spread target dataframe
# ============================================================

from itertools import combinations
import pandas as pd


def create_ff6_df_rel(
    ff6_df,
    spread_definitions=None,
    factor_cols=None,
    rf_col="RF",
    create_all_cross_spreads=False,
    include_reverse_spreads=False,
    separator="_minus_",
):
    """
    Create the FF factor-return DataFrame used by the tree/RF/BL pipeline.

    Purpose
    -------
    Start from the original Fama-French return DataFrame and return:

    1. the original factor columns, excluding the risk-free-rate column; and
    2. selected relative-factor spreads constructed internally.

    A spread named ``A_minus_B`` is defined as:

        spread[A_minus_B] = ff6_df[A] - ff6_df[B]

    This avoids requiring the caller to build a separate ``spreads_df`` before
    calling the function.

    Parameters
    ----------
    ff6_df : pandas.DataFrame
        Original FF factor-return DataFrame. The index is converted to
        month-end timestamps and sorted.

    spread_definitions : mapping or None
        Definitions of the relative spreads to construct.

        Supported forms
        ---------------

        Explicit output name mapped to a two-element tuple::

            {
                "HML_minus_CMA": ("HML", "CMA"),
                "MOM_minus_SMB": ("MOM", "SMB"),
            }

        The resulting columns are:

            HML_minus_CMA = HML - CMA
            MOM_minus_SMB = MOM - SMB

        A mapping value may also be a dictionary of coefficients for a more
        general linear spread::

            {
                "HML_minus_CMA": {
                    "HML": 1.0,
                    "CMA": -1.0,
                },
                "Value_quality_combo": {
                    "HML": 0.5,
                    "RMW": 0.5,
                    "CMA": -1.0,
                },
            }

        If None, no explicitly defined spreads are added unless
        ``create_all_cross_spreads=True``.

    factor_cols : sequence of str or None
        Original factor columns to retain and, when requested, use for
        all cross-spread construction.

        If None, all columns except ``rf_col`` are used.

    rf_col : str, default "RF"
        Risk-free-rate column to exclude from the returned DataFrame.

    create_all_cross_spreads : bool, default False
        If True, create every unique pairwise spread from ``factor_cols``.

        For factors [A, B, C], the default unique spreads are:

            A_minus_B
            A_minus_C
            B_minus_C

        The direction follows the order of ``factor_cols``.

    include_reverse_spreads : bool, default False
        Used only when ``create_all_cross_spreads=True``.

        If True, both directions are created:

            A_minus_B
            B_minus_A

        Normally this should remain False because the reverse spread is exactly
        the negative of the first and adds no independent information.

    separator : str, default "_minus_"
        Separator used in automatically generated spread names.

    Returns
    -------
    ff6_df_rel : pandas.DataFrame
        Month-end-indexed DataFrame containing the selected original factors
        and the constructed relative spreads.

    Examples
    --------
    Selected spreads::

        ff6_df_rel = create_ff6_df_rel(
            ff6_df=ff6_df,
            spread_definitions={
                "HML_minus_CMA": ("HML", "CMA"),
            },
        )

    Several explicitly named spreads::

        ff6_df_rel = create_ff6_df_rel(
            ff6_df=ff6_df,
            spread_definitions={
                "HML_minus_CMA": ("HML", "CMA"),
                "MOM_minus_SMB": ("MOM", "SMB"),
            },
        )

    All unique cross-factor spreads::

        ff6_df_rel = create_ff6_df_rel(
            ff6_df=ff6_df,
            factor_cols=[
                "MKT_RF",
                "SMB",
                "HML",
                "RMW",
                "CMA",
                "MOM",
            ],
            create_all_cross_spreads=True,
        )
    """

    ff6 = ff6_df.copy()
    ff6.index = (
        pd.to_datetime(ff6.index)
        .to_period("M")
        .to_timestamp("M")
    )
    ff6 = ff6.sort_index()

    if factor_cols is None:
        factor_cols = [
            column
            for column in ff6.columns
            if column != rf_col
        ]
    else:
        factor_cols = list(factor_cols)

    missing_factors = [
        factor
        for factor in factor_cols
        if factor not in ff6.columns
    ]

    if missing_factors:
        raise KeyError(
            f"Factors missing from ff6_df: {missing_factors}"
        )

    output = ff6.loc[:, factor_cols].copy()

    definitions = dict(spread_definitions or {})

    # ---------------------------------------------------------
    # Generate all unique pairwise spreads if requested.
    # ---------------------------------------------------------
    if create_all_cross_spreads:
        for left, right in combinations(factor_cols, 2):
            spread_name = f"{left}{separator}{right}"

            if spread_name in definitions:
                raise ValueError(
                    f"Automatically generated spread {spread_name!r} "
                    "conflicts with an explicit spread definition."
                )

            definitions[spread_name] = (left, right)

            if include_reverse_spreads:
                reverse_name = f"{right}{separator}{left}"

                if reverse_name in definitions:
                    raise ValueError(
                        f"Automatically generated spread {reverse_name!r} "
                        "conflicts with an explicit spread definition."
                    )

                definitions[reverse_name] = (right, left)

    # ---------------------------------------------------------
    # Construct explicitly requested or generated spreads.
    # ---------------------------------------------------------
    for spread_name, specification in definitions.items():

        if spread_name in output.columns:
            raise ValueError(
                f"Spread name {spread_name!r} already exists in the "
                "original factor columns."
            )

        # Simple pair: ("HML", "CMA")
        if (
            isinstance(specification, (tuple, list))
            and len(specification) == 2
        ):
            left, right = specification

            missing = [
                factor
                for factor in (left, right)
                if factor not in ff6.columns
            ]

            if missing:
                raise KeyError(
                    f"Spread {spread_name!r} references missing "
                    f"factors: {missing}"
                )

            output[spread_name] = (
                ff6[left].astype(float)
                - ff6[right].astype(float)
            )

        # General linear combination:
        # {"HML": 1.0, "CMA": -1.0}
        elif isinstance(specification, dict):

            if not specification:
                raise ValueError(
                    f"Spread {spread_name!r} has an empty "
                    "coefficient definition."
                )

            missing = [
                factor
                for factor in specification
                if factor not in ff6.columns
            ]

            if missing:
                raise KeyError(
                    f"Spread {spread_name!r} references missing "
                    f"factors: {missing}"
                )

            spread = pd.Series(
                0.0,
                index=ff6.index,
                dtype=float,
            )

            for factor, coefficient in specification.items():
                spread = (
                    spread
                    + float(coefficient)
                    * ff6[factor].astype(float)
                )

            output[spread_name] = spread

        else:
            raise TypeError(
                f"Invalid definition for spread {spread_name!r}. "
                "Use a two-element tuple/list or a coefficient dictionary."
            )

    return output.sort_index()



    
# ============================================================
# 2. Smooth targets with expanding average or EWMA
# ============================================================

def compute_target_average_df(returns_df, half_life=None, min_periods=12):
    """
    Compute smoothed return targets.

    If half_life is None, uses an expanding historical average.
    If half_life is numeric, uses an EWMA average with that half-life.

    Timing convention
    -----------------
    The model function uses X_t -> target_{t+1}; therefore this dataframe
    is shifted forward inside the modeling function, not here.

    Parameters
    ----------
    returns_df : DataFrame
        Returns or spread returns to smooth.

    half_life : None or number
        EWMA half-life. If None, use expanding average.

    min_periods : int
        Minimum historical observations required before producing a target.

    Returns
    -------
    target_df : DataFrame
        Smoothed target returns.
    """
    df = _month_end_index(returns_df)

    if half_life is None:
        target_df = df.expanding(min_periods=min_periods).mean()
    else:
        target_df = df.ewm(
            halflife=half_life,
            min_periods=min_periods,
            adjust=False,
        ).mean()

    return target_df


# ============================================================
# Recovery save/read: one workbook per half-life
# ============================================================

def save_walkforward_recovery_workbook(
    output_file,
    predictions_df,
    results_df,
    diag_df,
    grid_results_df,
    param_summary_df,
    best_params_df,
    timing_df,
    metadata=None,
):
    """
    Save cumulative walk-forward outputs to one Excel recovery workbook.

    The same function is used by tree and random-forest pipelines.
    """
    directory = os.path.dirname(output_file)
    if directory:
        os.makedirs(directory, exist_ok=True)

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        predictions_df.to_excel(writer, sheet_name="predictions")
        results_df.to_excel(writer, sheet_name="results")
        diag_df.to_excel(writer, sheet_name="diagnostics", index=False)
        grid_results_df.to_excel(writer, sheet_name="grid_results", index=False)
        param_summary_df.to_excel(writer, sheet_name="param_summary", index=False)
        best_params_df.to_excel(writer, sheet_name="best_params")
        timing_df.to_excel(writer, sheet_name="timing", index=False)

        if metadata is not None:
            pd.DataFrame([metadata]).to_excel(
                writer,
                sheet_name="metadata",
                index=False,
            )

    print(f"Recovery workbook saved: {output_file}")


def read_walkforward_recovery_workbook(input_file):
    """
    Read a recovery workbook saved by save_walkforward_recovery_workbook().
    """
    predictions_df = pd.read_excel(
        input_file,
        sheet_name="predictions",
        index_col=0,
        parse_dates=True,
    )

    results_df = pd.read_excel(
        input_file,
        sheet_name="results",
        index_col=[0, 1],
        parse_dates=["final_test_end"],
    )

    diag_df = pd.read_excel(
        input_file,
        sheet_name="diagnostics",
        parse_dates=["date_T", "predicted_return_date"],
    )

    grid_results_df = pd.read_excel(input_file, sheet_name="grid_results")
    param_summary_df = pd.read_excel(input_file, sheet_name="param_summary")

    best_params_df = pd.read_excel(
        input_file,
        sheet_name="best_params",
        index_col=[0, 1],
    )

    timing_df = pd.read_excel(input_file, sheet_name="timing")

    try:
        metadata_df = pd.read_excel(input_file, sheet_name="metadata")
    except Exception:
        metadata_df = pd.DataFrame()

    return (
        predictions_df,
        results_df,
        diag_df,
        grid_results_df,
        param_summary_df,
        best_params_df,
        timing_df,
        metadata_df,
    )


# ============================================================
# Plot results
# ============================================================

def plot_walkforward_tree_results(
    walkforward_results_df,
    metrics=("test_ic", "test_r2", "test_mse", "test_rmse"),
    factor_col="factor",
    year_col="final_test_year",
    date_col="final_test_end",
    half_life_col="half_life_label",
    title_prefix="Walk-forward diagnostics",
):
    """
    Interactive Plotly chart for yearly walk-forward model results.

    Works with both the original tree outputs and the random-forest outputs.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    df = walkforward_results_df.copy()

    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index()

    if factor_col not in df.columns:
        raise ValueError(f"Could not find factor column: {factor_col}")

    if date_col not in df.columns:
        if year_col in df.columns:
            df[date_col] = pd.to_datetime(
                df[year_col].astype(int).astype(str) + "-12-31"
            )
        else:
            raise ValueError(f"Need either {date_col} or {year_col} in dataframe.")

    available_metrics = [m for m in metrics if m in df.columns]
    if len(available_metrics) == 0:
        raise ValueError(
            f"None of the requested metrics exist. Available columns: {list(df.columns)}"
        )

    factors = sorted(df[factor_col].dropna().unique())
    if len(factors) == 0:
        raise ValueError("No factors found.")

    has_half_life = half_life_col in df.columns

    fig = make_subplots(
        rows=len(available_metrics),
        cols=1,
        shared_xaxes=True,
        subplot_titles=available_metrics,
        vertical_spacing=0.08,
    )

    for factor_i, factor in enumerate(factors):
        d = df[df[factor_col] == factor].copy().sort_values(date_col)
        visible = factor_i == 0

        for row_i, metric in enumerate(available_metrics, start=1):
            if has_half_life:
                for label in sorted(d[half_life_col].dropna().unique()):
                    d_label = d[d[half_life_col] == label]
                    fig.add_trace(
                        go.Scatter(
                            x=d_label[date_col],
                            y=d_label[metric],
                            mode="lines+markers",
                            name=f"{factor} | {label} | {metric}",
                            visible=visible,
                        ),
                        row=row_i,
                        col=1,
                    )
            else:
                fig.add_trace(
                    go.Scatter(
                        x=d[date_col],
                        y=d[metric],
                        mode="lines+markers",
                        name=f"{factor} | {metric}",
                        visible=visible,
                    ),
                    row=row_i,
                    col=1,
                )

    if has_half_life:
        traces_per_factor = len(available_metrics) * df[half_life_col].dropna().nunique()
    else:
        traces_per_factor = len(available_metrics)

    buttons = []
    for factor_i, factor in enumerate(factors):
        visible = [False] * (len(factors) * traces_per_factor)
        start = factor_i * traces_per_factor
        end = start + traces_per_factor
        for j in range(start, end):
            visible[j] = True

        buttons.append(
            dict(
                label=factor,
                method="update",
                args=[
                    {"visible": visible},
                    {"title": f"{title_prefix}: {factor}"},
                ],
            )
        )

    fig.update_layout(
        title=f"{title_prefix}: {factors[0]}",
        updatemenus=[
            dict(
                buttons=buttons,
                direction="down",
                x=1.02,
                y=1.0,
                showactive=True,
            )
        ],
        height=350 * len(available_metrics),
        width=1100,
    )

    fig.update_xaxes(title_text="Final test year end", row=len(available_metrics), col=1)
    for row_i, metric in enumerate(available_metrics, start=1):
        fig.update_yaxes(title_text=metric, row=row_i, col=1)

    fig.show()


# ============================================================
# Save/read regimes input workbooks
# ============================================================

from pathlib import Path

def save_regimes_inputs_to_excel(
    output_file,
    ff6_df,
    economic_variables_final,
):
    """
    Save the input DataFrames required to start the RF/BL section.

    Workbook sheets
    ---------------
    ff6_df
        Fama-French factors, including RF if present.

    economic_variables_final
        Economic variables used for the regime-distance calculations.
    """
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        ff6_df.to_excel(
            writer,
            sheet_name="ff6_df",
            index=True,
        )

        economic_variables_final.to_excel(
            writer,
            sheet_name="economic_variables_final",
            index=True,
        )

    print(f"Saved REGIMES inputs to: {output_file.resolve()}")



def load_regimes_inputs_from_excel(input_file):
    """
    Load ff6_df and economic_variables_final from an Excel workbook.

    Both indices are restored as sorted month-end DatetimeIndex objects.

    Returns
    -------
    ff6_df : pandas.DataFrame
    economic_variables_final : pandas.DataFrame
    """
    input_file = Path(input_file)

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    ff6_df = pd.read_excel(
        input_file,
        sheet_name="ff6_df",
        index_col=0,
        parse_dates=True,
    )

    economic_variables_final = pd.read_excel(
        input_file,
        sheet_name="economic_variables_final",
        index_col=0,
        parse_dates=True,
    )

    for df in (ff6_df, economic_variables_final):
        df.index = (
            pd.to_datetime(df.index)
            .to_period("M")
            .to_timestamp("M")
        )
        df.sort_index(inplace=True)

    print(f"Loaded REGIMES inputs from: {input_file.resolve()}")
    print(f"ff6_df shape: {ff6_df.shape}")
    print(
        "economic_variables_final shape:",
        economic_variables_final.shape,
    )

    return ff6_df, economic_variables_final
    

    

# ============================================================
# Save/read half-life result workbooks (EXCEL)
# ============================================================

def save_tree_half_life_results_to_excel(
    output_file,
    results_by_half_life,
    combined_results_df=None,
    combined_predictions_df=None,
):
    """
    Save outputs from either tree or random-forest half-life wrapper.
    """
    def safe_sheet_name(name):
        return str(name)[:31]

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        if combined_results_df is not None:
            combined_results_df.to_excel(writer, sheet_name="combined_results")

        if combined_predictions_df is not None:
            combined_predictions_df.to_excel(writer, sheet_name="combined_predictions")

        for label, obj in results_by_half_life.items():
            prefix = label.replace("historical_average", "hist_avg")
            prefix = prefix.replace("time_decay_hl_", "hl_")

            obj["results"].to_excel(writer, sheet_name=safe_sheet_name(f"{prefix}_results"))
            obj["predictions"].to_excel(writer, sheet_name=safe_sheet_name(f"{prefix}_pred"))
            obj["target_df"].to_excel(writer, sheet_name=safe_sheet_name(f"{prefix}_target"))
            obj["timing"].to_excel(writer, sheet_name=safe_sheet_name(f"{prefix}_timing"), index=False)
            obj["best_params"].to_excel(writer, sheet_name=safe_sheet_name(f"{prefix}_best"))
            obj["param_summary"].to_excel(writer, sheet_name=safe_sheet_name(f"{prefix}_paramsum"), index=False)
            obj["grid_results"].to_excel(writer, sheet_name=safe_sheet_name(f"{prefix}_grid"), index=False)
            obj["diagnostics"].to_excel(writer, sheet_name=safe_sheet_name(f"{prefix}_diag"), index=False)

    print(f"Saved results to {output_file}")


def read_tree_half_life_results_from_excel(input_file):
    """
    Read workbook saved by save_tree_half_life_results_to_excel().
    """
    xls = pd.ExcelFile(input_file)

    loaded = {
        "combined_results": None,
        "combined_predictions": None,
        "by_sheet": {},
    }

    for sheet in xls.sheet_names:
        if sheet == "combined_results":
            loaded["combined_results"] = pd.read_excel(
                input_file,
                sheet_name=sheet,
                index_col=[0, 1],
            )
        elif sheet == "combined_predictions":
            loaded["combined_predictions"] = pd.read_excel(
                input_file,
                sheet_name=sheet,
                header=[0, 1],
                index_col=0,
                parse_dates=True,
            )
        elif sheet.endswith("_results"):
            loaded["by_sheet"][sheet] = pd.read_excel(
                input_file,
                sheet_name=sheet,
                index_col=[0, 1],
            )
        elif sheet.endswith("_pred") or sheet.endswith("_target"):
            loaded["by_sheet"][sheet] = pd.read_excel(
                input_file,
                sheet_name=sheet,
                index_col=0,
                parse_dates=True,
            )
        elif sheet.endswith("_best"):
            loaded["by_sheet"][sheet] = pd.read_excel(
                input_file,
                sheet_name=sheet,
                index_col=[0, 1],
            )
        else:
            loaded["by_sheet"][sheet] = pd.read_excel(input_file, sheet_name=sheet)

    return loaded




def reconstruct_results_by_half_life(rf_loaded):
    """
    Reconstruct results_by_half_life from the dictionary returned by
    read_tree_half_life_results_from_excel().

    Notes
    -----
    The reconstruction contains the DataFrames saved to Excel. Scalar or
    non-DataFrame objects that were not written to the workbook cannot be
    restored.
    """
    by_sheet = rf_loaded["by_sheet"]

    suffix_map = {
        "_results": "results",
        "_pred": "predictions",
        "_target": "target_df",
        "_timing": "timing",
        "_best": "best_params",
        "_paramsum": "param_summary",
        "_grid": "grid_results",
        "_diag": "diagnostics",
    }

    def restore_label(prefix):
        if prefix == "hist_avg":
            return "historical_average"

        if prefix.startswith("hl_"):
            value = prefix.removeprefix("hl_")
            return f"time_decay_hl_{value}"

        return prefix

    reconstructed = {}

    # Longer suffixes should be checked first.
    ordered_suffixes = sorted(
        suffix_map,
        key=len,
        reverse=True,
    )

    for sheet_name, dataframe in by_sheet.items():
        matched = False

        for suffix in ordered_suffixes:
            if sheet_name.endswith(suffix):
                prefix = sheet_name[:-len(suffix)]
                label = restore_label(prefix)
                object_key = suffix_map[suffix]

                reconstructed.setdefault(label, {})
                reconstructed[label][object_key] = dataframe

                matched = True
                break

        if not matched:
            print(
                f"Warning: sheet not assigned to a half-life case: "
                f"{sheet_name}"
            )

    return reconstructed



from pathlib import Path
import pandas as pd


def save_monthly_refit_results_to_excel(
    output_file,
    monthly_predictions_df,
    monthly_results_df,
    metadata=None,
):
    """
    Save monthly-refit RF outputs to one Excel workbook.

    Sheets
    ------
    monthly_predictions
        Monthly RF predictions. MultiIndex columns
        (half_life_label, factor) are preserved.

    monthly_results
        Monthly-refit evaluation results.

    metadata
        Optional one-row description of the run.
    """
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        monthly_predictions_df.to_excel(
            writer,
            sheet_name="monthly_predictions",
        )

        monthly_results_df.to_excel(
            writer,
            sheet_name="monthly_results",
        )

        if metadata is not None:
            pd.DataFrame([metadata]).to_excel(
                writer,
                sheet_name="metadata",
                index=False,
            )

    print(f"Saved monthly refit results to: {output_file.resolve()}")
    

def read_monthly_refit_results_from_excel(input_file):
    """
    Load monthly-refit RF outputs saved by
    save_monthly_refit_results_to_excel().
    """
    input_file = Path(input_file)

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    monthly_predictions_df = pd.read_excel(
        input_file,
        sheet_name="monthly_predictions",
        header=[0, 1],
        index_col=0,
        parse_dates=True,
    )

    monthly_results_df = pd.read_excel(
        input_file,
        sheet_name="monthly_results",
        index_col=[0, 1, 2],
    )

    try:
        metadata_df = pd.read_excel(
            input_file,
            sheet_name="metadata",
        )
    except ValueError:
        metadata_df = pd.DataFrame()

    monthly_predictions_df.index = (
        pd.to_datetime(monthly_predictions_df.index)
        .to_period("M")
        .to_timestamp("M")
    )
    monthly_predictions_df = monthly_predictions_df.sort_index()

    return (
        monthly_predictions_df,
        monthly_results_df,
        metadata_df,
    )



# ============================================================
# Save/read half-life result workbooks (PICKLE)
# ============================================================



import gzip
import pickle
from pathlib import Path


def save_rf_outputs(
    output_file,
    results_by_half_life,
    combined_results_df,
    combined_predictions_df,
    monthly_predictions_df=None,
    monthly_results_df=None,
):
    """
    Save RF training and optional monthly-refit outputs in one
    gzip-compressed pickle file.
    """
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "results_by_half_life": results_by_half_life,
        "combined_results_df": combined_results_df,
        "combined_predictions_df": combined_predictions_df,
    }

    if monthly_predictions_df is not None:
        payload["monthly_predictions_df"] = monthly_predictions_df

    if monthly_results_df is not None:
        payload["monthly_results_df"] = monthly_results_df

    with gzip.open(output_file, "wb", compresslevel=6) as handle:
        pickle.dump(
            payload,
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    print(f"Saved compressed RF outputs to: {output_file.resolve()}")


def load_rf_outputs(input_file):
    """
    Load RF training and optional monthly-refit outputs from a
    gzip-compressed pickle file.
    """
    input_file = Path(input_file)

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    with gzip.open(input_file, "rb") as handle:
        payload = pickle.load(handle)

    print(f"Loaded RF outputs from: {input_file.resolve()}")

    return payload

    
# ============================================================
# Analysis helpers
# ============================================================

def half_life_from_label(label):
    """
    Convert result label into half_life.

    Examples
    --------
    "no_time_decay" -> None
    "time_decay_hl_120"         -> 120
    "time_decay_hl_240"         -> 240
    """
    if label == "no_time_decay":
        return None

    match = re.search(r"time_decay_hl_(\d+)", label) 
    if match is None:
        raise ValueError(f"Cannot infer half-life from label: {label}")

    return int(match.group(1))


def compare_prediction_sign_to_realized(predictions_df, realized_df, drop_zero=True):
    """
    Compare sign of predicted returns to sign of realized returns.
    """
    pred = predictions_df.copy()
    real = realized_df.copy()

    pred.index = pd.to_datetime(pred.index).to_period("M").to_timestamp("M")
    real.index = pd.to_datetime(real.index).to_period("M").to_timestamp("M")

    common_idx = pred.index.intersection(real.index)
    common_cols = pred.columns.intersection(real.columns)

    pred = pred.loc[common_idx, common_cols]
    real = real.loc[common_idx, common_cols]

    pred_sign = np.sign(pred)
    real_sign = np.sign(real)

    if drop_zero:
        valid = (pred_sign != 0) & (real_sign != 0)
    else:
        valid = pred_sign.notna() & real_sign.notna()

    match = (pred_sign == real_sign).where(valid)

    pieces = []
    for factor in common_cols:
        tmp = pd.DataFrame({
            (factor, "predicted_sign"): pred_sign[factor],
            (factor, "realized_sign"): real_sign[factor],
            (factor, "match"): match[factor],
        })
        pieces.append(tmp)

    sign_comparison_df = pd.concat(pieces, axis=1)
    sign_comparison_df.columns = pd.MultiIndex.from_tuples(
        sign_comparison_df.columns,
        names=["factor", "field"],
    )

    rows = []
    for factor in common_cols:
        m = match[factor].dropna().astype(bool)

        n_obs = len(m)
        n_correct = int(m.sum()) if n_obs else 0
        n_wrong = int(n_obs - n_correct) if n_obs else 0
        
        rows.append({
            "factor": factor,
            "n_obs": n_obs,
            "directional_accuracy": n_correct / n_obs if n_obs else np.nan,
            "n_correct": n_correct,
            "n_wrong": n_wrong,
        })

    summary_df = pd.DataFrame(rows).set_index("factor").sort_index()
    return sign_comparison_df, summary_df


def prediction_percent_difference_vs_realized(
    predictions_df,
    realized_df,
    denominator="realized",
    multiply_by_100=True,
):
    """
    Compute percent difference between predicted and realized returns.

    denominator options
    -------------------
    "realized"    : (predicted - realized) / abs(realized)
    "predicted"   : (predicted - realized) / abs(predicted)
    "average_abs" : (predicted - realized) / ((abs(predicted)+abs(realized))/2)
    "target"      : alias for "realized", used when realized_df is a target dataframe
    """
    pred = predictions_df.copy()
    real = realized_df.copy()

    pred.index = pd.to_datetime(pred.index).to_period("M").to_timestamp("M")
    real.index = pd.to_datetime(real.index).to_period("M").to_timestamp("M")

    pred = pred.sort_index()
    real = real.sort_index()

    common_idx = pred.index.intersection(real.index)
    common_cols = pred.columns.intersection(real.columns)

    pred = pred.loc[common_idx, common_cols]
    real = real.loc[common_idx, common_cols]

    if denominator in ("realized", "target"):
        denom = real.abs()
    elif denominator == "predicted":
        denom = pred.abs()
    elif denominator == "average_abs":
        denom = (pred.abs() + real.abs()) / 2
    else:
        raise ValueError(
            "denominator must be 'realized', 'target', 'predicted', or 'average_abs'."
        )

    pct_diff_df = (pred - real) / denom
    pct_diff_df = pct_diff_df.replace([np.inf, -np.inf], np.nan)

    if multiply_by_100:
        pct_diff_df = pct_diff_df * 100

    abs_pct_diff_df = pct_diff_df.abs()

    summary_df = abs_pct_diff_df.describe().T
    summary_df.index.name = "factor"
    summary_df = summary_df.rename(
        columns={
            "mean": "mean_abs_pct_diff",
            "50%": "median_abs_pct_diff",
            "std": "std_abs_pct_diff",
            "min": "min_abs_pct_diff",
            "max": "max_abs_pct_diff",
        }
    )

    return pct_diff_df, abs_pct_diff_df, summary_df


def prediction_percent_difference_vs_target_by_label(
    results_by_half_life,
    label,
    ff6_df_rel,
    denominator="target",
    multiply_by_100=True,

):
    """
    Compare predictions to raw realized returns.

    Current methodology:
        X_t -> raw r_{t+1}

    """
    predictions_df = results_by_half_life[label]["predictions"]

    return prediction_percent_difference_vs_realized(
        predictions_df=predictions_df,
        realized_df=ff6_df_rel,
        denominator=denominator,
        multiply_by_100=multiply_by_100,
    )

    


def compare_prediction_sign_to_target_by_label(
    results_by_half_life,
    label,
    ff6_df_rel,
    drop_zero=True,

):
    """
    Compare prediction sign to raw realized return sign.

    Current methodology:
        X_t -> raw r_{t+1}

    """
    predictions_df = results_by_half_life[label]["predictions"]

    return compare_prediction_sign_to_realized(
        predictions_df=predictions_df,
        realized_df=ff6_df_rel,
        drop_zero=drop_zero,
    )



import numpy as np
import pandas as pd


def summarize_walkforward_factor_stats(
    combined_results_df,
    combined_predictions_df,
    ff6_df_rel,
    group_cols=("factor",),
    exclude_zero_signs=True,
):
    """
    Summarize walk-forward RF/tree results by factor.

    Computes, per factor or per chosen grouping:
        - test IC mean/std/min/max
        - validation IC mean/std/min/max
        - test RMSE mean/std/min/max
        - validation RMSE mean/std/min/max
        - test return std mean/std/min/max
        - test RMSE / test return std mean/std/min/max
        - mean directional accuracy on final test predictions

    Notes
    -----
    For each row i:

        test_rmse_over_test_std_i =
            test_rmse_i / std(realized returns during that row's test period)

    Therefore:

        test_rmse_over_test_std_mean =
            mean of the row-level ratios

    This is not necessarily equal to:

        mean(test_rmse) / mean(test_return_std)

    Parameters
    ----------
    combined_results_df : DataFrame
        Output from run_random_forest_walkforward_for_half_lives or parallel version.

    combined_predictions_df : DataFrame
        Prediction DataFrame with columns either:
            MultiIndex: (half_life_label, factor)
            or single-level factor columns.

    ff6_df_rel : DataFrame
        Raw realized factor/spread returns.

    group_cols : tuple
        Grouping level. Default ("factor",).
        Use ("factor", "half_life_label") if you want stats separately by half-life.

    exclude_zero_signs : bool
        If True, observations with predicted or realized zero are excluded from
        directional accuracy.

    Returns
    -------
    summary_df : DataFrame
        Aggregated statistics by group_cols.

    row_level_df : DataFrame
        Row-level diagnostics before aggregation.
    """

    results = combined_results_df.copy()

    if isinstance(results.index, pd.MultiIndex):
        results = results.reset_index()
    else:
        results = results.reset_index().rename(columns={"index": "factor"})

    if "final_test_year" not in results.columns:
        raise ValueError(
            "combined_results_df must contain final_test_year as index level or column."
        )

    results["final_test_year"] = results["final_test_year"].astype(int)

    ff6_realized = ff6_df_rel.copy()
    ff6_realized.index = pd.to_datetime(ff6_realized.index).to_period("M").to_timestamp("M")
    ff6_realized = ff6_realized.sort_index()

    rows = []

    for _, row in results.iterrows():
        factor = row["factor"]
        final_test_year = int(row["final_test_year"])
        half_life_label = row.get("half_life_label", None)

        end = pd.Timestamp(row["final_test_end"]).to_period("M").to_timestamp("M")
        start = pd.Timestamp(f"{final_test_year}-01-01").to_period("M").to_timestamp("M")

        if factor in ff6_realized.columns:
            realized_test = ff6_realized.loc[start:end, factor].dropna()
            test_return_std = realized_test.std()
        else:
            realized_test = pd.Series(dtype=float)
            test_return_std = np.nan

        if pd.notna(test_return_std) and test_return_std != 0:
            rmse_over_test_std = row["test_rmse"] / test_return_std
        else:
            rmse_over_test_std = np.nan

        directional_accuracy = np.nan

        if factor in ff6_realized.columns:
            try:
                if isinstance(combined_predictions_df.columns, pd.MultiIndex):
                    pred = combined_predictions_df[(half_life_label, factor)].dropna()
                else:
                    pred = combined_predictions_df[factor].dropna()

                pred = pred.copy()
                pred.index = pd.to_datetime(pred.index).to_period("M").to_timestamp("M")
                pred = pred.sort_index()

                pred = pred.loc[(pred.index >= start) & (pred.index <= end)]
                actual = ff6_realized.loc[pred.index, factor].dropna()

                common_idx = pred.index.intersection(actual.index)
                pred = pred.loc[common_idx]
                actual = actual.loc[common_idx]

                if exclude_zero_signs:
                    mask = (pred != 0) & (actual != 0)
                    pred = pred.loc[mask]
                    actual = actual.loc[mask]

                if len(pred) > 0:
                    directional_accuracy = (np.sign(pred) == np.sign(actual)).mean()

            except Exception:
                directional_accuracy = np.nan

        out = row.to_dict()
        out["test_period_start"] = start
        out["test_period_end"] = end

        # preferred name
        out["test_return_std"] = test_return_std

        # backward-compatible alias
        out["realized_test_std"] = test_return_std

        out["test_rmse_over_test_std"] = rmse_over_test_std
        out["test_directional_accuracy"] = directional_accuracy

        rows.append(out)

    row_level_df = pd.DataFrame(rows)

    agg_spec = {
        "test_ic": ["mean", "std", "min", "max"],
        "validation_ic": ["mean", "std", "min", "max"],
        "test_rmse": ["mean", "std", "min", "max"],
        "validation_rmse": ["mean", "std", "min", "max"],
        "test_return_std": ["mean", "std", "min", "max"],
        "test_rmse_over_test_std": ["mean", "std", "min", "max"],
        "test_directional_accuracy": ["mean", "std", "min", "max"],
    }

    summary_df = row_level_df.groupby(list(group_cols)).agg(agg_spec)

    summary_df.columns = [
        f"{col}_{stat}" for col, stat in summary_df.columns
    ]

    return summary_df, row_level_df



def pooled_rmse_vs_realized_std(
    predictions_df,
    ff6_df_rel,
    start=None,
    end=None,
):
    """
    Evaluate out-of-sample prediction accuracy over the entire evaluation period.

    For each factor, this function pools all available monthly predictions over
    the selected date range and compares them with the corresponding realized
    monthly returns.

    Unlike yearly diagnostics, this produces a single overall measure of
    predictive performance for the entire walk-forward period.

    Statistics computed
    -------------------
    n_obs
        Number of matched monthly observations.

    rmse
        Root Mean Squared Error between predicted and realized monthly returns.

            RMSE = sqrt(mean((prediction - realized)^2))

    realized_std
        Standard deviation of the realized monthly returns over the same
        evaluation period.

    rmse_over_realized_std
        Scale-free prediction error

            RMSE / realized_std

        Interpretation:

            < 1 : predictions outperform a constant-mean forecast

            = 1 : approximately equivalent to predicting the unconditional mean

            > 1 : worse than a constant-mean forecast

    ic
        Pearson Information Coefficient (correlation) between predicted and
        realized monthly returns over the full evaluation period.

    directional_accuracy
        Fraction of months for which prediction and realized return have the
        same sign.

            mean(sign(prediction) == sign(realized))

    Parameters
    ----------
    predictions_df : DataFrame
        Monthly predicted returns.

        Index:
            Monthly DatetimeIndex.

        Columns:
            Factors or factor spreads.

    ff6_df_rel : DataFrame
        Monthly realized factor returns.

        Must contain the same factor names as predictions_df.

    start : str or Timestamp, optional
        First month to include.

    end : str or Timestamp, optional
        Last month to include.

    Returns
    -------
    summary_df : DataFrame

        Indexed by factor.

        Columns:

            n_obs
            rmse
            realized_std
            rmse_over_realized_std
            ic
            directional_accuracy

    Notes
    -----
    This function evaluates prediction quality over the entire out-of-sample
    period rather than averaging yearly statistics.

    Consequently,

        rmse_over_realized_std

    is computed as

        RMSE(all months) /
        Std(realized returns over the same months)

    which is generally preferable to averaging yearly RMSE/volatility ratios.
    """

    pred = predictions_df.copy()
    real = ff6_df_rel.copy()

    pred.index = pd.to_datetime(pred.index).to_period("M").to_timestamp("M")
    real.index = pd.to_datetime(real.index).to_period("M").to_timestamp("M")

    if start is not None:
        start = pd.Timestamp(start).to_period("M").to_timestamp("M")
        pred = pred.loc[pred.index >= start]
        real = real.loc[real.index >= start]

    if end is not None:
        end = pd.Timestamp(end).to_period("M").to_timestamp("M")
        pred = pred.loc[pred.index <= end]
        real = real.loc[real.index <= end]

    common_idx = pred.index.intersection(real.index)
    common_cols = pred.columns.intersection(real.columns)

    rows = []

    for factor in common_cols:

        p = pred.loc[common_idx, factor].dropna()
        r = real.loc[common_idx, factor].dropna()

        idx = p.index.intersection(r.index)

        p = p.loc[idx]
        r = r.loc[idx]

        rmse = np.sqrt(((p - r) ** 2).mean())
        realized_std = r.std()

        rows.append({
            "factor": factor,
            "n_obs": len(idx),
            "rmse": rmse,
            "realized_std": realized_std,
            "rmse_over_realized_std":
                rmse / realized_std if realized_std != 0 else np.nan,
            "ic": p.corr(r),
            "directional_accuracy":
                (np.sign(p) == np.sign(r)).mean(),
        })

    return (
        pd.DataFrame(rows)
        .set_index("factor")
        .sort_index()
    )





import numpy as np
import pandas as pd


def prediction_strength_quantile_analysis(
    predictions_df,
    ff6_df_rel,
    factors=None,
    n_quantiles=4,
    start=None,
    end=None,
    drop_zero=True,
):
    """
    Analyze whether stronger model predictions are more useful.

    For each factor:
        1. Match predicted and realized returns by date.
        2. Compute prediction strength = abs(prediction).
        3. Split observations into quantiles of abs(prediction).
        4. Compute directional accuracy and economic directional payoff:

               mean(realized_return * sign(predicted_return))

    Interpretation
    --------------
    directional_accuracy:
        Fraction of months where sign(prediction) == sign(realized).

    directional_payoff:
        Average return from taking a unit long/short position according to
        the prediction sign.

            realized_return * sign(prediction)

        Positive means the model's sign would have made money on average.

    Returns
    -------
    quantile_summary : DataFrame
        One row per factor and prediction-strength quantile.

    matched_data : DataFrame
        Underlying matched observations.
    """

    pred = predictions_df.copy()
    real = ff6_df_rel.copy()

    pred.index = pd.to_datetime(pred.index).to_period("M").to_timestamp("M")
    real.index = pd.to_datetime(real.index).to_period("M").to_timestamp("M")

    pred = pred.sort_index()
    real = real.sort_index()

    if start is not None:
        start = pd.Timestamp(start).to_period("M").to_timestamp("M")
        pred = pred.loc[pred.index >= start]
        real = real.loc[real.index >= start]

    if end is not None:
        end = pd.Timestamp(end).to_period("M").to_timestamp("M")
        pred = pred.loc[pred.index <= end]
        real = real.loc[real.index <= end]

    if factors is None:
        factors = list(pred.columns.intersection(real.columns))

    all_obs = []
    all_summary = []

    for factor in factors:
        p = pred[factor].dropna()
        r = real[factor].dropna()

        idx = p.index.intersection(r.index)
        p = p.loc[idx]
        r = r.loc[idx]

        if drop_zero:
            mask = (p != 0) & (r != 0)
            p = p.loc[mask]
            r = r.loc[mask]

        tmp = pd.DataFrame({
            "date": p.index,
            "factor": factor,
            "predicted": p.values,
            "realized": r.values,
        })

        if tmp.empty:
            continue

        tmp["pred_sign"] = np.sign(tmp["predicted"])
        tmp["realized_sign"] = np.sign(tmp["realized"])
        tmp["prediction_strength"] = tmp["predicted"].abs()
        tmp["direction_correct"] = tmp["pred_sign"] == tmp["realized_sign"]

        tmp["directional_payoff"] = tmp["realized"] * tmp["pred_sign"]

        try:
            tmp["strength_quantile"] = pd.qcut(
                tmp["prediction_strength"],
                q=n_quantiles,
                labels=False,
                duplicates="drop",
            ) + 1
        except ValueError:
            continue

        all_obs.append(tmp)

        summary = (
            tmp.groupby("strength_quantile")
            .agg(
                n_obs=("direction_correct", "size"),
                avg_abs_prediction=("prediction_strength", "mean"),
                min_abs_prediction=("prediction_strength", "min"),
                max_abs_prediction=("prediction_strength", "max"),
                avg_prediction=("predicted", "mean"),
                avg_realized=("realized", "mean"),
                directional_accuracy=("direction_correct", "mean"),
                directional_payoff=("directional_payoff", "mean"),
                payoff_std=("directional_payoff", "std"),
            )
            .reset_index()
        )

        summary["factor"] = factor

        summary["payoff_tstat"] = (
            summary["directional_payoff"]
            / (summary["payoff_std"] / np.sqrt(summary["n_obs"]))
        )

        all_summary.append(summary)

    quantile_summary = (
        pd.concat(all_summary, ignore_index=True)
        if all_summary else pd.DataFrame()
    )

    matched_data = (
        pd.concat(all_obs, ignore_index=True)
        if all_obs else pd.DataFrame()
    )

    if not quantile_summary.empty:
        quantile_summary = quantile_summary[
            [
                "factor",
                "strength_quantile",
                "n_obs",
                "avg_abs_prediction",
                "min_abs_prediction",
                "max_abs_prediction",
                "avg_prediction",
                "avg_realized",
                "directional_accuracy",
                "directional_payoff",
                "payoff_std",
                "payoff_tstat",
            ]
        ].sort_values(["factor", "strength_quantile"])

    return quantile_summary, matched_data