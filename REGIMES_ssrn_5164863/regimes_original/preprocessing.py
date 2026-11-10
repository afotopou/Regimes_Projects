"""
regimes_original.preprocessing
==============================

Preprocessing and raw-data construction functions used by the original
REGIMES academic-paper implementation.

This module reproduces the current notebook behavior without methodological
changes. In particular, it provides the complete dependency chain needed to
construct ``raw_data_df`` in one call:

- ``to_monthly``
- ``link_by_ratio``
- ``build_us_equity_proxy``
- ``splice_10y_yield``
- ``get_bond_returns``
- ``overlapping_log_return``
- ``build_regimes_original_raw_data``

Timing and frequency conventions
--------------------------------
The raw panel is indexed at monthly-start frequency (``freq="MS"``), matching
the original notebook. Monthly source series are aggregated using either the
last observation or the arithmetic mean, exactly as specified by the caller.

The stock price proxy is converted to log levels before monthly stock returns
and overlapping three-month returns are calculated.

No methodological improvements are introduced in this module.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULT_END_DATE, DEFAULT_START_DATE
from .data import load_cboe_vix, load_fred_csv


def to_monthly(
    series: pd.Series,
    method: str = "mean",
) -> pd.Series:
    """
    Convert a time series to monthly-start frequency.

    Parameters
    ----------
    series : pandas.Series
        Input series with a datetime-like index.
    method : {"mean", "last"}, default "mean"
        Monthly aggregation rule.

        - ``"mean"`` computes the arithmetic mean within each calendar month.
        - ``"last"`` takes the final available observation within each month.

    Returns
    -------
    pandas.Series
        Monthly series indexed at the first calendar day of each month.

    Raises
    ------
    ValueError
        If ``method`` is neither ``"mean"`` nor ``"last"``.

    Notes
    -----
    This function preserves the original notebook behavior and uses pandas
    ``resample("MS")``.
    """
    if method == "mean":
        return series.resample("MS").mean()
    if method == "last":
        return series.resample("MS").last()

    raise ValueError("method must be 'mean' or 'last'")


def link_by_ratio(
    older_series: pd.Series,
    newer_series: pd.Series,
) -> pd.Series:
    """
    Rescale an older series to the level of a newer series.

    Parameters
    ----------
    older_series : pandas.Series
        Earlier-history series to be rescaled.
    newer_series : pandas.Series
        Later or preferred series whose level is treated as authoritative.

    Returns
    -------
    pandas.Series
        ``older_series`` multiplied by a single linking ratio.

    Method
    ------
    After dropping missing observations from both series:

    1. If the series overlap, use the first overlapping date as the anchor.
    2. Otherwise, compare the first valid newer value with the last valid
       older value.
    3. Multiply the complete nonmissing older series by that ratio.

    Notes
    -----
    The function returns only the rescaled older series. Combining old and new
    histories remains the responsibility of the calling function.
    """
    older = older_series.dropna()
    newer = newer_series.dropna()

    overlap = older.index.intersection(newer.index)

    if len(overlap) > 0:
        anchor = overlap[0]
        ratio = newer.loc[anchor] / older.loc[anchor]
    else:
        ratio = newer.iloc[0] / older.iloc[-1]

    return older * ratio


def build_us_equity_proxy(
    monthly_index: pd.DatetimeIndex,
    *,
    start: str = DEFAULT_START_DATE,
    end: pd.Timestamp | str = DEFAULT_END_DATE,
) -> pd.Series:
    """
    Build the monthly U.S. equity-price proxy used in the notebook.

    Parameters
    ----------
    monthly_index : pandas.DatetimeIndex
        Target monthly-start index.
    start : str, default ``DEFAULT_START_DATE``
        Yahoo Finance download start date.
    end : pandas.Timestamp or str, default ``DEFAULT_END_DATE``
        Yahoo Finance download end date. Five calendar days are added to avoid
        excluding the latest required monthly observation.

    Returns
    -------
    pandas.Series
        Monthly price-level proxy named ``"us_equity_price_proxy"`` and
        reindexed to ``monthly_index``.

    Methodology
    -----------
    The function reproduces the current notebook:

    1. Download adjusted monthly S&P 500 levels from Yahoo Finance using
       ticker ``^GSPC``.
    2. Download FRED series ``SPASTT01USM661N``.
    3. Scale the FRED series to Yahoo at the first overlapping observation.
    4. Use the scaled FRED series only to backfill earlier missing history.
    5. Prefer Yahoo values wherever Yahoo observations exist.

    Raises
    ------
    ImportError
        If ``yfinance`` is not installed.
    ValueError
        If Yahoo returns no data or the Yahoo and FRED series do not overlap.

    Notes
    -----
    The returned series is a price level, not a log price. The wrapper
    ``build_regimes_original_raw_data`` applies the logarithm, matching the
    original notebook.
    """
    try:
        import yfinance as yf
    except ImportError as error:
        raise ImportError(
            "build_us_equity_proxy requires yfinance in the active environment."
        ) from error

    end_timestamp = pd.Timestamp(end)

    yahoo_df = yf.download(
        "^GSPC",
        start=start,
        end=(end_timestamp + pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
        interval="1mo",
        auto_adjust=False,
        progress=False,
        multi_level_index=False,
    )

    if yahoo_df.empty:
        raise ValueError("No Yahoo Finance data returned for ^GSPC")

    yahoo_series = yahoo_df["Close"].copy().squeeze()
    yahoo_series.index = pd.to_datetime(yahoo_series.index)
    yahoo_series.index = pd.DatetimeIndex(
        [
            pd.Timestamp(timestamp.year, timestamp.month, 1)
            for timestamp in yahoo_series.index
        ]
    )
    yahoo_series = yahoo_series[
        ~yahoo_series.index.duplicated(keep="last")
    ].sort_index()

    fred_series = to_monthly(
        load_fred_csv("SPASTT01USM661N"),
        "last",
    ).sort_index()

    overlap = fred_series.dropna().index.intersection(
        yahoo_series.dropna().index
    )
    if len(overlap) == 0:
        raise ValueError(
            "No overlap between Yahoo ^GSPC and FRED SPASTT01USM661N"
        )

    anchor = overlap[0]
    scale = yahoo_series.loc[anchor] / fred_series.loc[anchor]
    fred_scaled = fred_series * scale

    combined = fred_scaled.combine_first(yahoo_series)
    combined.update(yahoo_series)

    combined = combined.reindex(monthly_index)
    combined.name = "us_equity_price_proxy"
    return combined


def splice_10y_yield(
    monthly_index: pd.DatetimeIndex,
) -> pd.Series:
    """
    Construct the spliced monthly U.S. 10-year yield series.

    Parameters
    ----------
    monthly_index : pandas.DatetimeIndex
        Target monthly-start index.

    Returns
    -------
    pandas.Series
        Spliced yield series named ``"us10y_yield"``.

    Methodology
    -----------
    The implementation reproduces the original notebook:

    - Older history: FRED ``H1RIFLGFY10PNM``
    - Newer history: FRED ``GS10``
    - Newer observations overwrite older observations wherever available.

    Both source series are converted to monthly frequency using the final
    observation in each month.
    """
    old_series = to_monthly(
        load_fred_csv("H1RIFLGFY10PNM"),
        "last",
    )
    new_series = to_monthly(
        load_fred_csv("GS10"),
        "last",
    )

    yield_series = old_series.combine_first(new_series)
    yield_series.update(new_series)

    return yield_series.reindex(monthly_index).rename("us10y_yield")


def get_bond_returns(
    monthly_index: pd.DatetimeIndex,
    *,
    start: str = DEFAULT_START_DATE,
    end: pd.Timestamp | str = DEFAULT_END_DATE,
) -> pd.Series:
    """
    Construct the hybrid monthly bond-return series used by the notebook.

    Parameters
    ----------
    monthly_index : pandas.DatetimeIndex
        Target monthly-start index.
    start : str, default ``DEFAULT_START_DATE``
        Yahoo Finance download start date.
    end : pandas.Timestamp or str, default ``DEFAULT_END_DATE``
        Yahoo Finance download end date.

    Returns
    -------
    pandas.Series
        Monthly log-return proxy named ``"bond_return"``.

    Methodology
    -----------
    The function combines two components:

    1. **Pre-TLT yield approximation**

       The monthly 10-year Treasury return is approximated by

       ``r_t ≈ y_(t-1) / 12 - 10 * Δy_t``

       where yields are converted from percentage points to decimals.

    2. **TLT observed return**

       Adjusted monthly TLT closing prices are downloaded from Yahoo Finance
       and transformed into log returns.

    TLT returns overwrite the approximation wherever TLT data are available.

    Raises
    ------
    ImportError
        If ``yfinance`` is unavailable.

    Notes
    -----
    The duration coefficient of 10.0 is preserved exactly from the current
    notebook. Changing it would be a methodological change and is therefore
    outside this migration.
    """
    try:
        import yfinance as yf
    except ImportError as error:
        raise ImportError(
            "get_bond_returns requires yfinance in the active environment."
        ) from error

    end_timestamp = pd.Timestamp(end)

    tlt_df = yf.download(
        "TLT",
        start=start,
        end=(end_timestamp + pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
        interval="1mo",
        auto_adjust=False,
        progress=False,
        multi_level_index=False,
    )

    if not tlt_df.empty:
        tlt_series = tlt_df["Close"].copy().squeeze()
        tlt_series.index = pd.to_datetime(tlt_series.index)
        tlt_series.index = pd.DatetimeIndex(
            [
                pd.Timestamp(timestamp.year, timestamp.month, 1)
                for timestamp in tlt_series.index
            ]
        )
        tlt_series = tlt_series.reindex(monthly_index)
        tlt_return = np.log(tlt_series).diff()
    else:
        tlt_return = pd.Series(index=monthly_index, dtype=float)

    ten_year_yield = splice_10y_yield(monthly_index)

    decimal_yield = ten_year_yield / 100.0
    carry = decimal_yield.shift(1) / 12
    yield_change = decimal_yield.diff()

    approximate_return = carry - 10.0 * yield_change
    approximate_return.name = "bond_return_approx"

    bond_return = approximate_return.copy()
    bond_return.update(tlt_return)
    bond_return.name = "bond_return"

    return bond_return


def overlapping_log_return(
    log_price_or_index: pd.Series,
    horizon: int = 3,
) -> pd.Series:
    """
    Compute an overlapping multi-month log return.

    Parameters
    ----------
    log_price_or_index : pandas.Series
        Series already expressed in logarithms.
    horizon : int, default 3
        Return horizon in monthly observations.

    Returns
    -------
    pandas.Series
        ``log_price_or_index.diff(horizon)``.

    Formula
    -------
    For a log-price series ``p_t = log(P_t)``:

    ``r_t^(h) = p_t - p_(t-h)``

    Notes
    -----
    This function does not take logarithms internally.
    """
    return log_price_or_index.diff(horizon)


def _print_raw_data_summary(raw_data_df: pd.DataFrame) -> None:
    """Print the original notebook's column-by-column data summary."""
    print("\n" + "=" * 60)
    print("DATA SUMMARY (Non-NaN counts, head from first valid obs, tail)")
    print("=" * 60)

    for column in raw_data_df.columns:
        series = raw_data_df[column]
        non_nan_count = series.notna().sum()

        print(f"\n--- {column} ---")
        print(f"Non-NaN observations: {non_nan_count}")

        if non_nan_count == 0:
            print("No data available.")
            continue

        first_index = series.first_valid_index()
        head = series.loc[first_index:].head(5)
        tail = series.dropna().tail(5)

        print("\nHead (from first non-NaN):")
        print(head)

        print("\nTail:")
        print(tail)

    print("\n" + "=" * 60)


def build_regimes_original_raw_data(
    *,
    start: str = DEFAULT_START_DATE,
    end: pd.Timestamp | str = DEFAULT_END_DATE,
    correlation_length: int = 120,
    output_csv_path: str | Path | None = (
        "monthly_macro_market_data_regimes_original_new.csv"
    ),
    print_summary: bool = True,
) -> pd.DataFrame:
    """
    Build the complete raw monthly data panel used by ``regimes_original``.

    This is the package equivalent of the notebook's current ``main()``
    function. It allows the complete preprocessing chain to be tested in one
    run against the existing backup CSV.

    Parameters
    ----------
    start : str, default ``DEFAULT_START_DATE``
        First month in the target index.
    end : pandas.Timestamp or str, default ``DEFAULT_END_DATE``
        Last date used to form the monthly target index.
    correlation_length : int, default 120
        Rolling correlation window in monthly observations.
    output_csv_path : str, pathlib.Path, or None, default
        ``"monthly_macro_market_data_regimes_original_new.csv"``
        Destination for the newly generated CSV. Pass ``None`` to suppress
        CSV output.
    print_summary : bool, default True
        Print the same per-column summary used by the notebook.

    Returns
    -------
    pandas.DataFrame
        Complete raw panel, named conceptually ``raw_data_df``.

    Constructed columns
    -------------------
    - ``us_equity_price_proxy``
    - ``sp500_return``
    - ``us10y_minus_3m``
    - ``wti_usd_per_bbl``
    - ``copper_usd_per_metric_ton``
    - ``us_3m_yield``
    - ``vix_prepended_with_realized_pre1990``
    - ``us_stock_bond_corr_120m_3m_overlap`` by default
    - ``us_stock_bond_corr_120m_3m_overlap_infl_adj`` by default

    Timing and transformations
    --------------------------
    The implementation reproduces the notebook exactly:

    - Target index uses monthly-start timestamps.
    - Equity levels are logged.
    - ``sp500_return`` is the one-month log difference.
    - Pre-VIX history is filled with annualized 12-month realized volatility.
    - Stock/bond correlation uses overlapping three-month real log returns.
    - Inflation is measured from log CPI changes.
    - Copper uses FRED ``WPUSI019011``.

    File-safety behavior
    --------------------
    The default output filename differs from the notebook's hard-coded backup
    filename, so the backup is not overwritten.

    Notes
    -----
    No analytical or methodological improvements are made here. The only
    structural change is that the workflow is callable as a package function.
    """
    end_timestamp = pd.Timestamp(end)
    monthly_index = pd.date_range(start, end_timestamp, freq="MS")

    us_equity_price_proxy = build_us_equity_proxy(
        monthly_index,
        start=start,
        end=end_timestamp,
    )

    us_equity_price_proxy = np.log(us_equity_price_proxy)
    us_equity_price_proxy.name = "us_equity_price_proxy"

    sp500_return = us_equity_price_proxy.diff().rename("sp500_return")

    three_month_yield = (
        to_monthly(load_fred_csv("TB3MS"), "last")
        .reindex(monthly_index)
        .rename("us_3m_yield")
    )

    ten_year_yield = splice_10y_yield(monthly_index)
    term_spread = (ten_year_yield - three_month_yield).rename(
        "us10y_minus_3m"
    )

    oil = (
        to_monthly(load_fred_csv("WTISPLC"), "last")
        .reindex(monthly_index)
        .rename("wti_usd_per_bbl")
    )

    copper = (
        to_monthly(load_fred_csv("WPUSI019011"), "last")
        .reindex(monthly_index)
        .rename("copper_usd_per_metric_ton")
    )

    vix = to_monthly(load_cboe_vix(), "mean").reindex(monthly_index)

    realized_volatility = (
        sp500_return.rolling(12).std() * np.sqrt(12) * 100
    )
    vix_full = realized_volatility.copy()
    vix_full.loc[vix.dropna().index] = vix.dropna()
    vix_full = vix_full.rename(
        "vix_prepended_with_realized_pre1990"
    )

    bond_return = get_bond_returns(
        monthly_index,
        start=start,
        end=end_timestamp,
    )

    stock_return_3m = overlapping_log_return(
        us_equity_price_proxy,
        horizon=3,
    ).rename("stock_ret_3m")

    bond_return_3m = bond_return.rolling(3).sum().rename("bond_ret_3m")

    correlation_name = (
        f"us_stock_bond_corr_{correlation_length}m_3m_overlap"
    )
    stock_bond_correlation = (
        stock_return_3m
        .rolling(correlation_length)
        .corr(bond_return_3m)
        .rename(correlation_name)
    )

    cpi = (
        to_monthly(load_fred_csv("CPIAUCSL"), "last")
        .reindex(monthly_index)
    )
    inflation = np.log(cpi).diff()
    inflation_3m = inflation.rolling(3).sum().rename("infl_3m")

    real_stock_return = stock_return_3m - inflation_3m
    real_bond_return = bond_return_3m - inflation_3m

    adjusted_correlation_name = (
        f"us_stock_bond_corr_{correlation_length}"
        "m_3m_overlap_infl_adj"
    )
    inflation_adjusted_correlation = (
        real_stock_return
        .rolling(correlation_length)
        .corr(real_bond_return)
        .rename(adjusted_correlation_name)
    )

    raw_data_df = pd.concat(
        [
            us_equity_price_proxy,
            sp500_return,
            term_spread,
            oil,
            copper,
            three_month_yield,
            vix_full,
            stock_bond_correlation,
            inflation_adjusted_correlation,
        ],
        axis=1,
    )

    if output_csv_path is not None:
        output_path = Path(output_csv_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        raw_data_df.to_csv(output_path)

    if print_summary:
        _print_raw_data_summary(raw_data_df)

    return raw_data_df


def load_regimes_original_raw_data_from_csv(
    input_csv_path: str | Path,
) -> pd.DataFrame:
    """
    Load a previously saved REGIMES Original raw-data CSV.

    Parameters
    ----------
    input_csv_path : str or pathlib.Path
        Path to a CSV previously written from
        ``build_regimes_original_raw_data()``.

    Returns
    -------
    pandas.DataFrame
        Raw monthly macro/market panel with a sorted monthly-start
        DatetimeIndex.

    Notes
    -----
    This function performs no external API downloads. It is intended
    to reload a cached raw-data file created by
    ``build_regimes_original_raw_data()``.
    """
    input_path = Path(input_csv_path)

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    raw_data_df = pd.read_csv(
        input_path,
        index_col=0,
        parse_dates=True,
    )

    raw_data_df.index = (
        pd.to_datetime(raw_data_df.index)
        .to_period("M")
        .to_timestamp(how="start")
    )

    raw_data_df = raw_data_df.sort_index()

    return raw_data_df





def compare_raw_data_to_backup(
    new_raw_data_df: pd.DataFrame,
    backup_csv_path: str | Path,
    *,
    index_col: int | str = 0,
    atol: float = 1e-12,
    rtol: float = 1e-9,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compare a newly generated raw panel with the existing backup CSV.

    Parameters
    ----------
    new_raw_data_df : pandas.DataFrame
        Newly generated panel returned by
        ``build_regimes_original_raw_data``.
    backup_csv_path : str or pathlib.Path
        Existing backup CSV.
    index_col : int or str, default 0
        Column used as the backup DataFrame index.
    atol : float, default 1e-12
        Absolute tolerance used for numerical equality.
    rtol : float, default 1e-9
        Relative tolerance used for numerical equality.

    Returns
    -------
    summary_df : pandas.DataFrame
        Per-column comparison statistics.
    differences_df : pandas.DataFrame
        Cell-by-cell numeric differences on the common index and columns.

    Notes
    -----
    The comparison is diagnostic only. It does not alter either DataFrame.
    Differences in the most recent observations may arise because external
    source data can be revised or extended after the backup was created.
    """
    backup_df = pd.read_csv(
        backup_csv_path,
        index_col=index_col,
        parse_dates=True,
    )

    backup_df.index = pd.to_datetime(backup_df.index)
    new_df = new_raw_data_df.copy()
    new_df.index = pd.to_datetime(new_df.index)

    common_index = new_df.index.intersection(backup_df.index)
    common_columns = new_df.columns.intersection(backup_df.columns)

    new_common = new_df.loc[common_index, common_columns]
    backup_common = backup_df.loc[common_index, common_columns]

    differences_df = new_common - backup_common

    rows = []
    for column in common_columns:
        new_series = new_common[column]
        backup_series = backup_common[column]
        jointly_observed = new_series.notna() & backup_series.notna()

        if jointly_observed.any():
            absolute_difference = (
                new_series[jointly_observed]
                - backup_series[jointly_observed]
            ).abs()

            close_mask = np.isclose(
                new_series[jointly_observed],
                backup_series[jointly_observed],
                atol=atol,
                rtol=rtol,
                equal_nan=True,
            )

            max_abs_difference = absolute_difference.max()
            mean_abs_difference = absolute_difference.mean()
            matching_fraction = float(close_mask.mean())
            compared_observations = int(jointly_observed.sum())
        else:
            max_abs_difference = np.nan
            mean_abs_difference = np.nan
            matching_fraction = np.nan
            compared_observations = 0

        rows.append(
            {
                "column": column,
                "compared_observations": compared_observations,
                "new_non_nan": int(new_series.notna().sum()),
                "backup_non_nan": int(backup_series.notna().sum()),
                "max_abs_difference": max_abs_difference,
                "mean_abs_difference": mean_abs_difference,
                "matching_fraction": matching_fraction,
            }
        )

    summary_df = pd.DataFrame(rows).set_index("column")

    return summary_df, differences_df

def compute_z_scores(raw_data_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute raw and winsorized rolling z-scores for every raw economic variable.
    
    Methodology
    -----------
    For each column x_t:
    
    1. Compute the 12-month change: x_t - x_(t-12).
    2. Compute the rolling 120-month mean of that change.
    3. Compute the rolling 120-month standard deviation of that change.
    4. Compute the rolling z-score:
    
           z_t = (diff_1y_t - rolling_mean_t) / rolling_std_t
    
    5. Winsorize the result to the interval [-3, 3].


    Parameters
    ----------
    raw_data_df : pandas.DataFrame
        Raw monthly macroeconomic and market variables.

    Returns
    -------
    pandas.DataFrame
        Raw z-scores named ``<column>_z`` followed by winsorized z-scores
        named ``<column>_z_wins``.

    Notes
    -----
    This reproduces the original notebook exactly. No methodological change
    is introduced.
    """
    z_raw_df = pd.DataFrame(index=raw_data_df.index)
    z_wins_df = pd.DataFrame(index=raw_data_df.index)

    for column in raw_data_df.columns:
        series = raw_data_df[column]
        diff_1y = series - series.shift(12)

        rolling_mean = diff_1y.rolling(120).mean()
        rolling_std = diff_1y.rolling(120).std()
        
        z_score = (diff_1y - rolling_mean) / rolling_std

        z_raw_df[column] = z_score
        z_wins_df[column] = z_score.clip(-3, 3)

    z_raw_df.columns = [f"{column}_z" for column in z_raw_df.columns]
    z_wins_df.columns = [
        f"{column}_z_wins" for column in z_wins_df.columns
    ]

    return pd.concat([z_raw_df, z_wins_df], axis=1)


def build_regimes_original_economic_variables(
    raw_data_df: pd.DataFrame,
    *,
    output_excel_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build the final economic-variable panel used by REGIMES Original.

    Parameters
    ----------
    raw_data_df : pandas.DataFrame
        Raw monthly panel returned by
        ``build_regimes_original_raw_data``.
    output_excel_path : str, pathlib.Path, or None, default None
        Optional workbook path. When provided, writes sheets named
        ``raw_data``, ``z_scores``, and ``economic_variables``.

    Returns
    -------
    z_scores_df : pandas.DataFrame
        Complete raw and winsorized z-score table.
    economic_variables_df : pandas.DataFrame
        Final winsorized economic-variable panel.

    Construction sequence
    ---------------------
    The function reproduces the notebook exactly:

    1. Compute raw and winsorized z-scores.
    2. Keep only ``*_z_wins`` columns.
    3. Remove the ``_z_wins`` suffix.
    4. Drop ``sp500_return``.
    5. Drop ``us_stock_bond_corr_120m_3m_overlap``.
    6. Retain the inflation-adjusted stock-bond correlation.
    """
    z_scores_df = compute_z_scores(raw_data_df)

    winsorized_columns = [
        column
        for column in z_scores_df.columns
        if column.endswith("_z_wins")
    ]

    economic_variables_df = z_scores_df[winsorized_columns].copy()

    economic_variables_df.columns = [
        column.replace("_z_wins", "")
        for column in economic_variables_df.columns
    ]

    economic_variables_df = economic_variables_df.drop(
        columns=["sp500_return"],
        errors="ignore",
    )

    economic_variables_df = economic_variables_df.drop(
        columns=["us_stock_bond_corr_120m_3m_overlap"],
        errors="ignore",
    )

    if output_excel_path is not None:
        output_path = Path(output_excel_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with pd.ExcelWriter(output_path) as writer:
            raw_data_df.to_excel(writer, sheet_name="raw_data")
            z_scores_df.to_excel(writer, sheet_name="z_scores")
            economic_variables_df.to_excel(
                writer,
                sheet_name="economic_variables",
            )

    return z_scores_df, economic_variables_df

