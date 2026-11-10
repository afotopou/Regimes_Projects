"""
Factor-timing and portfolio-construction functions from the original paper.

Timing convention
-----------------
Economic information at month T forms weights at T. Portfolio returns apply
those weights to factor returns at T+1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .distances import distance_econ

def compute_factor_timing_weights(
    ff6_df,
    economic_variables_df,
    start_date,
    percentile=20,
    factor_cols=None,
    exclusion_months=36,
):
    """
    Compute factor timing weights using distance_econ(data, T).

    Parameters
    ----------
    exclusion_months : int, default 36
        Exclude the most recent months before T from the historical distance
        sample used to compute percentile cutoffs.

    Returns
    -------
    weights_df : pd.DataFrame
        Monthly +1 / -1 factor timing weights.

    Potential Problem:
    ATTN: Naively, since we use Economic indicators from first of each month
    these should be leading and weight computed should be for the current month.  
    
    BUT data have been resampled with assignment to month start. So in essence all economic data SHOULD have been month end ones
    to begin with. From now on we assume:

    -- economic data with date first of month should shift to end. This is implemented below in standarize index.
    -- FF6 data are end of month.

    Timing Convention
    -----------------
    For month T, only information available through T is used.
    Predictions are for T+1.
    The economic data for month T predict returns for the next month T+1 implemented below

    weights computed should be based on observable data at time of selection, So weight for month T is prediction for month T+1
    This is implemeted later in the portfolio construction.

    """

    if factor_cols is None:
        factor_cols = ["MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM"]

    ff6 = ff6_df.copy()
    econ = economic_variables_df.copy()

    # Standardize indexes to month-end
    ff6.index = pd.to_datetime(ff6.index).to_period("M").to_timestamp("M")
    econ.index = pd.to_datetime(econ.index).to_period("M").to_timestamp("M")

    ff6 = ff6.sort_index()
    econ = econ.sort_index()

    start_date = pd.to_datetime(start_date).to_period("M").to_timestamp("M")

    # Drop NaNs because distance_econ also drops them
    econ_clean = econ.dropna(how="any")

    # Valid timing dates need to exist in both datasets
    valid_dates = econ_clean.index.intersection(ff6.index)
    valid_dates = valid_dates[valid_dates >= start_date]

    weights_df = pd.DataFrame(
        index=valid_dates,
        columns=factor_cols,
        dtype=float
    )

    for T in valid_dates:

        # Compute distances using your existing implementation
        distances_df = distance_econ(econ_clean, T)

        if distances_df.empty:
            continue

        # Exclude the most recent months before T from percentile selection
        exclusion_start = (
            pd.Timestamp(T)
            - pd.DateOffset(months=exclusion_months)
        )

        eligible_distances_df = distances_df.loc[
            distances_df.index < exclusion_start
        ].copy()

        if eligible_distances_df.empty:
            continue

        distances = eligible_distances_df["distance"].dropna()

        if distances.empty:
            continue

        # Find closest historical months by percentile
        cutoff = np.percentile(
            distances,
            percentile
        )

        M_perc = eligible_distances_df.loc[
            eligible_distances_df["distance"] <= cutoff
        ].index

        if len(M_perc) == 0:
            continue

        
        # For each selected historical month M,
        # use factor return in month M + 1
        factor_return_dates = (
        pd.to_datetime(M_perc)
        .to_period("M")
        .to_timestamp("M")
        + pd.offsets.MonthEnd(1)  
        )

        
        # Keep only dates available in FF6 data
        
        factor_return_dates = factor_return_dates.intersection(ff6.index)

        
        if len(factor_return_dates) == 0:
            continue

        
        avg_current_returns = ff6.loc[factor_return_dates, factor_cols].mean()

        weights_df.loc[T, factor_cols] = np.where(
            avg_current_returns > 0,
            1,
            -1
        )

    return weights_df


def compute_portfolio_returns(
    weights_df,
    ff6_df,
    factor_cols=None,
    normalization="gross",
    transaction_cost=None,
    turnover_method="simple",
):
    """
    Compute portfolio returns using factor timing weights.

    IMPORTANT: Look-ahead bias prevention
    -------------------------------------
    Weights at time T are computed using information up to T.
    They are applied to returns at time T+1 via a 1-period shift.

    Parameters
    ----------
    weights_df : pd.DataFrame
        Factor weights indexed by information / portfolio-selection month T.

    ff6_df : pd.DataFrame
        Monthly factor returns.

    factor_cols : list or None
        Factor columns to use. Default:
        ["MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM"]

    normalization : {"gross", "net"}, default "gross"
        Weight normalization method.

    transaction_cost : float or None, default None
        Round-trip transaction cost expressed as a decimal.

        Examples:
            None  -> no transaction costs
            0.001 -> 10 bps round trip
            0.002 -> 20 bps round trip
            0.005 -> 50 bps round trip
            0.010 -> 100 bps round trip

        Transaction costs are computed from normalized portfolio weights.

    turnover_method : {"simple", "drifted"}, default "simple"

        "simple":
            TO_t = 0.5 * sum_i |w_{i,t} - w_{i,t-1}|

        "drifted":
            Previous target weights are first allowed to drift with
            realized factor returns before comparison with the new target:

                w_tilde_{i,t}
                    = w_{i,t-1} * (1 + r_{i,t})
                      / (1 + R_{p,t})

                TO_t
                    = 0.5 * sum_i |w_{i,t} - w_tilde_{i,t}|

        The drifted method is an approximate portfolio-weight interpretation
        when the inputs are long-short factor exposures.

    Normalization options
    ---------------------
    normalization="gross":
        Normalize by sum of absolute weights.
        This gives constant gross exposure of 1.

    normalization="net":
        Normalize so signed weights sum to +1 or -1.

        If signed weights sum to zero, positive weights are scaled so
        the long leg sums to +2 and the short leg to -1, giving net
        exposure +1.

    Transaction-cost timing
    -----------------------
    Suppose weights selected at month T are w_T.

    These weights are applied to returns during T+1.

    The cost of changing from the previous target portfolio to w_T is
    therefore charged against the portfolio return realized during T+1.

    Thus:

        R_net,T+1 = R_gross,T+1 - TC_T

    The first available portfolio observation has turnover set to zero,
    because no previous portfolio weight is available.

    Returns
    -------
    portfolio_returns : pd.Series
        Monthly out-of-sample portfolio returns after transaction costs
        when transaction_cost is nonzero.

        Return type and structure are unchanged from the original function.
    """

    if factor_cols is None:
        factor_cols = [
            "MKT_RF",
            "SMB",
            "HML",
            "RMW",
            "CMA",
            "MOM",
        ]

    if transaction_cost is None:
        transaction_cost = 0.0

    if transaction_cost < 0:
        raise ValueError(
            "transaction_cost must be None or a non-negative number."
        )

    if turnover_method not in ["simple", "drifted"]:
        raise ValueError(
            "turnover_method must be either 'simple' or 'drifted'."
        )

    weights = weights_df.copy()
    returns = ff6_df.copy()

    weights.index = (
        pd.to_datetime(weights.index)
        .to_period("M")
        .to_timestamp("M")
    )

    returns.index = (
        pd.to_datetime(returns.index)
        .to_period("M")
        .to_timestamp("M")
    )

    weights = weights.sort_index()
    returns = returns.sort_index()

    # ------------------------------------------------------------
    # Apply weights from T to returns at T+1
    #
    # At return date T+1:
    # shifted_weights.loc[T+1] = weights.loc[T]
    # ------------------------------------------------------------

    shifted_weights = weights.shift(1)

    common_dates = shifted_weights.index.intersection(returns.index)

    shifted_weights = shifted_weights.loc[
        common_dates,
        factor_cols,
    ]

    returns = returns.loc[
        common_dates,
        factor_cols,
    ]

    valid_dates = shifted_weights.dropna(how="any").index

    shifted_weights = shifted_weights.loc[valid_dates]
    returns = returns.loc[valid_dates]

    # ------------------------------------------------------------
    # Normalize portfolio weights
    # ------------------------------------------------------------


    if normalization == "gross":

        gross_exposure = shifted_weights.abs().sum(axis=1)
    
        # Identify genuine zero-position portfolios
        zero_position = gross_exposure == 0
    
        # Avoid division by zero
        safe_exposure = gross_exposure.replace(0, np.nan)
    
        normalized_weights = shifted_weights.div(
            safe_exposure,
            axis=0,
        )

        # A portfolio with no positions remains fully in cash
        normalized_weights.loc[zero_position] = 0.0

    elif normalization == "net":

        row_sums = shifted_weights.sum(axis=1)

        normalized_weights = (
            shifted_weights.copy().astype(float)
        )

        non_zero_rows = row_sums != 0
        zero_rows = row_sums == 0

        # Non-zero net exposure:
        # preserve portfolio direction and normalize net magnitude to 1
        normalized_weights.loc[non_zero_rows] = (
            shifted_weights.loc[non_zero_rows]
            .div(
                row_sums.loc[non_zero_rows].abs(),
                axis=0,
            )
        )

        # Zero-net exposure:
        # impose chosen long bias:
        # long leg +2, short leg -1 -> net +1
        for date in shifted_weights.loc[zero_rows].index:

            row = shifted_weights.loc[date]

            positive_sum = row[row > 0].sum()

            if positive_sum == 0:
                # All-zero weights: preserve zero exposure
                normalized_weights.loc[date] = 0.0
                continue

            normalized_row = row.copy().astype(float)

            normalized_row[row > 0] = (
                2 * row[row > 0] / positive_sum
            )

            normalized_row[row < 0] = (
                row[row < 0] / positive_sum
            )

            normalized_weights.loc[date] = normalized_row

    else:
        raise ValueError(
            "normalization must be either 'gross' or 'net'."
        )

    # ------------------------------------------------------------
    # Gross portfolio return
    # ------------------------------------------------------------

    portfolio_returns = (
        normalized_weights * returns
    ).sum(
        axis=1,
        min_count=1,
    )

    # ------------------------------------------------------------
    # Transaction costs
    # ------------------------------------------------------------

    if transaction_cost > 0:

        if turnover_method == "simple":

            # At return date T+1:
            #
            # normalized_weights[T+1]     = target w_T
            # normalized_weights[T]       = target w_{T-1}
            #
            # Therefore diff at T+1 gives:
            #
            #     w_T - w_{T-1}
            #
            # which is exactly the rebalance performed at end of T.

            weight_changes = normalized_weights.diff()

            turnover = (
                0.5
                * weight_changes.abs().sum(
                    axis=1,
                    min_count=1,
                )
            )

        elif turnover_method == "drifted":

            # At return date T+1:
            #
            # previous_target_weights
            #     = w_{T-1}
            #
            # previous_period_returns
            #     = r_T
            #
            # These are used to calculate the portfolio weights
            # immediately before the rebalance at the end of T.

            previous_target_weights = (
                normalized_weights.shift(1)
            )

            previous_period_returns = returns.shift(1)

            previous_portfolio_return = (
                previous_target_weights
                * previous_period_returns
            ).sum(
                axis=1,
                min_count=1,
            )

            denominator = (
                1.0 + previous_portfolio_return
            ).replace(0, np.nan)

            drifted_previous_weights = (
                previous_target_weights
                * (1.0 + previous_period_returns)
            ).div(
                denominator,
                axis=0,
            )

            weight_changes = (
                normalized_weights
                - drifted_previous_weights
            )

            turnover = (
                0.5
                * weight_changes.abs().sum(
                    axis=1,
                    min_count=1,
                )
            )

        # No previous portfolio exists for the first observation.
        # Do not charge an initial establishment cost.
        if len(turnover) > 0:
            turnover.iloc[0] = 0.0

        # transaction_cost is the ROUND-TRIP cost.
        transaction_cost_series = (
            transaction_cost * turnover
        )

        portfolio_returns = (
            portfolio_returns
            - transaction_cost_series
        )

    portfolio_returns.name = "Portfolio_Return"

    return portfolio_returns



def timing_success_analysis(
    weights_df,
    ff6_df,
    start_date,
    factor_cols=None,
    normalization="gross",
    transaction_cost=None,
    turnover_method="simple",
):
    """
    Timing success/failure and performance comparison versus
    a long-only equal-weighted benchmark.


    Portfolio A:
        Uses weights_df applied to FF6 returns using compute_portfolio_returns,
        which shifts weights by one month to avoid look-ahead bias.

    Benchmark:
        Long-only equal-weighted portfolio of factor_cols.

    Parameters
    ----------
    weights_df : pd.DataFrame
        Timing weights for portfolio A.

    ff6_df : pd.DataFrame
        Factor returns dataframe.

    start_date : str or datetime
        Start date for the analysis.

    factor_cols : list or None
        Factors to include. If None, uses:
        ["MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM"]


    

    Portfolio A:
        Computed from weights_df and ff6_df using compute_portfolio_returns.
        Weights are applied out-of-sample according to that function.

    Benchmark:
        Long-only equal-weighted portfolio of factor_cols.

    Outputs
    -------
    df : pd.DataFrame
        Monthly aligned returns and indicators.

    summary_df : pd.DataFrame
        Performance comparison for:
        - all months
        - portfolio > benchmark
        - portfolio = benchmark
        - benchmark > portfolio

    transaction_cost : float or None, default None
        Round-trip transaction cost expressed as a decimal.
        None means zero transaction costs.

    turnover_method : {"simple", "drifted"}, default "simple"
        Method used to calculate portfolio turnover for transaction costs.
    """

    if factor_cols is None:
        factor_cols = ["MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM"]

    ff6 = ff6_df.copy()
    ff6.index = pd.to_datetime(ff6.index).to_period("M").to_timestamp("M")
    ff6 = ff6.sort_index()

    start_date = pd.to_datetime(start_date).to_period("M").to_timestamp("M")

    # Portfolio A returns
    return_A = compute_portfolio_returns(
        weights_df=weights_df,
        ff6_df=ff6,
        factor_cols=factor_cols,
        normalization=normalization,
        transaction_cost=transaction_cost,
        turnover_method=turnover_method,
    )    
   

    # ------------------------------------------------------------
    # Long-only equal-weighted benchmark
    #
    # Constant +1 target weights produce equal weights after
    # gross normalization.
    # ------------------------------------------------------------
    
    benchmark_weights_df = pd.DataFrame(
        1.0,
        index=ff6.index,
        columns=factor_cols,
    )
    
    return_B = compute_portfolio_returns(
        weights_df=benchmark_weights_df,
        ff6_df=ff6,
        factor_cols=factor_cols,
        normalization="gross",
        transaction_cost=transaction_cost,
        turnover_method=turnover_method,
    )
    
    return_B.name = "return_B"
    
    

    # Apply start date
    return_A = return_A.loc[return_A.index >= start_date]
    return_B = return_B.loc[return_B.index >= start_date]

    # Align dates
    df = pd.concat(
        [return_A.rename("return_A"), return_B.rename("return_B")],
        axis=1,
        join="inner"
    ).dropna()

    if df.empty:
        raise ValueError("No overlapping dates between portfolio A and benchmark.")

     # Directional timing success
    df["timing"] = np.where(
        #np.sign(df["return_A"]) == np.sign(df["return_B"]),
        #Correction: for factor timing we should compare to absolute value of return. If it is positive we should have the same sign, 
        #If it is negative we should have the opposite.
        np.sign(df["return_A"]) == abs(np.sign(df["return_B"])),
        1,
        0
    )


     # Outperformance success vs benchmark 
    df["gain_loss"] = np.where(
        df["return_A"] > df["return_B"],
        1,np.where(df["return_A"] ==df["return_B"],0,
        -1)
    )

    df["spread_A_minus_B"] = df["return_A"] - df["return_B"]

    # Case labels
    df["case"] = np.select(
        [
            df["return_A"] > df["return_B"],
            df["return_A"] == df["return_B"],
            df["return_A"] < df["return_B"],
        ],
        [
            "Portfolio > Benchmark",
            "Portfolio = Benchmark",
            "Benchmark > Portfolio",
        ],
        default=np.nan
    )

    def summarize(sub_df):
        if sub_df.empty:
            return pd.Series({
                "n_obs": 0,
                "portfolio_total_return": np.nan,
                "benchmark_total_return": np.nan,
                "portfolio_avg_return": np.nan,
                "benchmark_avg_return": np.nan,
                "avg_spread_Port_minus_Bench": np.nan,
                "total_spread_Port_minus_Bench": np.nan,
                "factor timing" : np.nan,
            })

        return pd.Series({
            "n_obs": len(sub_df),

            # Compounded total returns
            # "portfolio_total_return": (1 + sub_df["return_A"]).prod() - 1,
            # "benchmark_total_return": (1 + sub_df["return_B"]).prod() - 1,

            # CORRECTION: use simple total return
           "portfolio_total_return": (sub_df["return_A"]).sum() ,
            "benchmark_total_return": (sub_df["return_B"]).sum() ,


            # Average monthly returns
            "portfolio_avg_return": sub_df["return_A"].mean(),
            "benchmark_avg_return": sub_df["return_B"].mean(),

            # Outperformance / underperformance
            "avg_spread_Port_minus_Bench": sub_df["spread_A_minus_B"].mean(),
            "total_spread_Port_minus_Bench": sub_df["spread_A_minus_B"].sum(),
            # Factor Timing success
            "factor timing" : sub_df["timing"].sum()
            
        })

    summary_df = pd.DataFrame({
        "All": summarize(df),
        "Portfolio > Benchmark": summarize(df[df["case"] == "Portfolio > Benchmark"]),
        "Portfolio = Benchmark": summarize(df[df["case"] == "Portfolio = Benchmark"]),
        "Benchmark > Portfolio": summarize(df[df["case"] == "Benchmark > Portfolio"]),
    }).T

    # Add frequencies
    summary_df["pct_obs"] = summary_df["n_obs"] / len(df)

    # Factor Timing success
    summary_df["pct_factor_timing"] = summary_df["factor timing"]/len(df)


    # OLD print out, ignore for now
    '''
    # Print counts
    print("Timing (+1 same sign, -1 opposite sign):")
    print(df["timing"].value_counts().sort_index())

    print("\nGain/Loss (+1 Portfolio > Benchmark,0 ortfolio = Benchmark, -1 Portfolio < Benchmark):")
    print(df["gain_loss"].value_counts().sort_index())

    print("\nPerformance cases:")
    print(df["case"].value_counts())

    print(f"\nTotal observations: {len(df)}")
    print(f"Timing success rate: {(df['timing'] == 1).mean():.2%}")
    print(f"Outperformance rate : {(df['return_A'] > df['return_B']).mean():.2%}")
    print(f"Equal-performance rate: {(df['return_A'] == df['return_B']).mean():.2%}")
    print(f"Underperformance rate: {(df['return_A'] < df['return_B']).mean():.2%}")
    '''

    return df, summary_df


def _evaluate_summary_case_percentile(
    case_name,
    factor_cols,
    percentile,
    ff6_df,
    economic_variables_df,
    start_date,
    normalization,
    transaction_cost,
    turnover_method,
    exclusion_months,
):
    """
    Evaluate one independent factor-case and percentile specification.

    This is a top-level worker so it can be serialized by joblib's process
    backend on macOS.
    """
    weights_df = compute_factor_timing_weights(
        ff6_df=ff6_df,
        economic_variables_df=economic_variables_df,
        start_date=start_date,
        percentile=percentile,
        factor_cols=factor_cols,
        exclusion_months=exclusion_months,
    )

    _, summary_df = timing_success_analysis(
        weights_df=weights_df,
        ff6_df=ff6_df,
        start_date=start_date,
        factor_cols=factor_cols,
        normalization=normalization,
        transaction_cost=transaction_cost,
        turnover_method=turnover_method,
    )

    all_row = summary_df.loc["All"]

    return [
        {
            "factor_case": case_name,
            "percentile": percentile,
            "metric": "portfolio_total_return",
            "value": all_row["portfolio_total_return"],
        },
        {
            "factor_case": case_name,
            "percentile": percentile,
            "metric": "benchmark_total_return",
            "value": all_row["benchmark_total_return"],
        },
        {
            "factor_case": case_name,
            "percentile": percentile,
            "metric": "total_spread_Port_minus_Bench",
            "value": all_row["total_spread_Port_minus_Bench"],
        },
        {
            "factor_case": case_name,
            "percentile": percentile,
            "metric": "pct_factor_timing",
            "value": all_row["pct_factor_timing"],
        },
        {
            "factor_case": case_name,
            "percentile": percentile,
            "metric": "pct_obs_Portfolio > Benchmark",
            "value": summary_df.loc[
                "Portfolio > Benchmark",
                "pct_obs",
            ],
        },
        {
            "factor_case": case_name,
            "percentile": percentile,
            "metric": "pct_obs_Portfolio = Benchmark",
            "value": summary_df.loc[
                "Portfolio = Benchmark",
                "pct_obs",
            ],
        },
        {
            "factor_case": case_name,
            "percentile": percentile,
            "metric": "pct_obs_Benchmark > Portfolio",
            "value": summary_df.loc[
                "Benchmark > Portfolio",
                "pct_obs",
            ],
        },
    ]


def compute_summary_by_percentile(
    ff6_df,
    economic_variables_df,
    start_date,
    normalization="gross",
    factor_cols=None,
    percentiles=None,
    n_jobs=1,
    verbose=0,
    backend="loky",
    transaction_cost=None,
    turnover_method="simple",
    exclusion_months=36,
):
    """
    Compute the factor-timing summary over factor cases and percentiles.

    Parameters
    ----------
    ff6_df : pandas.DataFrame
        Monthly Fama-French factor returns.
    economic_variables_df : pandas.DataFrame
        Economic-state variables used by the timing algorithm.
    start_date : str or datetime-like
        First timing date.
    normalization : {"gross", "net"}, default "gross"
        Portfolio-weight normalization passed to timing_success_analysis.
    factor_cols : list[str] or None
        Factors to test. When omitted, the six standard factors are used.
    percentiles : sequence or None
        Distance percentiles to test. The default is 5, 10, ..., 95.
    n_jobs : int, default 1
        Number of joblib workers. Use 1 for sequential execution, -1 for all
        available cores, or a positive integer such as 4.
    verbose : int, default 0
        Joblib progress-reporting level.
    backend : str, default "loky"
        Joblib backend. ``loky`` uses separate processes and is the recommended
        option for this CPU-bound calculation.
    exclusion_months : int, default 36
        Exclude the most recent months before T from percentile selection.

    Returns
    -------
    pandas.DataFrame
        Long-format summary with columns:
        ``factor_case``, ``percentile``, ``metric``, and ``value``.

    Notes
    -----
    Each factor-case/percentile pair is independent. Plot creation is kept out
    of worker processes and remains serial.

    With ``n_jobs=1`` the same worker and assembly path is used sequentially,
    which makes sequential-versus-parallel validation direct.
    """
    if factor_cols is None:
        factor_cols = [
            "MKT_RF",
            "SMB",
            "HML",
            "RMW",
            "CMA",
            "MOM",
        ]

    if percentiles is None:
        percentiles = list(range(5, 100, 5))

    factor_cases = {"All Factors": list(factor_cols)}
    for factor in factor_cols:
        factor_cases[factor] = [factor]

    job_arguments = [
        (
            case_name,
            columns,
            percentile,
            ff6_df,
            economic_variables_df,
            start_date,
            normalization,
            transaction_cost,
            turnover_method,
            exclusion_months,
        )
        for case_name, columns in factor_cases.items()
        for percentile in percentiles
    ]

    if n_jobs == 1:
        nested_records = [
            _evaluate_summary_case_percentile(*arguments)
            for arguments in job_arguments
        ]
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as error:
            raise ImportError(
                "Parallel percentile evaluation requires joblib. "
                "Install it in the active environment or use n_jobs=1."
            ) from error

        nested_records = Parallel(
            n_jobs=n_jobs,
            backend=backend,
            verbose=verbose,
        )(
            delayed(_evaluate_summary_case_percentile)(*arguments)
            for arguments in job_arguments
        )

    records = [
        record
        for job_records in nested_records
        for record in job_records
    ]

    factor_order = list(factor_cases)
    metric_order = [
        "portfolio_total_return",
        "benchmark_total_return",
        "total_spread_Port_minus_Bench",
        "pct_obs_Portfolio > Benchmark",
        "pct_obs_Portfolio = Benchmark",
        "pct_obs_Benchmark > Portfolio",
        "pct_factor_timing",
    ]

    plot_df = pd.DataFrame(records)

    plot_df["factor_case"] = pd.Categorical(
        plot_df["factor_case"],
        categories=factor_order,
        ordered=True,
    )
    plot_df["metric"] = pd.Categorical(
        plot_df["metric"],
        categories=metric_order,
        ordered=True,
    )

    plot_df = (
        plot_df
        .sort_values(
            ["factor_case", "percentile", "metric"]
        )
        .reset_index(drop=True)
    )

    # Return plain object columns so serialization and assertions are simple.
    plot_df["factor_case"] = plot_df["factor_case"].astype(str)
    plot_df["metric"] = plot_df["metric"].astype(str)

    return plot_df

