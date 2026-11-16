"""
Plotting helpers for REGIMES extensions.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from regimes_original import (
    annualized_sharpe,
    compute_portfolio_returns,
)
from .extension_statistics import (
    annualized_sortino,
    max_drawdown,
)

def plot_factor_timing_performance(
    weights_df_list,
    ff6_df,
    factor_cols=None,
    normalization="gross",
    plot_start_date=None,
    transaction_cost=None,
    turnover_method="simple",
    plot_end_date=None,
):
    """
    Plot performance of multiple factor-timing weight dataframes.

    Parameters
    ----------
    weights_df_list : list
        List of weights_df objects. Each element can be either:
        - a pd.DataFrame
        - a tuple like ("Strategy name", weights_df)

    ff6_df : pd.DataFrame
        Factor returns dataframe.

    factor_cols : list, optional
        Factor columns to use.

    normalization : str
        Passed to compute_portfolio_returns().

    plot_end_date : str or datetime-like or None, default "2025-12-31"
        Last month included in plots and performance metrics. Pass None for no end-date limit.

    Returns
    -------
    results : dict
        Strategy return, cumulative return, correlation, and Sharpe.

    fig : plotly.graph_objects.Figure
    """

    if factor_cols is None:
        factor_cols = ["MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM"]

    ff6 = ff6_df.copy()
    ff6.index = pd.to_datetime(ff6.index).to_period("M").to_timestamp("M")
    ff6 = ff6.sort_index()

    ff6 = ff6[factor_cols]

    if plot_start_date is not None:
        plot_start_date = (
            pd.to_datetime(plot_start_date)
            .to_period("M")
            .to_timestamp("M")
        )

    if plot_end_date is not None:
        plot_end_date = (
            pd.to_datetime(plot_end_date)
            .to_period("M")
            .to_timestamp("M")
        )

    # Benchmark starts from common range of all weight dfs
    all_weight_dates = []

    for item in weights_df_list:
            
        if isinstance(item, tuple):
            _, weights_df = item
        else:
            weights_df = item

        all_weight_dates.append(weights_df.index)

    common_start = min(idx.min() for idx in all_weight_dates)

    if plot_start_date is not None:
        common_start = max(common_start, plot_start_date)
    
    ff6 = ff6.loc[ff6.index >= common_start]
    if plot_end_date is not None:
        ff6 = ff6.loc[ff6.index <= plot_end_date]


    # Long-only equal-weight benchmark
    benchmark_weights_df = pd.DataFrame(
        1.0,
        index=ff6.index,
        columns=factor_cols,
    )
    
    benchmark_returns = compute_portfolio_returns(
        weights_df=benchmark_weights_df,
        ff6_df=ff6,
        factor_cols=factor_cols,
        normalization="gross",
        transaction_cost=transaction_cost,
        turnover_method=turnover_method,
    )
    
    benchmark_returns = benchmark_returns.loc[
        benchmark_returns.index >= common_start
    ]
    
    benchmark_cum = (1 + benchmark_returns).cumprod()
    
    benchmark_sharpe = annualized_sharpe(benchmark_returns)
    benchmark_sortino = annualized_sortino(benchmark_returns)
    benchmark_mdd = max_drawdown(benchmark_returns)



    traces = []
    trace_names = []

    benchmark_label = (
        f"Benchmark | "
        f"CumRet={(benchmark_cum.iloc[-1] - 1) * 100:.1f}% | "
        f"Corr=1.00 | <br>"
        f"Sharpe={benchmark_sharpe:.2f} | "
        f"Sortino={benchmark_sortino:.2f} | "
        f"MDD={benchmark_mdd:.1%}"
        )

    traces.append(
        go.Scatter(
            x=benchmark_cum.index,
            y=benchmark_cum,
            mode="lines",
            name=benchmark_label,
            visible=True,
        )
    )

    trace_names.append("Benchmark")

    results = {
        "Benchmark": {
            "returns": benchmark_returns,
            "cum_returns": benchmark_cum,
            "corr": 1.0,
            "sharpe": benchmark_sharpe,
        }
    }

    for i, item in enumerate(weights_df_list):

         
        if isinstance(item, tuple):
            strategy_name, weights_df = item
        else:
            strategy_name = f"Strategy {i + 1}"
            weights_df = item
        
        weights_df = weights_df.copy()
        weights_df.index = (
            pd.to_datetime(weights_df.index)
            .to_period("M")
            .to_timestamp("M")
        )
        weights_df = weights_df.sort_index()
        
        if plot_start_date is not None:
            weights_df = weights_df.loc[weights_df.index >= plot_start_date]


        portfolio_returns = compute_portfolio_returns(
            weights_df=weights_df,
            ff6_df=ff6_df,
            factor_cols=factor_cols,
            normalization=normalization,
            transaction_cost=transaction_cost,
            turnover_method=turnover_method,
        )

        if plot_end_date is not None:
            portfolio_returns = portfolio_returns.loc[
                portfolio_returns.index <= plot_end_date
            ]


        common_dates = portfolio_returns.index.intersection(
            benchmark_returns.index
        )

        portfolio_returns = portfolio_returns.loc[common_dates]
        benchmark_aligned = benchmark_returns.loc[common_dates]

        corr = portfolio_returns.corr(benchmark_aligned)
        portfolio_cum = (1 + portfolio_returns).cumprod()
        sharpe = annualized_sharpe(portfolio_returns)
        sortino = annualized_sortino(portfolio_returns)
        mdd = max_drawdown(portfolio_returns)

        label = (
            f"{strategy_name} | "
            f"CumRet={(portfolio_cum.iloc[-1] - 1) * 100:.1f}% | "
            f"Corr={corr:.2f} | <br>"
            f"Sharpe={sharpe:.2f} |"
            f"Sortino={sortino:.2f} | "
            f"MDD={mdd:.1%}"
        )

        traces.append(
            go.Scatter(
                x=portfolio_cum.index,
                y=portfolio_cum,
                mode="lines",
                name=label,
                visible=True,
            )
        )

        trace_names.append(strategy_name)

        results[strategy_name] = {
            "returns": portfolio_returns,
            "cum_returns": portfolio_cum,
            "corr": corr,
            "sharpe": sharpe,
            "sortino": sortino,
            "max_drawdown": mdd,
        }
    fig = go.Figure(data=traces)

    n = len(traces)

    buttons = []

    buttons.append(
        dict(
            label="Show All",
            method="update",
            args=[{"visible": [True] * n}],
        )
    )

    buttons.append(
        dict(
            label="Benchmark Only",
            method="update",
            args=[{"visible": [j == 0 for j in range(n)]}],
        )
    )

    for j, name in enumerate(trace_names):
        buttons.append(
            dict(
                label=name,
                method="update",
                args=[{"visible": [k == j for k in range(n)]}],
            )
        )

    fig.update_layout(
        title="Factor Timing Portfolios vs Long-Only Equal-Weighted Benchmark",
        xaxis_title="Date",
        yaxis_title="Cumulative Growth of $1",
        hovermode="x unified",
        template="plotly_white",
        height=650,
        legend_title="Strategy",
        updatemenus=[
            dict(
                type="dropdown",
                buttons=buttons,
                direction="down",
                x=0.01,
                y=1.15,
                showactive=True,
            )
        ],
    )

    return results, fig