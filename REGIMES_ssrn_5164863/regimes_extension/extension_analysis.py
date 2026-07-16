"""
Analysis wrappers for REGIMES extension timing portfolios.
"""

from __future__ import annotations

import pandas as pd

from regimes_original import (
    ff6_descriptive_stats,
    filter_ff6_by_start_date,
    timing_success_analysis,
)

def analyze_factor_timing_portfolios(
    weights_df_list,
    ff6_df,
    start_date,
    factor_cols=None,
    normalization="gross",
):
    if factor_cols is None:
        factor_cols = ["MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM"]

    all_results = {}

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

        ff6_weights_filtered = filter_ff6_by_start_date(
            weights_df,
            start_date=start_date,
        )

        stats_weights_df = ff6_descriptive_stats(
            ff6_weights_filtered
        )

        timing_df, summary_df = timing_success_analysis(
            weights_df=weights_df,
            ff6_df=ff6_df,
            start_date=start_date,
            factor_cols=factor_cols,
            normalization=normalization,
        )

        summary_styled = summary_df.style.format({
            "portfolio_total_return": "{:.2%}",
            "benchmark_total_return": "{:.2%}",
            "portfolio_avg_return": "{:.2%}",
            "benchmark_avg_return": "{:.2%}",
            "avg_spread_A_minus_B": "{:.2%}",
            "total_spread_A_minus_B": "{:.2%}",
            "pct_obs": "{:.2%}",
            "pct_factor_timing": "{:.2%}",
        })

        all_results[strategy_name] = {
            "weights_df": weights_df,
            "ff6_weights_filtered": ff6_weights_filtered,
            "stats_weights_df": stats_weights_df,
            "timing_df": timing_df,
            "summary_df": summary_df,
            "summary_styled": summary_styled,
        }

    return all_results