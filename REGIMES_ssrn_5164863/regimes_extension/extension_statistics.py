"""
Statistics used by REGIMES extensions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def annualized_sortino(
    returns,
    periods_per_year=12,
):
    """Compute the annualized Sortino ratio."""
    returns = pd.Series(returns).dropna()

    if len(returns) == 0:
        return np.nan

    downside_std = np.sqrt(
        (np.minimum(returns, 0) ** 2).mean()
    )

    if downside_std == 0:
        return np.nan

    return (
        returns.mean() / downside_std
    ) * np.sqrt(periods_per_year)


def max_drawdown(returns):
    """
    Compute maximum drawdown from a return series.

    Returns a negative decimal, for example ``-0.35`` for -35%.
    """
    returns = pd.Series(returns).dropna()
    wealth = (1 + returns).cumprod()
    running_max = wealth.cummax()
    drawdown = wealth / running_max - 1
    return drawdown.min()
