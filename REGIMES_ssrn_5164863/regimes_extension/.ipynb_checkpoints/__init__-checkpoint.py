"""
REGIMES extensions built on top of regimes_original.
"""

__version__ = "0.1.0"

from .extension_analysis import (
    analyze_factor_timing_portfolios,
)
from .extension_plotting import (
    plot_factor_timing_performance,
)
from .extension_statistics import (
    annualized_sortino,
    max_drawdown,
)
from .extension_timing import (
    FactorTimingWeights,
    compute_optimal_percentile_timing,
    compute_simple_factor_timing,
)
from .persistence import (
    load_extension_timing_case,
    save_extension_timing_case,
)

__all__ = [
    "FactorTimingWeights",
    "analyze_factor_timing_portfolios",
    "annualized_sortino",
    "compute_optimal_percentile_timing",
    "compute_simple_factor_timing",
    "load_extension_timing_case",
    "max_drawdown",
    "plot_factor_timing_performance",
    "save_extension_timing_case",
]
