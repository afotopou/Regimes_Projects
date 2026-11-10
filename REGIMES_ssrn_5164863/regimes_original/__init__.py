"""Reference implementation of the original REGIMES academic paper."""
__version__ = "0.5.0"

from .config import (
    CANONICAL_DATASET_NAMES,
    DEFAULT_DATA_DIRECTORY,
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    DEFAULT_STATE_DIRECTORY,
    FF6_FACTOR_COLUMNS,
)
from .data import load_cboe_vix, load_ff6_data, load_ff6_excel_data, load_fred_csv
from .dependencies import check_regimes_original_dependencies
from .distances import compute_distance_ewma, distance_econ
from .plotting import (
    plot_all_distance_histogram,
    plot_cross_correlation_map,
    plot_distance_econ,
    plot_distance_econ_ewma,
    plot_factor_timing_percentiles,
    plot_raw_data_timeseries,
    plot_summary_by_percentile,
    plot_z_score_timeseries,
    export_plotly_selection,
    export_plotly_figure,
    make_plotly_filename,
    export_plotly_all,
)
from .preprocessing import (
    build_regimes_original_economic_variables,
    build_regimes_original_raw_data,
    build_us_equity_proxy,
    compare_raw_data_to_backup,
    compute_z_scores,
    get_bond_returns,
    link_by_ratio,
    overlapping_log_return,
    splice_10y_yield,
    to_monthly,
    load_regimes_original_raw_data_from_csv,
)
from .persistence import (
    load_regimes_original_data,
    load_regimes_original_excel_data,
    load_regimes_original_state,
    regimes_original_data_exists,
    save_regimes_original_data,
    save_regimes_original_excel_data,
    save_regimes_original_state,
)
from .statistics import (
    annualized_sharpe,
    compute_autocorrelation_summary,
    ff6_descriptive_stats,
    filter_ff6_by_start_date,
)
from .timing import (
    compute_factor_timing_weights,
    compute_portfolio_returns,
    compute_summary_by_percentile,
    timing_success_analysis,
)

__all__ = [
    "CANONICAL_DATASET_NAMES", "DEFAULT_DATA_DIRECTORY", "DEFAULT_END_DATE",
    "DEFAULT_START_DATE", "DEFAULT_STATE_DIRECTORY", "FF6_FACTOR_COLUMNS",
    "annualized_sharpe", "build_regimes_original_economic_variables",
    "build_regimes_original_raw_data", "build_us_equity_proxy",
    "check_regimes_original_dependencies", "compare_raw_data_to_backup",
    "compute_autocorrelation_summary", "compute_distance_ewma",
    "compute_factor_timing_weights", "compute_portfolio_returns",
    "compute_summary_by_percentile",
    "compute_z_scores", "distance_econ", "ff6_descriptive_stats",
    "filter_ff6_by_start_date", "get_bond_returns", "link_by_ratio",
    "load_cboe_vix", "load_ff6_data", "load_ff6_excel_data",
    "load_fred_csv", "load_regimes_original_data",
    "load_regimes_original_excel_data", 
    "load_regimes_original_raw_data_from_csv","load_regimes_original_state",
    "overlapping_log_return", "plot_all_distance_histogram",
    "plot_cross_correlation_map", "plot_distance_econ",
    "plot_distance_econ_ewma", "plot_factor_timing_percentiles",
    "plot_raw_data_timeseries", "plot_summary_by_percentile",
    "plot_z_score_timeseries", "regimes_original_data_exists",
    "save_regimes_original_data", "save_regimes_original_excel_data",
    "save_regimes_original_state", "splice_10y_yield",
    "timing_success_analysis", "to_monthly",
    "export_plotly_selection",
    "export_plotly_figure",
    "make_plotly_filename",
    "export_plotly_all",
]
