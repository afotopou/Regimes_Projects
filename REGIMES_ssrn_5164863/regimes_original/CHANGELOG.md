# REGIMES ORIGINAL — CHANGELOG

## Version 0.5.0

### Added

Fama-French data workflow:

- `load_ff6_data()` downloads FF5 + Momentum and optionally saves Excel.
- `load_ff6_excel_data()` reloads the saved workbook without API calls.

Portfolio and timing functions:

- `ff6_descriptive_stats()`
- `filter_ff6_by_start_date()`
- `compute_factor_timing_weights()`
- `compute_portfolio_returns()`
- `annualized_sharpe()`
- `timing_success_analysis()`
- `plot_factor_timing_percentiles()`
- `plot_summary_by_percentile()`

### Timing convention

Weights formed using information through T are shifted one month and applied
to returns at T+1.

### Plot behavior

Plot functions return figures but do not call `fig.show()` internally, avoiding
duplicate Jupyter output.

### Validation status

Pending notebook comparison.
