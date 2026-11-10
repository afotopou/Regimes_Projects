"""
regimes_original.plotting
=========================

Interactive Plotly visualizations used in the economic-state and
economic-distance sections of the original REGIMES paper reproduction.

Plotting functions return the Plotly figure or related diagnostics while also
displaying the figure, matching the notebook workflow.
"""

from __future__ import annotations

import pandas as pd

from .distances import distance_econ
from .statistics import annualized_sharpe
from .timing import (
    compute_factor_timing_weights,
    compute_portfolio_returns,
    compute_summary_by_percentile,
)

import plotly.graph_objects as go


def plot_raw_data_timeseries(
    raw_data_df: pd.DataFrame,
):
    """
    Plot raw variables with a dropdown selector.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure.
    """
    import plotly.graph_objects as go

    series_list = raw_data_df.columns.tolist()
    figure = go.Figure()

    for index, column in enumerate(series_list):
        series = raw_data_df[column].dropna()

        figure.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                mode="lines",
                name=column,
                visible=(index == 0),
            )
        )

    buttons = []

    for index, column in enumerate(series_list):
        visible = [False] * len(series_list)
        visible[index] = True

        buttons.append(
            {
                "label": column,
                "method": "update",
                "args": [
                    {"visible": visible},
                    {
                        "title": column,
                        "yaxis": {"title": column},
                    },
                ],
            }
        )

    figure.update_layout(
        updatemenus=[
            {
                "buttons": buttons,
                "direction": "down",
                "showactive": True,
                "x": 0.01,
                "xanchor": "left",
                "y": 1.15,
                "yanchor": "top",
            }
        ],
        title=series_list[0],
        xaxis_title="Date",
        yaxis_title=series_list[0],
        template="plotly_white",
        hovermode="x unified",
        height=650,
    )

    return figure


def plot_z_score_timeseries(
    raw_data_df: pd.DataFrame,
    z_scores_df: pd.DataFrame,
):
    """
    Plot raw and winsorized z-scores with a dropdown selector.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure.
    """
    import plotly.graph_objects as go

    series_list = raw_data_df.columns.tolist()
    figure = go.Figure()

    for index, column in enumerate(series_list):
        raw_column = f"{column}_z"
        winsorized_column = f"{column}_z_wins"

        raw_series = z_scores_df[raw_column].dropna()
        winsorized_series = (
            z_scores_df[winsorized_column]
            .dropna()
        )

        figure.add_trace(
            go.Scatter(
                x=raw_series.index,
                y=raw_series.values,
                mode="lines",
                name="raw z",
                opacity=0.5,
                visible=(index == 0),
            )
        )

        figure.add_trace(
            go.Scatter(
                x=winsorized_series.index,
                y=winsorized_series.values,
                mode="lines",
                name="winsorized z",
                line={"width": 3},
                visible=(index == 0),
            )
        )

    buttons = []

    for index, column in enumerate(series_list):
        visible = [False] * (2 * len(series_list))
        visible[2 * index] = True
        visible[2 * index + 1] = True

        buttons.append(
            {
                "label": column,
                "method": "update",
                "args": [
                    {"visible": visible},
                    {
                        "title": (
                            f"{column}: raw z-score and "
                            "winsorized z-score"
                        )
                    },
                ],
            }
        )

    figure.update_layout(
        updatemenus=[
            {
                "buttons": buttons,
                "direction": "down",
                "showactive": True,
                "x": 0.01,
                "xanchor": "left",
                "y": 1.15,
                "yanchor": "top",
            }
        ],
        title=(
            f"{series_list[0]}: raw z-score and "
            "winsorized z-score"
        ),
        xaxis_title="Date",
        yaxis_title="z-score",
        template="plotly_white",
        hovermode="x unified",
        height=650,
    )

    figure.add_hline(y=0, line_dash="dash")
    figure.add_hline(y=3, line_dash="dot")
    figure.add_hline(y=-3, line_dash="dot")

    return figure


def plot_cross_correlation_map(
    data_df: pd.DataFrame,
):
    """
    Plot the cross-correlation matrix of economic variables.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive heatmap.
    """
    import plotly.express as px

    cross_correlation_df = data_df.corr()

    figure = px.imshow(
        cross_correlation_df,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
        title="Cross-Correlation Map of Economic Variables",
    )

    figure.update_layout(
        height=700,
        width=900,
    )

    return figure


def plot_distance_econ(
    data_df: pd.DataFrame,
    target_date: str,
    exclusion_months: int = 36,
    pct_threshold: float = 0.15,
) -> dict:
    """
    Plot historical distances to one target month.

    Returns
    -------
    dict
        Distance tables and the percentile threshold.
    """
    import plotly.graph_objects as go

    data = data_df.copy()
    data.index = pd.to_datetime(data.index)
    target_timestamp = pd.to_datetime(target_date)

    if target_timestamp not in data.index:
        raise ValueError(
            f"{target_timestamp.date()} not found "
            "in dataframe index"
        )

    distance_df = distance_econ(
        data,
        target_timestamp.strftime("%Y-%m-%d"),
    ).copy()

    distance_df.index = pd.to_datetime(
        distance_df.index
    )

    mask_start = (
        target_timestamp
        - pd.DateOffset(months=exclusion_months)
    )

    eligible_df = distance_df.loc[
        distance_df.index < mask_start
    ].copy()

    masked_df = distance_df.loc[
        (distance_df.index >= mask_start)
        & (distance_df.index < target_timestamp)
    ].copy()

    threshold = eligible_df["distance"].quantile(
        pct_threshold
    )

    low_distance_df = eligible_df.loc[
        eligible_df["distance"] <= threshold
    ].copy()

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=distance_df.index,
            y=distance_df["distance"],
            mode="lines",
            name="Distance",
            hovertemplate=(
                "Date=%{x}<br>"
                "Distance=%{y:.3f}<extra></extra>"
            ),
        )
    )

    if not masked_df.empty:
        figure.add_trace(
            go.Scatter(
                x=masked_df.index,
                y=masked_df["distance"],
                mode="lines",
                name=(
                    f"Excluded window "
                    f"({exclusion_months}m before T)"
                ),
                line={"width": 3, "dash": "dot"},
                hovertemplate=(
                    "Date=%{x}<br>"
                    "Distance=%{y:.3f}<extra></extra>"
                ),
            )
        )

    if not low_distance_df.empty:
        figure.add_trace(
            go.Scatter(
                x=low_distance_df.index,
                y=low_distance_df["distance"],
                mode="markers",
                name=(
                    f"Lowest "
                    f"{int(pct_threshold * 100)}%"
                ),
                marker={
                    "size": 8,
                    "symbol": "circle",
                },
                hovertemplate=(
                    "Date=%{x}<br>"
                    "Distance=%{y:.3f}<extra></extra>"
                ),
            )
        )

    figure.add_vrect(
        x0=mask_start.to_pydatetime(),
        x1=target_timestamp.to_pydatetime(),
        opacity=0.18,
        line_width=0,
        annotation_text=(
            f"Excluded {exclusion_months}m"
        ),
        annotation_position="top left",
    )

    figure.add_shape(
        type="line",
        x0=target_timestamp.to_pydatetime(),
        x1=target_timestamp.to_pydatetime(),
        y0=0,
        y1=1,
        xref="x",
        yref="paper",
        line={
            "dash": "dash",
            "width": 1,
        },
    )

    figure.add_annotation(
        x=target_timestamp.to_pydatetime(),
        y=1,
        xref="x",
        yref="paper",
        text="T",
        showarrow=False,
        yanchor="bottom",
    )

    for date in low_distance_df.index:
        figure.add_vrect(
            x0=(
                date - pd.Timedelta(days=15)
            ).to_pydatetime(),
            x1=(
                date + pd.Timedelta(days=15)
            ).to_pydatetime(),
            opacity=0.18,
            line_width=0,
        )

    figure.update_layout(
        title=(
            "Historical distance to T = "
            f"{target_timestamp.date()}"
        ),
        xaxis_title="Date",
        yaxis_title="Euclidean distance",
        template="plotly_white",
        hovermode="x unified",
        height=650,
    )


    return {
        "figure": figure,
        "all_distances": distance_df,
        "eligible_distances": eligible_df,
        "excluded_window": masked_df,
        "low_distance_months": low_distance_df,
        "threshold": threshold,
    }


def plot_all_distance_histogram(
    data_df: pd.DataFrame,
    variables: list[str] | None = None,
    bins: int = 80,
    pct_line: float = 0.15,
) -> pd.DataFrame:
    """
    Compute all valid historical distances and plot their histogram.

    Returns
    -------
    pandas.DataFrame
        Stacked distance observations with a ``target_date`` column.
    """
    import plotly.express as px

    data = data_df.copy()
    data.index = pd.to_datetime(data.index)
    data = data.sort_index()

    if variables is not None:
        missing_variables = [
            variable
            for variable in variables
            if variable not in data.columns
        ]

        if missing_variables:
            raise ValueError(
                "Variables not found in dataframe: "
                f"{missing_variables}"
            )

        data = data[variables]

    all_distances = []

    for target_timestamp in data.index:
        try:
            distance_df = distance_econ(
                data,
                target_timestamp.strftime("%Y-%m-%d"),
            )
        except ValueError:
            continue

        if distance_df.empty:
            continue

        temporary_df = distance_df.copy()
        temporary_df["target_date"] = (
            target_timestamp
        )

        all_distances.append(temporary_df)

    if not all_distances:
        raise ValueError(
            "No valid distance data found."
        )

    all_distance_econ_df = (
        pd.concat(all_distances)
        .sort_index()
    )

    threshold = (
        all_distance_econ_df["distance"]
        .quantile(pct_line)
    )

    figure = px.histogram(
        all_distance_econ_df,
        x="distance",
        nbins=bins,
        title=(
            "Histogram of All Historical "
            "Economic Distances"
        ),
    )

    figure.add_vline(
        x=threshold,
        line_dash="dash",
        annotation_text=(
            f"{int(pct_line * 100)}th percentile"
        ),
    )

    figure.update_layout(
        template="plotly_white",
        xaxis_title="Distance",
        yaxis_title="Count",
        height=600,
    )
    
    #figure.show()
    return all_distance_econ_df, figure


def plot_distance_econ_ewma(
    distance_econ_ewma_df: pd.DataFrame,
):
    """
    Plot all EWMA distance series.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure.
    """
    import plotly.graph_objects as go

    figure = go.Figure()
    columns = distance_econ_ewma_df.columns.tolist()

    for index, column in enumerate(columns):
        series = (
            distance_econ_ewma_df[column]
            .dropna()
        )

        figure.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                mode="lines",
                name=column,
                visible=(
                    True
                    if index < min(3, len(columns))
                    else "legendonly"
                ),
                hovertemplate=(
                    "Date=%{x}<br>"
                    "Value=%{y:.4f}<extra>"
                    + column
                    + "</extra>"
                ),
            )
        )

    number_of_columns = len(columns)

    figure.update_layout(
        title="EWMA Distance Series",
        xaxis_title="Date",
        yaxis_title="EWMA distance",
        template="plotly_white",
        hovermode="x unified",
        height=650,
        legend={
            "orientation": "v",
            "yanchor": "top",
            "y": 1,
            "xanchor": "left",
            "x": 1.02,
        },
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.0,
                "y": 1.15,
                "showactive": False,
                "buttons": [
                    {
                        "label": "Show All",
                        "method": "update",
                        "args": [
                            {
                                "visible": (
                                    [True]
                                    * number_of_columns
                                )
                            }
                        ],
                    },
                    {
                        "label": "Hide All",
                        "method": "update",
                        "args": [
                            {
                                "visible": (
                                    ["legendonly"]
                                    * number_of_columns
                                )
                            }
                        ],
                    },
                    {
                        "label": "Show First 3",
                        "method": "update",
                        "args": [
                            {
                                "visible": [
                                    (
                                        True
                                        if index
                                        < min(
                                            3,
                                            number_of_columns,
                                        )
                                        else "legendonly"
                                    )
                                    for index in range(
                                        number_of_columns
                                    )
                                ]
                            }
                        ],
                    },
                ],
            }
        ],
        margin={"r": 220},
    )

    return figure


def plot_factor_timing_percentiles(
    ff6_df,
    economic_variables_df,
    start_date,
    percentiles,
    factor_cols=None,
    normalization="gross",
    exclusion_months=36,
    ):
    """
    Pure Plotly version. No ipywidgets required.

    Plots:
    - Long-only equal-weighted FF6 benchmark
    - Timing portfolios for each percentile

    Buttons allow showing:
    - all lines
    - benchmark only
    - each percentile strategy individually
    """

    if factor_cols is None:
        factor_cols = ["MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM"]

    ff6 = ff6_df.copy()
    ff6.index = pd.to_datetime(ff6.index).to_period("M").to_timestamp("M")
    ff6 = ff6.sort_index()

    start_date = pd.to_datetime(start_date).to_period("M").to_timestamp("M")
    ff6 = ff6.loc[ff6.index >= start_date, factor_cols]

    # Long-only equal-weighted benchmark
    benchmark_returns = ff6[factor_cols].mean(axis=1)
    benchmark_cum = (1 + benchmark_returns).cumprod()

    traces = []
    trace_names = []

    benchmark_sharpe = annualized_sharpe(benchmark_returns)
    benchmark_label = (
    f"Benchmark | "
    f"CumRet={(benchmark_cum.iloc[-1] - 1) * 100:.1f}% | "
    f"Corr=1.00 | "
    f"Sharpe={benchmark_sharpe:.2f}"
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

    for p in percentiles:
        weights_df = compute_factor_timing_weights(
            ff6_df=ff6_df,
            economic_variables_df=economic_variables_df,
            start_date=start_date,
            percentile=p,
            factor_cols=factor_cols,
            exclusion_months=exclusion_months,
        )

        portfolio_returns = compute_portfolio_returns(
            weights_df=weights_df,
            ff6_df=ff6_df,
            factor_cols=factor_cols,
            normalization=normalization
        )

        common_dates = portfolio_returns.index.intersection(benchmark_returns.index)

        portfolio_returns = portfolio_returns.loc[common_dates]
        benchmark_aligned = benchmark_returns.loc[common_dates]

        corr = portfolio_returns.corr(benchmark_aligned)
        portfolio_cum = (1 + portfolio_returns).cumprod()

        
        sharpe = annualized_sharpe(portfolio_returns)
        

        label = (
            f"Timing p={p} | "
            f"CumRet={(portfolio_cum.iloc[-1] - 1) * 100:.1f}% | "
            f"Corr={corr:.2f} | "
            f"Sharpe={sharpe:.2f}"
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

        trace_names.append(f"p={p}")

        results[f"p={p}"] = {
        "returns": portfolio_returns,
        "cum_returns": portfolio_cum,
        "corr": corr,
        "sharpe": sharpe,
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
            args=[{"visible": [i == 0 for i in range(n)]}],
        )
    )

    for i, name in enumerate(trace_names):
        buttons.append(
            dict(
                label=name,
                method="update",
                args=[{"visible": [j == i for j in range(n)]}],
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


def plot_summary_by_percentile(
    ff6_df,
    economic_variables_df,
    start_date,
    normalization="gross",
    factor_cols=None,
    percentiles=None,
    n_jobs=1,
    verbose=0,
    backend="loky",
    exclusion_months=36,
):
    """
    Compute and plot timing summaries across factors and percentiles.

    Parameters
    ----------
    n_jobs : int, default 1
        Number of calculation workers. Use 1 for sequential execution, a
        positive integer such as 4 for controlled parallelism, or -1 for all
        available cores.
    verbose : int, default 0
        Joblib progress-reporting level.
    backend : str, default "loky"
        Joblib backend used when n_jobs is not 1.

    Returns
    -------
    plot_df : pandas.DataFrame
        Long-format calculation results.
    fig : plotly.graph_objects.Figure
        Dropdown Plotly figure.

    Notes
    -----
    Only the factor-case/percentile calculations are parallelized. Plotly
    figure creation is performed once in the main process.
    """
    import plotly.graph_objects as go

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

    factor_cases = {
        "All Factors": list(factor_cols)
    }
    for factor in factor_cols:
        factor_cases[factor] = [factor]

    metrics = [
        "portfolio_total_return",
        "benchmark_total_return",
        "total_spread_Port_minus_Bench",
        "pct_obs_Portfolio > Benchmark",
        "pct_obs_Portfolio = Benchmark",
        "pct_obs_Benchmark > Portfolio",
        "pct_factor_timing",
    ]

    plot_df = compute_summary_by_percentile(
        ff6_df=ff6_df,
        economic_variables_df=economic_variables_df,
        start_date=start_date,
        normalization=normalization,
        factor_cols=factor_cols,
        percentiles=percentiles,
        n_jobs=n_jobs,
        verbose=verbose,
        backend=backend,
        exclusion_months=exclusion_months,
        
    )

    fig = go.Figure()
    trace_factor_cases = []

    for case_name in factor_cases:
        for metric in metrics:
            subset = plot_df[
                (plot_df["factor_case"] == case_name)
                & (plot_df["metric"] == metric)
            ].sort_values("percentile")

            fig.add_trace(
                go.Scatter(
                    x=subset["percentile"],
                    y=subset["value"],
                    mode="lines+markers",
                    name=metric,
                    visible=(case_name == "All Factors"),
                    hovertemplate=(
                        f"Factor Case: {case_name}<br>"
                        f"Metric: {metric}<br>"
                        "Percentile: %{x}<br>"
                        "Value: %{y:.2%}<extra></extra>"
                    ),
                )
            )

            trace_factor_cases.append(case_name)

    buttons = []

    for case_name in factor_cases:
        buttons.append(
            {
                "label": case_name,
                "method": "update",
                "args": [
                    {
                        "visible": [
                            trace_case == case_name
                            for trace_case in trace_factor_cases
                        ]
                    },
                    {
                        "title": (
                            "Timing Summary by Percentile: "
                            f"{case_name}"
                        )
                    },
                ],
            }
        )

    fig.update_layout(
        title="Timing Summary by Percentile: All Factors",
        xaxis_title="Percentile",
        yaxis_title="Value",
        hovermode="x unified",
        template="plotly_white",
        height=750,
        legend_title="Metric",
        yaxis={"tickformat": ".2%"},
        updatemenus=[
            {
                "type": "dropdown",
                "buttons": buttons,
                "direction": "down",
                "x": 0.01,
                "y": 1.15,
                "showactive": True,
            }
        ],
    )

    return plot_df, fig


"""
Plotly Figure Export Utilities
==============================

Utilities for exporting interactive Plotly figures to static files,
particularly vector PDF figures for LaTeX documents.

The module provides three functions:

1. make_plotly_filename
   Generate a filesystem-safe filename from a figure title or dropdown
   selection label. The default output directory is "figures" and the
   default extension is "pdf".

2. export_plotly_figure
   Export a Plotly figure in its current Python-defined state.
   All dropdown menus are removed from the exported copy.
   The original figure remains unchanged.

3. export_plotly_selection
   Export a specific dropdown selection from a Plotly figure.
   The selection can be specified by its label or zero-based index.
   The function applies the selected trace visibility and supported
   layout updates before removing all dropdown menus.

Common Features
---------------
- Supported formats include PDF, SVG, and PNG.
- Output filenames can be generated automatically.
- Output directories are created if necessary.
- Original interactive figures are never modified.
- Dropdown menus are removed from saved figures.
- Exported figures are not displayed again in Jupyter.
- Export functions return the saved filename as a string.

Examples
--------
Generate a filename:

    filename = make_plotly_filename(
        "Timing p=45",
        directory="figures/timing",
    )

Export a figure without selecting a dropdown option:

    export_plotly_figure(
        fig,
        filename="figures/economic_variables.pdf",
    )

Export a specific dropdown selection:

    export_plotly_selection(
        fig,
        selection="us_equity_price_proxy",
        filename="figures/us_equity_price_proxy.pdf",
    )

Export using an automatically generated filename:

    export_plotly_selection(
        fig,
        selection="us_equity_price_proxy",
    )

Export all dropdown selections:

    for i, button in enumerate(fig.layout.updatemenus[0].buttons):
        export_plotly_selection(
            fig,
            selection=i,
            filename=make_plotly_filename(
                button.label,
                directory="figures/economic_variables",
            ),
        )

Notes
-----
- Exporting requires Plotly and Kaleido.
- The REGIMES environment uses Plotly 5.9.0 and Kaleido 0.2.1.
- Vector PDF is recommended for LaTeX publications.
- Interactive dropdown selections made in the browser do not modify
  the underlying Python figure object.
- export_plotly_figure saves the Python-defined visibility state.
- export_plotly_selection explicitly applies the requested selection.
- Standard Plotly dropdown methods ('update', 'restyle', 'relayout')
  are supported.
- For figures containing multiple dropdown menus, use menu_index
  to specify which menu controls the exported selection.
- Generated filenames should be unique to avoid overwriting files.

Integration
-----------
The utilities can be exposed through the package __init__.py:

    from .plotting import (
        make_plotly_filename,
        export_plotly_figure,
        export_plotly_selection,
    )

Existing plotting functions do not require modification, provided
they return a Plotly figure object.

All exports operate on deep copies of the supplied figures.
"""






import copy
import re
from pathlib import Path


def make_plotly_filename(
    name,
    directory="figures",
    extension="pdf",
):
    """
    Create a safe filename from a title or dropdown label.
    """

    name = str(name).strip().lower()
    name = re.sub(r"[^a-z0-9_-]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_-")

    if not name:
        name = "figure"

    extension = extension.lstrip(".")

    return str(Path(directory) / f"{name}.{extension}")


def export_plotly_figure(
    fig,
    filename=None,
    width=1400,
    height=750,
    scale=1,
    margin=None,
):
    """
    Save a Plotly figure to PDF, SVG or PNG.

    - Removes all Plotly dropdown menus.
    - Does not modify the original figure.
    - Does not display the exported figure.
    - Automatically generates a filename if needed.

    Returns the saved filename as a string.
    """

    fig_export = copy.deepcopy(fig)

    # Remove ALL dropdown menus from exported figure
    fig_export.layout.updatemenus = ()

    if margin is None:
        margin = dict(l=80, r=80, t=100, b=80)

    fig_export.update_layout(
        width=width,
        height=height,
        margin=margin,
    )

    if filename is None:
        title = (
            fig_export.layout.title.text
            or "figure"
        )
        filename = make_plotly_filename(title)

    output_path = Path(filename)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig_export.write_image(
        str(output_path),
        width=width,
        height=height,
        scale=scale,
    )

    print(f"Saved: {output_path}")

    # Return filename, NOT figure
    return str(output_path)


def export_plotly_selection(
    fig,
    selection,
    filename=None,
    menu_index=0,
    width=1400,
    height=750,
    scale=1,
    margin=None,
):
    """
    Save a specific Plotly dropdown selection.

    - Applies the requested dropdown choice.
    - Removes all dropdown menus.
    - Does not modify the original figure.
    - Does not display the exported figure.
    - Automatically generates a filename if needed.

    selection : str or int
        Dropdown label or zero-based button index.

    Returns the saved filename as a string.
    """

    fig_export = copy.deepcopy(fig)

    menus = list(fig_export.layout.updatemenus or [])

    if not menus:
        raise ValueError(
            "Figure contains no dropdown menus."
        )

    if not 0 <= menu_index < len(menus):
        raise IndexError(
            f"Invalid menu_index={menu_index}"
        )

    buttons = list(menus[menu_index].buttons)

    # Identify requested dropdown button
    if isinstance(selection, int):

        if not 0 <= selection < len(buttons):
            raise IndexError(
                f"Invalid selection index: {selection}"
            )

        button = buttons[selection]

    else:

        matches = [
            b for b in buttons
            if b.label == selection
        ]

        if not matches:
            available = [b.label for b in buttons]
            raise ValueError(
                f"Selection '{selection}' not found.\n"
                f"Available: {available}"
            )

        button = matches[0]

    method = button.method
    args = list(button.args or [])

    # Apply the dropdown operation
    if method == "update":

        fig_export.plotly_update(
            restyle_data=args[0] if len(args) > 0 else {},
            relayout_data=args[1] if len(args) > 1 else {},
            trace_indexes=args[2] if len(args) > 2 else None,
        )

    elif method == "restyle":

        fig_export.plotly_restyle(
            restyle_data=args[0] if len(args) > 0 else {},
            trace_indexes=args[1] if len(args) > 1 else None,
        )

    elif method == "relayout":

        fig_export.plotly_relayout(
            args[0] if args else {}
        )

    else:
        raise ValueError(
            f"Unsupported dropdown method: {method}"
        )

    # Generate filename from selected label
    if filename is None:
        filename = make_plotly_filename(button.label)

    # Save figure, removing dropdowns
    return export_plotly_figure(
        fig=fig_export,
        filename=filename,
        width=width,
        height=height,
        scale=scale,
        margin=margin,
    )


# Wrapper to export all figures

def export_plotly_all(
    fig,
    directory="figures",
    extension="pdf",
    menu_index=0,
    **kwargs,
):
    """
    Export all dropdown selections, or the figure itself if no
    dropdown exists.

    Parameters
    ----------
    fig : plotly.graph_objects.Figure
        Figure to export.
    directory : str
        Output directory.
    extension : str
        Output format (pdf, svg, png).
    menu_index : int
        Dropdown menu index.
    **kwargs
        Additional options passed to export functions
        (width, height, scale, margin).

    Returns
    -------
    list[str]
        Paths of exported files.
    """

    saved_files = []

    menus = list(fig.layout.updatemenus or [])

    if menus:
        buttons = menus[menu_index].buttons

        for i, button in enumerate(buttons):

            filename = make_plotly_filename(
                button.label,
                directory=directory,
                extension=extension,
            )

            saved_files.append(
                export_plotly_selection(
                    fig,
                    selection=i,
                    filename=filename,
                    menu_index=menu_index,
                    **kwargs,
                )
            )

    else:
        saved_files.append(
            export_plotly_figure(
                fig,
                filename=make_plotly_filename(
                    fig.layout.title.text or "figure",
                    directory=directory,
                    extension=extension,
                ),
                **kwargs,
            )
        )

    return saved_files
