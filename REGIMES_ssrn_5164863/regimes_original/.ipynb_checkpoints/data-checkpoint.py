"""
regimes_original.data
=====================

Data-access functions used by the reference implementation of the original
REGIMES academic paper.

The functions in this module reproduce the data-loading behavior currently
used by the notebook:

- ``load_fred_csv`` downloads one FRED series through the FRED CSV endpoint.
- ``load_cboe_vix`` downloads the CBOE historical VIX CSV file.
- ``load_ff6_data`` downloads the Fama-French five factors and momentum,
  merges them, converts percent values to decimal returns, and optionally
  writes the resulting table to Excel.

Scope
-----
This first migration step deliberately leaves all transformations and
analytical functions in the notebook. No methodology has been changed.

Network dependency
------------------
All functions in this module require an active internet connection and depend
on the format and availability of external data providers.
"""

from __future__ import annotations

import time
from pathlib import Path
from urllib.error import HTTPError, URLError

import pandas as pd


def load_fred_csv(
    series_id: str,
    max_retries: int = 2,
    sleep_seconds: int = 3,
) -> pd.Series:
    """
    Download a single FRED series from the FRED CSV endpoint.

    The implementation mirrors the original notebook. It tries two equivalent
    FRED URLs and retries each URL when a network-related exception occurs.

    Parameters
    ----------
    series_id : str
        FRED series identifier, for example ``"TB3MS"`` or ``"GS10"``.
    max_retries : int, default 2
        Maximum number of attempts for each candidate URL.
    sleep_seconds : int, default 3
        Number of seconds to pause after a failed network attempt.

    Returns
    -------
    pandas.Series
        Numeric observations indexed by date. The series name is set to
        ``series_id``.

    Raises
    ------
    KeyError
        If the downloaded table contains neither a ``date`` column nor an
        ``observation_date`` column.
    RuntimeError
        If every retry for both FRED URLs fails.

    Notes
    -----
    Missing or nonnumeric FRED values are converted to ``NaN``. Rows with an
    invalid date are removed, but rows with a valid date and missing value are
    retained.

    This function performs data access only. Monthly resampling and other
    transformations remain separate operations.
    """
    urls = [
        f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}",
        (
            "https://fred.stlouisfed.org/graph/fredgraph.csv"
            f"?cosd=1900-01-01&coed=2099-12-31&id={series_id}"
        ),
    ]

    last_error: Exception | None = None

    for url in urls:
        for attempt in range(1, max_retries + 1):
            try:
                frame = pd.read_csv(url)
                frame.columns = [column.strip().lower() for column in frame.columns]

                if "date" in frame.columns:
                    date_column = "date"
                elif "observation_date" in frame.columns:
                    date_column = "observation_date"
                else:
                    raise KeyError(
                        "No date column found in FRED data for "
                        f"{series_id}. Columns: {frame.columns}"
                    )

                value_columns = [
                    column for column in frame.columns if column != date_column
                ]
                value_column = value_columns[0]

                frame[date_column] = pd.to_datetime(
                    frame[date_column],
                    errors="coerce",
                )
                frame[value_column] = pd.to_numeric(
                    frame[value_column],
                    errors="coerce",
                )
                frame = (
                    frame.dropna(subset=[date_column])
                    .set_index(date_column)
                    .sort_index()
                )

                series = frame[value_column]
                series.name = series_id
                return series

            except (HTTPError, URLError, TimeoutError) as error:
                last_error = error
                print(
                    f"{series_id}: attempt {attempt}/{max_retries} failed. "
                    "Retrying..."
                )
                time.sleep(sleep_seconds)

    raise RuntimeError(
        f"Failed to download {series_id} after retries. "
        f"Last error: {last_error}"
    )


def load_cboe_vix() -> pd.Series:
    """
    Download the historical daily VIX closing series from CBOE.

    Returns
    -------
    pandas.Series
        Daily VIX close indexed by date. The series is named ``"VIXCLS"``.

    Notes
    -----
    This reproduces the notebook's direct CBOE CSV fallback used when the FRED
    VIX endpoint is unavailable. The returned data are daily; monthly
    aggregation remains the responsibility of the calling code.

    The function assumes that the CBOE file contains ``DATE`` and ``CLOSE``
    columns.
    """
    url = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"

    frame = pd.read_csv(url)
    frame.columns = [column.strip().upper() for column in frame.columns]
    frame["DATE"] = pd.to_datetime(frame["DATE"], errors="coerce")
    frame["CLOSE"] = pd.to_numeric(frame["CLOSE"], errors="coerce")
    frame = frame.dropna(subset=["DATE"]).set_index("DATE").sort_index()

    series = frame["CLOSE"]
    series.name = "VIXCLS"
    return series


def load_ff6_data(
    start: str = "1900-01-01",
    end: str | None = None,
    save_path: str | Path = "ff6_monthly.xlsx",
) -> pd.DataFrame:
    """
    Download monthly Fama-French five-factor and momentum data.

    The two source datasets are joined on their common monthly observations.
    Column names and units are then converted to the conventions used in the
    REGIMES project.

    Parameters
    ----------
    start : str, default "1900-01-01"
        Earliest requested observation date.
    end : str or None, default None
        Optional inclusive end-date filter.
    save_path : str or pathlib.Path, default "ff6_monthly.xlsx"
        Excel path to which the completed DataFrame is written. This preserves
        the original notebook behavior, which always saves an Excel copy.

    Returns
    -------
    pandas.DataFrame
        Monthly factor returns with a month-end ``DatetimeIndex``. Percent
        values from the source are divided by 100, so all returns are decimal
        returns.

    Notes
    -----
    The expected columns are:

    ``MKT_RF, SMB, HML, RMW, CMA, RF, MOM``.

    The function imports ``pandas_datareader`` inside the function so that the
    rest of the package can still be imported when that optional dependency is
    unavailable.

    No transformation beyond the original notebook's merge, rename, unit
    conversion, date conversion, filtering, and Excel save is performed.
    """
    try:
        import pandas_datareader.data as web
    except ImportError as error:
        raise ImportError(
            "load_ff6_data requires pandas-datareader. Install it in the "
            "active environment before calling this function."
        ) from error

    ff5 = web.DataReader(
        "F-F_Research_Data_5_Factors_2x3",
        "famafrench",
        start=start,
    )[0]

    momentum = web.DataReader(
        "F-F_Momentum_Factor",
        "famafrench",
        start=start,
    )[0]

    frame = ff5.join(momentum, how="inner")
    frame = frame.rename(
        columns={
            "Mkt-RF": "MKT_RF",
            "Mom": "MOM",
        }
    )
    frame = frame / 100
    frame.index = frame.index.to_timestamp("M")
    frame.index.name = "Date"

    if end is not None:
        frame = frame.loc[:end]

    output_path = Path(save_path)
    frame.to_excel(output_path)

    return frame
