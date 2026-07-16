"""
regimes_original.data
=====================

External data access for REGIMES Original.
"""

from __future__ import annotations

import time
from pathlib import Path
from urllib.error import HTTPError, URLError

import pandas as pd


def load_fred_csv(series_id: str, max_retries: int = 2, sleep_seconds: int = 3) -> pd.Series:
    urls = [
        f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}",
        f"https://fred.stlouisfed.org/graph/fredgraph.csv?cosd=1900-01-01&coed=2099-12-31&id={series_id}",
    ]
    last_error = None
    for url in urls:
        for attempt in range(1, max_retries + 1):
            try:
                frame = pd.read_csv(url)
                frame.columns = [c.strip().lower() for c in frame.columns]
                if "date" in frame.columns:
                    date_col = "date"
                elif "observation_date" in frame.columns:
                    date_col = "observation_date"
                else:
                    raise KeyError(f"No date column found for {series_id}")
                value_col = [c for c in frame.columns if c != date_col][0]
                frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
                frame[value_col] = pd.to_numeric(frame[value_col], errors="coerce")
                frame = frame.dropna(subset=[date_col]).set_index(date_col).sort_index()
                series = frame[value_col]
                series.name = series_id
                return series
            except (HTTPError, URLError, TimeoutError) as error:
                last_error = error
                print(f"{series_id}: attempt {attempt}/{max_retries} failed. Retrying...")
                time.sleep(sleep_seconds)
    raise RuntimeError(f"Failed to download {series_id}. Last error: {last_error}")


def load_cboe_vix() -> pd.Series:
    url = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
    frame = pd.read_csv(url)
    frame.columns = [c.strip().upper() for c in frame.columns]
    frame["DATE"] = pd.to_datetime(frame["DATE"], errors="coerce")
    frame["CLOSE"] = pd.to_numeric(frame["CLOSE"], errors="coerce")
    frame = frame.dropna(subset=["DATE"]).set_index("DATE").sort_index()
    series = frame["CLOSE"]
    series.name = "VIXCLS"
    return series


def load_ff6_data(
    start: str = "1900-01-01",
    end: str | None = None,
    save_path: str | Path | None = "ff6_data.xlsx",
) -> pd.DataFrame:
    """
    Download monthly Fama-French five factors plus Momentum.

    The source data are converted from percentages to decimal returns and the
    index is converted to month-end timestamps. When ``save_path`` is not None,
    the result is saved to Excel for later replay without another API call.
    """
    try:
        import pandas_datareader.data as web
    except ImportError as error:
        raise ImportError("load_ff6_data requires pandas-datareader") from error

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

    ff6_df = ff5.join(momentum, how="inner")
    ff6_df = ff6_df.rename(columns={"Mkt-RF": "MKT_RF", "Mom": "MOM"})
    ff6_df = ff6_df / 100
    ff6_df.index = ff6_df.index.to_timestamp("M")
    ff6_df.index.name = "Date"

    if end is not None:
        ff6_df = ff6_df.loc[:end]

    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        ff6_df.to_excel(output_path, sheet_name="ff6_data")

    return ff6_df


def load_ff6_excel_data(
    file_path: str | Path = "ff6_data.xlsx",
    sheet_name: str | int = "ff6_data",
) -> pd.DataFrame:
    """Load previously saved FF6 data without calling the API."""
    input_path = Path(file_path)
    if not input_path.exists():
        raise FileNotFoundError(f"FF6 workbook not found: {input_path}")

    try:
        ff6_df = pd.read_excel(
            input_path,
            sheet_name=sheet_name,
            index_col=0,
        )
    except ValueError:
        # Backward compatibility with older workbooks whose only sheet used
        # Excel's default sheet name.
        ff6_df = pd.read_excel(input_path, sheet_name=0, index_col=0)

    ff6_df.index = pd.to_datetime(ff6_df.index, errors="raise")
    ff6_df.index = ff6_df.index.to_period("M").to_timestamp("M")
    ff6_df.index.name = "Date"
    ff6_df = ff6_df.sort_index()
    return ff6_df
