#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DRF Taiwan Equity Research
Fully reproducible GitHub Actions pipeline.

Data sources:
- Yahoo Finance via yfinance: adjusted stock prices and corporate actions.
- TWSE MFI94U: official Taiwan weighted stock price total-return index.
- TWSE STOCK_DAY / TPEx tradingStock: official raw prices used to validate and
  reconstruct missing Yahoo adjusted-close observations only when the local
  adjustment factor is stable and no nearby corporate action is present.

Research design:
- Data start: 2013-01-01
- Backtest start: 2014-01-01
- End date: current date (inclusive, subject to source availability)
- DRP: average stock daily return on market-down days in the trailing 252
  official market sessions; at least 30 valid downside observations.
- Monthly formation; five equal-weight portfolios; DRF = Q5 - Q1.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# -----------------------------
# Configuration
# -----------------------------
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
RAW = OUT / "data" / "raw"
PROC = OUT / "data" / "processed"
TABLES = OUT / "results" / "tables"
FIGURES = OUT / "results" / "figures"
REPORTS = OUT / "reports"
for folder in (RAW, PROC, TABLES, FIGURES, REPORTS):
    folder.mkdir(parents=True, exist_ok=True)

DATA_START = pd.Timestamp(os.getenv("DRF_DATA_START", "2013-01-01"))
RESEARCH_START = pd.Timestamp(os.getenv("DRF_RESEARCH_START", "2014-01-01"))
LOOKBACK = int(os.getenv("DRF_LOOKBACK", "252"))
MIN_DOWNSIDE = int(os.getenv("DRF_MIN_DOWNSIDE", "30"))
MIN_OVERLAP = int(os.getenv("DRF_MIN_OVERLAP", "3"))
FACTOR_CV_MAX = float(os.getenv("DRF_FACTOR_CV_MAX", "0.001"))
FACTOR_WINDOW_DAYS = int(os.getenv("DRF_FACTOR_WINDOW_DAYS", "10"))
HOLDING_PERIODS = [1, 2, 3, 6, 12, 24]
MARKET_TICKER = "^TWII"

TWSE_STOCKS = [
    "2330.TW", "2317.TW", "2454.TW", "2308.TW", "2303.TW",
    "2382.TW", "2881.TW", "2882.TW", "2886.TW", "2891.TW",
    "2884.TW", "2885.TW", "2002.TW", "1301.TW", "1303.TW",
    "1326.TW", "1216.TW", "1101.TW", "2603.TW", "2615.TW",
    "2618.TW", "2379.TW", "3034.TW", "3008.TW", "3711.TW"
]
TPEX_STOCKS = ["6488.TWO", "5347.TWO", "3105.TWO", "6147.TWO", "8299.TWO"]
STOCKS = TWSE_STOCKS + TPEX_STOCKS
TICKERS = STOCKS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(REPORTS / "drf_run.log", encoding="utf-8")
    ],
)
log = logging.getLogger("DRF")


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def parse_roc_date(value: Any) -> pd.Timestamp | pd.NaT:
    s = str(value).strip().replace("年", "/").replace("月", "/").replace("日", "")
    m = re.search(r"(\d{2,4})[/-](\d{1,2})[/-](\d{1,2})", s)
    if not m:
        return pd.NaT
    year, month, day = map(int, m.groups())
    if year < 1911:
        year += 1911
    try:
        return pd.Timestamp(year=year, month=month, day=day)
    except ValueError:
        return pd.NaT


def clean_num(value: Any) -> float:
    if value is None:
        return np.nan
    return pd.to_numeric(
        str(value).replace(",", "").replace("--", "").strip(),
        errors="coerce"
    )


def request_json(session: requests.Session, url: str, params: dict,
                 retries: int = 4) -> dict:
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            response = session.get(url, params=params, timeout=45)
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(attempt * 1.5)
    raise RuntimeError(f"API request failed after {retries} attempts: {last_exc}")


def download_yahoo() -> pd.DataFrame:
    end_str = (pd.Timestamp.now(tz="Asia/Taipei").normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    rows = []
    failed = []
    log.info("Downloading %d Yahoo symbols from %s to %s (end exclusive)",
             len(TICKERS), DATA_START.date(), end_str)

    for ticker in TICKERS:
        try:
            hist = yf.Ticker(ticker).history(
                start=DATA_START.strftime("%Y-%m-%d"),
                end=end_str,
                auto_adjust=False,
                actions=True,
                repair=False
            )
            if hist.empty:
                failed.append({"Ticker": ticker, "Error": "EMPTY_HISTORY"})
                log.warning("Yahoo returned no rows: %s", ticker)
                continue
            idx = pd.to_datetime(hist.index)
            if getattr(idx, "tz", None) is not None:
                idx = idx.tz_localize(None)
            hist = hist.copy()
            hist["Date"] = idx.normalize()
            for col in ["Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]:
                if col not in hist.columns:
                    hist[col] = np.nan
            part = pd.DataFrame({
                "Date": hist["Date"],
                "Ticker": ticker,
                "Close": pd.to_numeric(hist["Close"], errors="coerce").to_numpy(),
                "Adj_Close": pd.to_numeric(hist["Adj Close"], errors="coerce").to_numpy(),
                "Volume": pd.to_numeric(hist["Volume"], errors="coerce").to_numpy(),
                "Dividends": pd.to_numeric(hist["Dividends"], errors="coerce").fillna(0).to_numpy(),
                "Stock_Splits": pd.to_numeric(hist["Stock Splits"], errors="coerce").fillna(0).to_numpy(),
            })
            rows.append(part)
            log.info("Yahoo %s: %d rows", ticker, len(part))
        except Exception as exc:
            failed.append({"Ticker": ticker, "Error": repr(exc)})
            log.exception("Yahoo download failed for %s", ticker)
        time.sleep(0.25)

    if not rows:
        raise RuntimeError("Yahoo returned no usable data for any ticker.")
    raw = pd.concat(rows, ignore_index=True)
    raw = raw.drop_duplicates(["Date", "Ticker"], keep="last").sort_values(["Ticker", "Date"])
    save_csv(raw, RAW / "yahoo_raw_prices.csv")
    save_csv(pd.DataFrame(failed, columns=["Ticker", "Error"]), TABLES / "yahoo_download_failures.csv")
    missing = sorted(set(TICKERS) - set(raw["Ticker"].unique()))
    if missing:
        raise RuntimeError(f"Yahoo download missing required symbols: {missing}")
    return raw


def download_market_total_return(session: requests.Session) -> pd.DataFrame:
    """
    Prefer the official TWSE MFI94U total-return index.
    If TWSE blocks the API (e.g. HTTP 428), fall back to Yahoo ^TWII
    for the ENTIRE sample, never mixing index sources. The fallback is a
    price-index proxy, not a total-return index, and is explicitly reported.
    """
    start = DATA_START.to_period("M")
    end = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None).to_period("M")
    months = pd.period_range(start, end, freq="M")
    rows, failures = [], []
    url = "https://www.twse.com.tw/indicesReport/MFI94U"
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
        "Referer": "https://www.twse.com.tw/",
        "Accept": "application/json, text/plain, */*",
    })
    for period in months:
        params = {"response": "json", "date": period.strftime("%Y%m") + "01"}
        try:
            js = request_json(session, url, params)
            if str(js.get("stat", "")).upper() != "OK":
                failures.append({"YearMonth": str(period), "Error": str(js.get("stat"))})
                continue
            for row in js.get("data", []):
                if len(row) < 2:
                    continue
                date = parse_roc_date(row[0])
                value = clean_num(row[1])
                if pd.notna(date) and pd.notna(value) and value > 0:
                    rows.append({"Date": date, "Market_TR_Index": value})
        except Exception as exc:
            failures.append({"YearMonth": str(period), "Error": repr(exc)})
            log.warning("Official MFI94U download failed for %s: %s", period, exc)
        time.sleep(0.15)

    source = "TWSE_MFI94U_OFFICIAL_TOTAL_RETURN"
    if failures:
        log.warning(
            "TWSE MFI94U failed for %d months; switching to one consistent Yahoo ^TWII "
            "price-index series for the FULL sample. This is not a total-return index.",
            len(failures)
        )
        try:
            end_str = (pd.Timestamp.now(tz="Asia/Taipei").normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            hist = yf.Ticker("^TWII").history(
                start=DATA_START.strftime("%Y-%m-%d"),
                end=end_str,
                auto_adjust=False,
                actions=False,
                repair=False,
            )
            if hist.empty or "Close" not in hist.columns:
                raise RuntimeError("Yahoo ^TWII returned no usable Close data.")
            idx = pd.DatetimeIndex(hist.index)
            if idx.tz is not None:
                idx = idx.tz_localize(None)
            market = pd.DataFrame({
                "Date": idx.normalize(),
                "Market_TR_Index": pd.to_numeric(hist["Close"], errors="coerce").to_numpy(),
            })
            market = market.dropna().query("Market_TR_Index > 0")
            source = "YAHOO_^TWII_PRICE_INDEX_PROXY_NOT_TOTAL_RETURN"
            save_csv(pd.DataFrame(failures, columns=["YearMonth", "Error"]), TABLES / "market_download_failures.csv")
        except Exception as exc:
            save_csv(pd.DataFrame(failures, columns=["YearMonth", "Error"]), TABLES / "market_download_failures.csv")
            raise RuntimeError(
                f"TWSE MFI94U failed ({len(failures)} months) and Yahoo ^TWII fallback failed: {exc}"
            ) from exc
    else:
        market = pd.DataFrame(rows, columns=["Date", "Market_TR_Index"])

    if market.empty:
        raise RuntimeError("No usable market index observations were downloaded.")
    market["Date"] = pd.to_datetime(market["Date"]).dt.normalize()
    market = market.drop_duplicates("Date").sort_values("Date").reset_index(drop=True)
    market["Market_TR_Return"] = market["Market_TR_Index"].pct_change(fill_method=None)
    save_csv(market, RAW / "taiex_total_return.csv")
    save_csv(market[["Date", "Market_TR_Return"]], PROC / "market_total_returns.csv")
    save_csv(pd.DataFrame(failures, columns=["YearMonth", "Error"]), TABLES / "market_download_failures.csv")
    save_csv(pd.DataFrame([{
        "Market_Data_Source": source,
        "Is_Total_Return_Index": source == "TWSE_MFI94U_OFFICIAL_TOTAL_RETURN",
        "Start_Date": market["Date"].min().date(),
        "End_Date": market["Date"].max().date(),
        "Observations": len(market),
        "TWSE_Failed_Months": len(failures),
        "Method_Note": (
            "Official TWSE MFI94U total-return index."
            if not failures else
            "Yahoo Finance ^TWII closing price index used consistently for the full sample; "
            "does not include dividends and must be described as a market price-index proxy."
        ),
    }]), REPORTS / "market_data_source.json")
    log.info(
        "Market data source=%s, rows=%d, range=%s to %s, TWSE failed months=%d",
        source, len(market), market["Date"].min().date(), market["Date"].max().date(), len(failures)
    )
    if market["Date"].min() > DATA_START + pd.Timedelta(days=31):
        raise RuntimeError("Market index starts too late; the 252-session prehistory is incomplete.")
    return market

def download_twse_month(session: requests.Session, ticker: str, period: pd.Period) -> pd.DataFrame:
    url = "https://www.twse.com.tw/exchangeReport/STOCK_DAY"
    params = {
        "response": "json",
        "date": period.strftime("%Y%m") + "01",
        "stockNo": ticker.replace(".TW", "")
    }
    js = request_json(session, url, params)
    if str(js.get("stat", "")).upper() != "OK":
        raise RuntimeError(f"TWSE stat={js.get('stat')}")
    df = pd.DataFrame(js.get("data", []), columns=js.get("fields", []))
    if df.empty:
        return pd.DataFrame(columns=["Date", "Ticker", "Official_Close"])
    df.columns = [str(c).replace(" ", "").strip() for c in df.columns]
    if not {"日期", "收盤價"}.issubset(df.columns):
        raise RuntimeError(f"Unexpected TWSE fields: {df.columns.tolist()}")
    out = pd.DataFrame({
        "Date": df["日期"].map(parse_roc_date),
        "Ticker": ticker,
        "Official_Close": df["收盤價"].map(clean_num)
    })
    return out.dropna(subset=["Date", "Official_Close"]).query("Official_Close > 0")


def download_tpex_month(session: requests.Session, ticker: str, period: pd.Period) -> pd.DataFrame:
    url = "https://www.tpex.org.tw/www/zh-tw/afterTrading/tradingStock"
    params = {
        "code": ticker.replace(".TWO", ""),
        "date": period.strftime("%Y/%m") + "/01",
        "response": "json"
    }
    js = request_json(session, url, params)
    if str(js.get("stat", "")).lower() != "ok":
        raise RuntimeError(f"TPEx stat={js.get('stat')}")
    tables = js.get("tables", []) or []
    table = next((x for x in tables if "個股日成交資訊" in str(x.get("title", ""))), None)
    if table is None:
        return pd.DataFrame(columns=["Date", "Ticker", "Official_Close"])
    df = pd.DataFrame(table.get("data", []), columns=table.get("fields", []))
    if df.empty:
        return pd.DataFrame(columns=["Date", "Ticker", "Official_Close"])
    df.columns = [str(c).replace(" ", "").strip() for c in df.columns]
    if not {"日期", "收盤"}.issubset(df.columns):
        raise RuntimeError(f"Unexpected TPEx fields: {df.columns.tolist()}")
    out = pd.DataFrame({
        "Date": df["日期"].map(parse_roc_date),
        "Ticker": ticker,
        "Official_Close": df["收盤"].map(clean_num)
    })
    return out.dropna(subset=["Date", "Official_Close"]).query("Official_Close > 0")


def supplement_missing_prices(yahoo: pd.DataFrame, market: pd.DataFrame,
                              session: requests.Session) -> tuple[pd.DataFrame, pd.DataFrame]:
    market_dates = pd.DatetimeIndex(market.loc[market["Market_TR_Index"].notna(), "Date"])
    yahoo_stock = yahoo[yahoo["Ticker"].isin(STOCKS)].copy()
    yahoo_stock["Date"] = pd.to_datetime(yahoo_stock["Date"]).dt.normalize()
    yahoo_groups = {
        ticker: group
        for ticker, group in yahoo_stock.groupby("Ticker")
    }
    tasks = []
    for ticker in STOCKS:
        group = yahoo_groups.get(ticker)
        if group is None or group.empty:
            continue
        observed_dates = set(group["Date"])
        # Only investigate gaps inside the ticker's observed Yahoo history.
        # This avoids treating pre-listing or post-delisting dates as missing prices.
        first_seen = group["Date"].min()
        last_seen = group["Date"].max()
        eligible_market_dates = market_dates[
            (market_dates >= first_seen) & (market_dates <= last_seen)
        ]
        for date in eligible_market_dates:
            if date not in observed_dates:
                tasks.append({
                    "Date": date, "Ticker": ticker,
                    "YearMonth": date.strftime("%Y%m"),
                    "Market_Type": "TPEx" if ticker.endswith(".TWO") else "TWSE"
                })
    task_df = pd.DataFrame(tasks, columns=["Date", "Ticker", "YearMonth", "Market_Type"])
    save_csv(task_df, TABLES / "official_price_retrieval_tasks.csv")
    log.info("Official missing-price targets: %d", len(task_df))
    if task_df.empty:
        empty = pd.DataFrame(columns=["Date", "Ticker", "Official_Close"])
        save_csv(empty, RAW / "official_missing_raw_prices.csv")
        save_csv(pd.DataFrame(columns=["Date","Ticker","YearMonth","Market_Type","Status","Error"]),
                 TABLES / "official_price_retrieval_audit.csv")
        return empty, task_df

    month_groups = task_df[["Ticker", "YearMonth", "Market_Type"]].drop_duplicates()
    official_months, audit = [], []
    for row in month_groups.itertuples(index=False):
        period = pd.Period(str(row.YearMonth), freq="M")
        try:
            if row.Market_Type == "TWSE":
                part = download_twse_month(session, row.Ticker, period)
            else:
                part = download_tpex_month(session, row.Ticker, period)
            if not part.empty:
                official_months.append(part)
            audit.append({
                "Ticker": row.Ticker, "YearMonth": row.YearMonth,
                "Market_Type": row.Market_Type,
                "Status": "API_OK_WITH_ROWS" if not part.empty else "API_OK_NO_ROWS",
                "Error": ""
            })
        except Exception as exc:
            audit.append({
                "Ticker": row.Ticker, "YearMonth": row.YearMonth,
                "Market_Type": row.Market_Type, "Status": "API_FAILED",
                "Error": repr(exc)
            })
            log.warning("Official data failed for %s %s: %s", row.Ticker, row.YearMonth, exc)
        time.sleep(0.25)

    official_month = (
        pd.concat(official_months, ignore_index=True)
        if official_months else pd.DataFrame(columns=["Date", "Ticker", "Official_Close"])
    )
    official_month = official_month.drop_duplicates(["Date", "Ticker"]).sort_values(["Ticker", "Date"])
    target = task_df.merge(official_month, on=["Date", "Ticker"], how="left")
    found = target.dropna(subset=["Official_Close"]).copy()
    not_found = target[target["Official_Close"].isna()].copy()
    save_csv(official_month, RAW / "official_monthly_overlap_prices.csv")
    save_csv(found[["Date","Ticker","Official_Close"]], RAW / "official_missing_raw_prices.csv")
    save_csv(not_found, TABLES / "official_prices_not_found.csv")
    save_csv(pd.DataFrame(audit), TABLES / "official_price_retrieval_audit.csv")
    log.info("Official rows found=%d; target not found=%d; API errors=%d",
             len(found), len(not_found), sum(x["Status"] == "API_FAILED" for x in audit))
    return official_month, task_df


def validate_and_build_prices(yahoo: pd.DataFrame, official_month: pd.DataFrame,
                              targets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = yahoo.copy()
    y["Date"] = pd.to_datetime(y["Date"]).dt.normalize()
    off = official_month.copy()
    if off.empty:
        off = pd.DataFrame(columns=["Date", "Ticker", "Official_Close"])
    off["Date"] = pd.to_datetime(off["Date"]).dt.normalize()

    overlap = off.merge(
        y[["Date", "Ticker", "Adj_Close", "Dividends", "Stock_Splits"]],
        on=["Date", "Ticker"], how="inner", validate="one_to_one"
    )
    overlap["Adjustment_Factor"] = overlap["Adj_Close"] / overlap["Official_Close"]
    overlap = overlap.replace([np.inf, -np.inf], np.nan).dropna(subset=["Adjustment_Factor"])
    overlap = overlap[
        (overlap["Official_Close"] > 0) &
        (overlap["Adj_Close"] > 0) &
        (overlap["Adjustment_Factor"] > 0)
    ].copy()

    records = []
    if targets.empty:
        targets = pd.DataFrame(columns=["Date", "Ticker"])
    for row in targets.itertuples(index=False):
        date = pd.Timestamp(row.Date).normalize()
        ticker = row.Ticker
        official_row = off[(off["Date"] == date) & (off["Ticker"] == ticker)]
        official_close = official_row["Official_Close"].iloc[0] if not official_row.empty else np.nan

        w = overlap[
            (overlap["Ticker"] == ticker) &
            (overlap["Date"] >= date - pd.Timedelta(days=FACTOR_WINDOW_DAYS)) &
            (overlap["Date"] <= date + pd.Timedelta(days=FACTOR_WINDOW_DAYS))
        ]
        event_window = y[
            (y["Ticker"] == ticker) &
            (y["Date"] >= date - pd.Timedelta(days=FACTOR_WINDOW_DAYS)) &
            (y["Date"] <= date + pd.Timedelta(days=FACTOR_WINDOW_DAYS))
        ]
        corporate_action = (
            event_window["Dividends"].fillna(0).ne(0).any() or
            event_window["Stock_Splits"].fillna(0).ne(0).any()
        )
        n = len(w)
        factor_mean = w["Adjustment_Factor"].mean() if n else np.nan
        factor_std = w["Adjustment_Factor"].std(ddof=1) if n > 1 else np.nan
        cv = (
            factor_std / abs(factor_mean)
            if pd.notna(factor_mean) and factor_mean != 0 and pd.notna(factor_std)
            else np.nan
        )
        stable = n >= MIN_OVERLAP and pd.notna(cv) and cv <= FACTOR_CV_MAX
        passed = stable and not corporate_action and pd.notna(official_close) and official_close > 0
        records.append({
            "Date": date, "Ticker": ticker, "Official_Close": official_close,
            "Overlap_Count": n, "Factor_Mean": factor_mean,
            "Factor_Std": factor_std, "Factor_CV": cv,
            "Corporate_Action_Nearby": corporate_action,
            "Validation_Status": "PASS" if passed else "REVIEW_REQUIRED",
            "Reconstructed_Adj_Close": official_close * factor_mean if passed else np.nan
        })

    validation = pd.DataFrame(records)

    # Explain every non-pass row; API failure and API success-with-no-row are
    # deliberately kept distinct from adjustment-factor validation failures.
    audit_path = TABLES / "official_price_retrieval_audit.csv"
    if audit_path.exists() and not validation.empty:
        api_audit = pd.read_csv(audit_path)
        if not api_audit.empty:
            api_audit["YearMonth"] = api_audit["YearMonth"].astype(str)
            validation["YearMonth"] = pd.to_datetime(validation["Date"]).dt.strftime("%Y%m")
            validation = validation.merge(
                api_audit[["Ticker", "YearMonth", "Status"]].rename(columns={"Status": "API_Status"}),
                on=["Ticker", "YearMonth"], how="left"
            )
    if "API_Status" not in validation.columns:
        validation["API_Status"] = "NOT_RECORDED"

    def review_reason(row: pd.Series) -> str:
        reasons = []
        if pd.isna(row.get("Official_Close")) or row.get("Official_Close", 0) <= 0:
            api_status = row.get("API_Status", "")
            if api_status == "API_FAILED":
                reasons.append("OFFICIAL_API_FAILED")
            elif api_status == "API_OK_NO_ROWS":
                reasons.append("OFFICIAL_API_NO_ROWS")
            else:
                reasons.append("OFFICIAL_PRICE_NOT_FOUND")
        if row.get("Overlap_Count", 0) < MIN_OVERLAP:
            reasons.append("INSUFFICIENT_OVERLAP")
        elif pd.isna(row.get("Factor_CV")) or row.get("Factor_CV") > FACTOR_CV_MAX:
            reasons.append("UNSTABLE_ADJUSTMENT_FACTOR")
        if bool(row.get("Corporate_Action_Nearby", False)):
            reasons.append("CORPORATE_ACTION_NEARBY")
        return "|".join(reasons) if reasons else "PASS"
    validation["Review_Reasons"] = validation.apply(review_reason, axis=1)
    save_csv(validation, TABLES / "official_adjustment_factor_validation.csv")

    prices = y[["Date", "Ticker", "Adj_Close"]].copy()
    prices["Price_Source"] = "YAHOO_ADJ_CLOSE"
    valid = validation[validation["Validation_Status"] == "PASS"]
    reconstructed = valid[["Date", "Ticker", "Reconstructed_Adj_Close"]].rename(
        columns={"Reconstructed_Adj_Close": "Adj_Close"}
    )
    reconstructed["Price_Source"] = "OFFICIAL_RECONSTRUCTED_ADJ_CLOSE"

    prices = prices.merge(
        reconstructed, on=["Date", "Ticker"], how="left",
        suffixes=("", "_reconstructed"), validate="one_to_one"
    )
    fill = prices["Adj_Close"].isna() & prices["Adj_Close_reconstructed"].notna()
    prices.loc[fill, "Adj_Close"] = prices.loc[fill, "Adj_Close_reconstructed"]
    prices.loc[fill, "Price_Source"] = "OFFICIAL_RECONSTRUCTED_ADJ_CLOSE"
    prices = prices.drop(columns=["Adj_Close_reconstructed"])

    existing = pd.MultiIndex.from_frame(prices[["Date", "Ticker"]])
    new_idx = pd.MultiIndex.from_frame(reconstructed[["Date", "Ticker"]])
    new_rows = reconstructed.loc[~new_idx.isin(existing)]
    if not new_rows.empty:
        prices = pd.concat([prices, new_rows], ignore_index=True)

    if prices.duplicated(["Date", "Ticker"]).any():
        raise RuntimeError("Duplicate Date/Ticker after reconstruction.")
    prices = prices.sort_values(["Ticker", "Date"])
    save_csv(prices, PROC / "validated_adjusted_close_long.csv")
    matrix = prices.pivot(index="Date", columns="Ticker", values="Adj_Close").sort_index()
    matrix.to_csv(PROC / "validated_adjusted_close_matrix.csv", encoding="utf-8-sig")

    log.info("Adjustment validation PASS=%d REVIEW_REQUIRED=%d reconstructed=%d",
             int((validation["Validation_Status"] == "PASS").sum()),
             int((validation["Validation_Status"] != "PASS").sum()),
             int(fill.sum() + len(new_rows)))
    return matrix, validation


def construct_drp(matrix: pd.DataFrame, market: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    market_ret = market.drop_duplicates("Date").set_index("Date")["Market_TR_Return"].sort_index()
    market_ret.index = pd.to_datetime(market_ret.index).normalize()
    calendar = market_ret.index
    prices = matrix.copy()
    prices.index = pd.to_datetime(prices.index).normalize()
    prices = prices.reindex(calendar)
    stock_returns = prices.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

    downside = market_ret.lt(0) & market_ret.notna()
    rows = []
    for end_pos, date in enumerate(calendar):
        if end_pos + 1 < LOOKBACK:
            continue
        dates = calendar[end_pos - LOOKBACK + 1:end_pos + 1]
        down_dates = dates[downside.reindex(dates).fillna(False).to_numpy()]
        if len(down_dates) < MIN_DOWNSIDE:
            continue
        window = stock_returns.reindex(down_dates)
        counts = window.count()
        means = window.mean()
        row = means.where(counts >= MIN_DOWNSIDE).to_dict()
        row["Date"] = date
        row["Downside_Market_Days"] = len(down_dates)
        rows.append(row)

    if not rows:
        raise RuntimeError("No DRP observations met the lookback and minimum downside-day requirements.")
    daily = pd.DataFrame(rows).set_index("Date").sort_index()
    daily.index = pd.to_datetime(daily.index)
    save_csv(daily.reset_index(), PROC / "drp_daily.csv")

    valid_market_dates = market_ret[market_ret.notna()].index
    month_end = pd.Series(valid_market_dates, index=valid_market_dates).groupby(
        valid_market_dates.to_period("M")
    ).max()
    formation_dates = [d for d in month_end.tolist() if d in daily.index]
    formation = daily.loc[formation_dates].copy()
    formation.index.name = "Formation_Date"
    save_csv(formation.reset_index(), PROC / "drp_monthly_formation.csv")
    coverage = pd.DataFrame({
        "Formation_Date": formation.index,
        "Available_Stocks": formation[STOCKS].notna().sum(axis=1).to_numpy(),
        "Downside_Market_Days": formation["Downside_Market_Days"].to_numpy()
    })
    save_csv(coverage, TABLES / "drp_formation_coverage.csv")
    log.info("DRP daily rows=%d, monthly formations=%d", len(daily), len(formation))
    return daily, formation


def newey_west_mean_test(series: pd.Series, max_lags: int | None = None) -> dict:
    """Newey-West HAC test of whether the time-series mean equals zero."""
    x = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 3:
        return {"NW_Lags": 0, "NW_SE_Mean": np.nan, "NW_T_Statistic": np.nan}
    x = x - x.mean()
    if max_lags is None:
        max_lags = int(math.floor(4 * (n / 100) ** (2 / 9)))
    max_lags = max(0, min(max_lags, n - 1))
    gamma0 = float(np.dot(x, x) / n)
    long_run_variance = gamma0
    for lag in range(1, max_lags + 1):
        gamma = float(np.dot(x[lag:], x[:-lag]) / n)
        weight = 1.0 - lag / (max_lags + 1.0)
        long_run_variance += 2.0 * weight * gamma
    long_run_variance = max(long_run_variance, 0.0)
    se_mean = math.sqrt(long_run_variance / n)
    t_stat = float(series.dropna().mean() / se_mean) if se_mean > 0 else np.nan
    return {"NW_Lags": max_lags, "NW_SE_Mean": se_mean, "NW_T_Statistic": t_stat}


def construct_drf(matrix: pd.DataFrame, formation: pd.DataFrame,
                  market: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = matrix.copy()
    prices.index = pd.to_datetime(prices.index).normalize()
    market_dates = pd.DatetimeIndex(pd.to_datetime(market["Date"]).dt.normalize())
    market_dates = market_dates.drop_duplicates().sort_values()
    month_end = pd.Series(market_dates, index=market_dates).groupby(
        market_dates.to_period("M")
    ).max().sort_index()
    periods = list(month_end.index)

    membership_rows, portfolio_rows, factor_rows = [], [], []
    for form_date, signal_row in formation[STOCKS].iterrows():
        signal = signal_row.dropna().sort_values(ascending=True)
        if len(signal) < 15:
            continue
        labels = pd.qcut(
            signal.rank(method="first"),
            q=5,
            labels=["Q1", "Q2", "Q3", "Q4", "Q5"]
        )
        members = pd.DataFrame({
            "Ticker": labels.index,
            "Portfolio": labels.astype(str).to_numpy(),
            "DRP": signal.loc[labels.index].to_numpy()
        })
        members["Formation_Date"] = form_date
        members["Available_Stocks"] = len(signal)
        membership_rows.extend(members.to_dict("records"))

        form_period = pd.Timestamp(form_date).to_period("M")
        if form_period not in periods:
            continue
        form_i = periods.index(form_period)
        if form_date not in prices.index:
            continue

        for h in HOLDING_PERIODS:
            target_i = form_i + h
            if target_i >= len(periods):
                continue
            target_date = month_end.iloc[target_i]
            if target_date not in prices.index:
                continue
            p0 = prices.loc[form_date]
            p1 = prices.loc[target_date]
            rows_this_h = []
            for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
                names = members.loc[members["Portfolio"] == q, "Ticker"].tolist()
                valid_returns = []
                for ticker in names:
                    start_price, end_price = p0.get(ticker, np.nan), p1.get(ticker, np.nan)
                    if pd.notna(start_price) and pd.notna(end_price) and start_price > 0 and end_price > 0:
                        valid_returns.append(float(end_price / start_price - 1.0))
                port_ret = float(np.mean(valid_returns)) if valid_returns else np.nan
                rec = {
                    "Formation_Date": form_date, "Target_Date": target_date,
                    "Holding_Months": h, "Portfolio": q,
                    "Portfolio_Return": port_ret,
                    "Constituent_Count": len(valid_returns)
                }
                portfolio_rows.append(rec)
                rows_this_h.append(rec)
            qret = {x["Portfolio"]: x["Portfolio_Return"] for x in rows_this_h}
            q1, q5 = qret.get("Q1", np.nan), qret.get("Q5", np.nan)
            factor_rows.append({
                "Formation_Date": form_date, "Target_Date": target_date,
                "Holding_Months": h, "Q1_Return": q1, "Q5_Return": q5,
                "DRF_Q5_minus_Q1": q5 - q1 if pd.notna(q1) and pd.notna(q5) else np.nan
            })

    membership = pd.DataFrame(membership_rows)
    portfolio = pd.DataFrame(portfolio_rows)
    factors = pd.DataFrame(factor_rows)
    if membership.empty or factors.empty:
        raise RuntimeError("DRF portfolios/factor returns are empty; check signal coverage.")
    save_csv(membership, TABLES / "drf_portfolio_membership.csv")
    save_csv(portfolio, TABLES / "drf_portfolio_forward_returns.csv")
    save_csv(factors, PROC / "drf_factor_returns_by_horizon.csv")

    main = factors[factors["Holding_Months"] == 1].dropna(
        subset=["DRF_Q5_minus_Q1"]
    ).sort_values("Target_Date").copy()
    main["DRF_Cumulative_Sum"] = main["DRF_Q5_minus_Q1"].cumsum()
    save_csv(main, PROC / "drf_monthly_factor.csv")

    if not main.empty:
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(pd.to_datetime(main["Target_Date"]), main["DRF_Cumulative_Sum"])
        ax.axhline(0, linewidth=1)
        ax.set_title("DRF Q5-Q1 Cumulative Spread (1-Month Holding)")
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative factor return (sum of monthly spreads)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURES / "drf_cumulative_return.png", dpi=160)
        plt.close(fig)

    r = main["DRF_Q5_minus_Q1"].dropna()
    stats = {
        "Observations": int(r.count()),
        "Mean_Monthly_Spread": float(r.mean()) if len(r) else np.nan,
        "Monthly_Std": float(r.std(ddof=1)) if len(r) > 1 else np.nan,
        "Annualized_Mean_Arithmetic": float(r.mean() * 12) if len(r) else np.nan,
        "Annualized_Volatility": float(r.std(ddof=1) * math.sqrt(12)) if len(r) > 1 else np.nan,
        "Annualized_Sharpe_Zero_RF": float(r.mean() / r.std(ddof=1) * math.sqrt(12))
            if len(r) > 1 and r.std(ddof=1) > 0 else np.nan,
        "T_Statistic_Mean_Zero": float(r.mean() / (r.std(ddof=1) / math.sqrt(len(r))))
            if len(r) > 1 and r.std(ddof=1) > 0 else np.nan,
        "Cumulative_Spread_Sum": float(r.sum()) if len(r) else np.nan
    }
    stats.update(newey_west_mean_test(r))
    save_csv(pd.DataFrame([stats]), TABLES / "drf_factor_summary.csv")

    # Audit constituent-level contributions for the ten most extreme monthly
    # Q5-Q1 spreads. This is diagnostic output, not an outlier deletion rule.
    extreme_dates = main.reindex(
        main["DRF_Q5_minus_Q1"].abs().sort_values(ascending=False).head(10).index
    )["Target_Date"].tolist()
    member_rows = []
    membership_path = TABLES / "drf_portfolio_membership.csv"
    # Membership is available in memory through the local list assembled above.
    membership_df = pd.DataFrame(membership_rows)
    for target_date in extreme_dates:
        target_date = pd.Timestamp(target_date)
        candidates = factors[
            (factors["Holding_Months"] == 1) &
            (pd.to_datetime(factors["Target_Date"]) == target_date)
        ]
        if candidates.empty:
            continue
        form_date = pd.Timestamp(candidates.iloc[0]["Formation_Date"])
        if form_date not in prices.index or target_date not in prices.index:
            continue
        p0, p1 = prices.loc[form_date], prices.loc[target_date]
        selected = membership_df[
            pd.to_datetime(membership_df["Formation_Date"]) == form_date
        ]
        for item in selected.itertuples(index=False):
            a, b = p0.get(item.Ticker, np.nan), p1.get(item.Ticker, np.nan)
            stock_ret = float(b / a - 1.0) if pd.notna(a) and pd.notna(b) and a > 0 and b > 0 else np.nan
            if item.Portfolio in ("Q1", "Q5"):
                member_rows.append({
                    "Formation_Date": form_date, "Target_Date": target_date,
                    "Portfolio": item.Portfolio, "Ticker": item.Ticker,
                    "DRP": item.DRP, "Stock_Return": stock_ret
                })
    save_csv(pd.DataFrame(member_rows), TABLES / "drf_extreme_month_constituent_audit.csv")

    horizon_summary = factors.groupby("Holding_Months")["DRF_Q5_minus_Q1"].agg(
        Observations="count", Mean="mean", Std="std", Min="min", Max="max"
    ).reset_index()
    save_csv(horizon_summary, TABLES / "drf_horizon_summary.csv")
    log.info("DRF one-month observations=%d, mean monthly spread=%.6f",
             stats["Observations"], stats["Mean_Monthly_Spread"])
    return membership, main


def write_run_manifest(yahoo: pd.DataFrame, market: pd.DataFrame,
                       validation: pd.DataFrame, formation: pd.DataFrame) -> None:
    manifest = {
        "project": "DRF Taiwan Equity Research",
        "data_start": str(DATA_START.date()),
        "research_start": str(RESEARCH_START.date()),
        "data_end_observed": str(pd.to_datetime(yahoo["Date"]).max().date()),
        "market_index": "TWSE MFI94U - 發行量加權股價報酬指數",
        "lookback_market_sessions": LOOKBACK,
        "minimum_downside_days": MIN_DOWNSIDE,
        "minimum_adjustment_overlap": MIN_OVERLAP,
        "adjustment_factor_cv_max": FACTOR_CV_MAX,
        "stocks": STOCKS,
        "stock_count": len(STOCKS),
        "market_observations": int(len(market)),
        "yahoo_rows": int(len(yahoo)),
        "adjustment_validation_pass": int((validation["Validation_Status"] == "PASS").sum()) if not validation.empty else 0,
        "adjustment_validation_review": int((validation["Validation_Status"] != "PASS").sum()) if not validation.empty else 0,
        "monthly_formations": int(len(formation)),
        "survivorship_bias_warning": (
            "The universe is a fixed 30-stock pilot sample, not point-in-time constituents. "
            "Delisting and historical constituent effects are not fully addressed."
        ),
        "reproducibility_note": (
            "Raw data are re-downloaded from public providers at each run; provider revisions "
            "may change historical observations. Workflow artifacts preserve this run's outputs."
        )
    }
    (REPORTS / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def write_empirical_report(validation: pd.DataFrame, formation: pd.DataFrame,
                           main_factor: pd.DataFrame) -> None:
    """Write a concise, data-driven Chinese empirical summary into the artifact."""
    summary_path = TABLES / "drf_factor_summary.csv"
    horizon_path = TABLES / "drf_horizon_summary.csv"
    stats_df = pd.read_csv(summary_path)
    stats = stats_df.iloc[0].to_dict() if not stats_df.empty else {}
    horizons = pd.read_csv(horizon_path) if horizon_path.exists() else pd.DataFrame()
    review_counts = (
        validation.loc[validation["Validation_Status"] != "PASS", "Review_Reasons"]
        .fillna("UNCLASSIFIED").value_counts()
        if not validation.empty and "Review_Reasons" in validation.columns
        else pd.Series(dtype=int)
    )
    def pct(key: str) -> str:
        value = stats.get(key, np.nan)
        return f"{value:.4%}" if pd.notna(value) else "N/A"
    def num(key: str, digits: int = 4) -> str:
        value = stats.get(key, np.nan)
        return f"{value:.{digits}f}" if pd.notna(value) else "N/A"

    horizon_lines = [
        "| 持有期間（月） | 觀測數 | 平均 Q5−Q1 | 標準差 | 最小值 | 最大值 |",
        "|---:|---:|---:|---:|---:|---:|"
    ]
    if not horizons.empty:
        for row in horizons.itertuples(index=False):
            horizon_lines.append(
                f"| {int(row.Holding_Months)} | {int(row.Observations)} | "
                f"{row.Mean:.4%} | {row.Std:.4%} | {row.Min:.4%} | {row.Max:.4%} |"
            )
    review_lines = [f"- {reason}: {int(count)} 筆" for reason, count in review_counts.items()]
    if not review_lines:
        review_lines = ["- 本次沒有待檢查資料。"]

    report = f"""# 台灣股票下跌抗跌因子（DRF）實證研究摘要

> 本文件由 GitHub Actions 依本次下載資料自動產生。正式報告引用數字前，請確認本次 workflow 成功完成，並保留對應 artifact。

## 一、研究設計
- 樣本：固定 30 檔台灣上市櫃股票（25 檔 TWSE、5 檔 TPEx）。
- 原始資料期間：2013 年起；正式研究期間：2014 年起（以可取得資料為準）。
- 市場基準：TWSE MFI94U 發行量加權股價報酬指數。
- DRP：最近 252 個官方市場交易日中，市場報酬為負的交易日，計算個股平均日報酬；至少需 30 個有效下跌日。
- 投資組合：每月底依 DRP 由低至高分成五組，等權重配置。
- DRF：Q5（相對抗跌組）減 Q1（相對不抗跌組）。
- 前瞻持有期間：1、2、3、6、12、24 個月。

## 二、資料品質
- 價格驗證通過：{int((validation["Validation_Status"] == "PASS").sum()) if not validation.empty else 0} 筆。
- 待人工檢查：{int((validation["Validation_Status"] != "PASS").sum()) if not validation.empty else 0} 筆。
- 月底形成次數：{len(formation)} 次。
- 待檢查原因：
{chr(10).join(review_lines)}

官方 API 失敗、API 查無資料、調整因子不穩定等狀況不得直接視為同一種資料錯誤；未通過驗證的價格不會被程式自動重建。

## 三、主要實證結果（一個月持有期）
- 觀測數：{int(stats.get("Observations", 0))}.
- 平均月因子價差：{pct("Mean_Monthly_Spread")}.
- 月因子價差標準差：{pct("Monthly_Std")}.
- 年化波動度（描述性換算）：{pct("Annualized_Volatility")}.
- 零無風險利率年化 Sharpe（描述性指標）：{num("Annualized_Sharpe_Zero_RF")}.
- 一般 t 統計量：{num("T_Statistic_Mean_Zero")}.
- Newey–West HAC 落後期數：{int(stats.get("NW_Lags", 0))}.
- Newey–West 平均數標準誤：{num("NW_SE_Mean", 6)}.
- Newey–West t 統計量：{num("NW_T_Statistic", 4)}.

目前結果應以平均價差與 HAC 檢定共同判讀；若平均價差接近零且 HAC t 值不顯著，不能宣稱 DRF 存在穩定正向溢酬。

## 四、不同持有期間結果
{chr(10).join(horizon_lines)}

注意：2 至 24 個月報酬是不同形成月份的前瞻持有期報酬，期間彼此重疊，不能視為獨立樣本，也不應直接以觀測筆數套用一般獨立樣本推論。

## 五、極端月份與穩健性檢查
- 個股貢獻明細請查看 `results/tables/drf_extreme_month_constituent_audit.csv`。
- 資料調整稽核請查看 `results/tables/official_adjustment_factor_validation.csv`。
- 本版本尚未完成完整 CAPM、Fama–French 三因子／五因子迴歸、Fama–MacBeth、交易成本與完整投資組合穩健性檢定。

## 六、研究限制
1. 固定 30 檔股票並非逐年 point-in-time 成分股，可能存在存續者偏誤及樣本選擇偏誤。
2. 價格來源以 Yahoo Finance 調整後價格為主，官方原始收盤價只在調整因子通過條件時重建缺漏。
3. 多月持有期報酬彼此重疊。
4. 尚未納入交易成本、流動性限制與完整因子模型控制。
5. 資料供應商可能修訂歷史資料；研究結果應與本次 artifact 一併保存。

## 七、結論撰寫原則
本研究目前定位為固定樣本下的 DRF 初步因子建構與實證檢驗。若平均價差或 HAC 檢定未達統計顯著，應如實表述「目前樣本未提供足夠證據支持穩定正向因子溢酬」，而不是將不顯著結果解讀為因子已被證明無效。
"""
    (REPORTS / "drf_empirical_summary.md").write_text(report, encoding="utf-8")


def main() -> None:
    log.info("===== DRF GitHub Actions pipeline started =====")
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; DRFResearch/1.0)"})

    yahoo = download_yahoo()
    market = download_market_total_return(session)
    official_month, tasks = supplement_missing_prices(yahoo, market, session)
    matrix, validation = validate_and_build_prices(yahoo, official_month, tasks)
    daily, formation = construct_drp(matrix, market)
    membership, main_factor = construct_drf(matrix, formation, market)
    write_run_manifest(yahoo, market, validation, formation)
    write_empirical_report(validation, formation, main_factor)

    summary = {
        "yahoo_rows": len(yahoo),
        "market_rows": len(market),
        "official_targets": len(tasks),
        "official_month_rows": len(official_month),
        "validation_pass": int((validation["Validation_Status"] == "PASS").sum()) if not validation.empty else 0,
        "validation_review": int((validation["Validation_Status"] != "PASS").sum()) if not validation.empty else 0,
        "drp_daily_rows": len(daily),
        "monthly_formations": len(formation),
        "drf_monthly_rows": len(main_factor),
        "status": "COMPLETED_WITH_REVIEW_ITEMS" if (
            not validation.empty and (validation["Validation_Status"] != "PASS").any()
        ) else "COMPLETED"
    }
    (REPORTS / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log.info("===== DRF pipeline completed: %s =====", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.error("DRF pipeline failed:\n%s", traceback.format_exc())
        raise
