#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CAPM / Fama-French 3-factor comparison for DRF quintile portfolios.

Benchmark factors: Kenneth French Data Library, Asia Pacific ex Japan FF3.
Portfolio returns are converted from TWD to USD using Yahoo Finance TWD=X
(month-end TWD per USD), so dependent returns and factor returns share USD units.
This is a regional benchmark, NOT a Taiwan-only FF3 series.
"""
from __future__ import annotations

import io
import json
import logging
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
TABLES = OUT / "results" / "tables"
REPORTS = OUT / "reports"
RAW = OUT / "data" / "raw"
for p in (TABLES, REPORTS, RAW):
    p.mkdir(parents=True, exist_ok=True)

LOG = logging.getLogger("DRF_Factor_Models")
FF3_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Asia_Pacific_ex_Japan_3_Factors_CSV.zip"
)
FX_TICKER = "TWD=X"  # TWD per USD


def download_ff3() -> pd.DataFrame:
    response = requests.get(
        FF3_URL, timeout=90,
        headers={"User-Agent": "Mozilla/5.0 (compatible; DRFResearch/1.0)"}
    )
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        csv_name = next((n for n in zf.namelist() if n.lower().endswith(".csv")), None)
        if not csv_name:
            raise RuntimeError("FF3 ZIP archive did not contain a CSV file.")
        raw_text = zf.read(csv_name).decode("latin1")

    lines = raw_text.splitlines()
    header_i = next(
        (i for i, line in enumerate(lines)
         if "Mkt-RF" in line and "SMB" in line and "HML" in line and "RF" in line),
        None
    )
    if header_i is None:
        raise RuntimeError("Could not locate Mkt-RF / SMB / HML / RF header in FF3 file.")

    frame = pd.read_csv(io.StringIO("\n".join(lines[header_i:])))
    frame.columns = [str(c).strip() for c in frame.columns]
    date_col = frame.columns[0]
    frame = frame.rename(columns={
        date_col: "YYYYMM", "Mkt-RF": "MKT_RF", "RF": "RF"
    })
    frame["YYYYMM"] = frame["YYYYMM"].astype(str).str.strip()
    frame = frame[frame["YYYYMM"].str.fullmatch(r"\d{6}", na=False)].copy()
    frame["Date"] = pd.to_datetime(frame["YYYYMM"] + "01", format="%Y%m%d") + pd.offsets.MonthEnd(0)
    for col in ["MKT_RF", "SMB", "HML", "RF"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce") / 100.0
    frame = frame.dropna(subset=["Date", "MKT_RF", "SMB", "HML", "RF"])
    frame = frame[["Date", "MKT_RF", "SMB", "HML", "RF"]].sort_values("Date")
    if frame.empty:
        raise RuntimeError("FF3 monthly data parsed to zero rows.")
    frame.to_csv(RAW / "ff3_asia_pacific_ex_japan_monthly.csv", index=False, encoding="utf-8-sig")
    return frame


def download_fx(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    hist = yf.Ticker(FX_TICKER).history(
        start=(start - pd.DateOffset(months=2)).strftime("%Y-%m-%d"),
        end=(end + pd.DateOffset(months=2)).strftime("%Y-%m-%d"),
        auto_adjust=False, actions=False, repair=False
    )
    if hist.empty:
        raise RuntimeError("Yahoo Finance returned no TWD=X exchange-rate observations.")
    s = pd.to_numeric(hist["Close"], errors="coerce").dropna()
    idx = pd.to_datetime(s.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    # Last available observation in each calendar month.
    s = s.groupby(s.index.to_period("M")).last()
    s.index = s.index.to_timestamp("M")
    s.name = "TWD_per_USD"
    if (s <= 0).any():
        raise RuntimeError("Invalid non-positive TWD/USD exchange rate.")
    return s


def nw_ols(y: np.ndarray, x: np.ndarray, max_lags: int = 3) -> dict:
    """OLS with Bartlett Newey-West HAC covariance; monthly default lag=3."""
    n, k = x.shape
    if n <= k + 2:
        raise RuntimeError(f"Insufficient observations for regression: n={n}, k={k}.")
    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ (x.T @ y)
    resid = y - x @ beta
    meat = np.zeros((k, k), dtype=float)
    for t in range(n):
        z = x[t] * resid[t]
        meat += np.outer(z, z)
    lag_cap = min(max_lags, n - 1)
    for lag in range(1, lag_cap + 1):
        weight = 1.0 - lag / (lag_cap + 1.0)
        gamma = np.zeros((k, k), dtype=float)
        for t in range(lag, n):
            zt = x[t] * resid[t]
            zl = x[t - lag] * resid[t - lag]
            gamma += np.outer(zt, zl)
        meat += weight * (gamma + gamma.T)
    cov = xtx_inv @ meat @ xtx_inv
    cov *= n / (n - k)  # finite-sample adjustment
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    tvals = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    sse = float(resid @ resid)
    centered = y - y.mean()
    sst = float(centered @ centered)
    r2 = 1 - sse / sst if sst > 0 else np.nan
    adj = 1 - (1 - r2) * (n - 1) / (n - k) if np.isfinite(r2) else np.nan
    sigma2 = max(sse / n, 1e-15)
    loglik = -0.5 * n * (np.log(2 * np.pi * sigma2) + 1)
    aic = 2 * k - 2 * loglik
    bic = np.log(n) * k - 2 * loglik
    return {
        "beta": beta, "se": se, "t": tvals, "r2": r2, "adj_r2": adj,
        "aic": aic, "bic": bic, "n": n, "lags": lag_cap
    }


def run_models() -> dict:
    portfolio_path = TABLES / "drf_portfolio_forward_returns.csv"
    if not portfolio_path.exists():
        raise FileNotFoundError(f"Missing {portfolio_path}; run run_drf.py first.")
    portfolio = pd.read_csv(portfolio_path, parse_dates=["Formation_Date", "Target_Date"])
    portfolio = portfolio[portfolio["Holding_Months"] == 1].copy()
    portfolio = portfolio[portfolio["Portfolio"].isin(["Q1", "Q2", "Q3", "Q4", "Q5"])]
    portfolio = portfolio.pivot_table(
        index="Target_Date", columns="Portfolio", values="Portfolio_Return", aggfunc="first"
    ).reset_index()
    if not {"Q1", "Q5"}.issubset(portfolio.columns):
        raise RuntimeError("One-month Q1/Q5 portfolio returns are missing.")

    ff3 = download_ff3()
    fx = download_fx(portfolio["Target_Date"].min(), portfolio["Target_Date"].max())
    portfolio["Date"] = pd.to_datetime(portfolio["Target_Date"]).dt.to_period("M").dt.to_timestamp("M")
    portfolio["Prev_Date"] = portfolio["Date"] - pd.offsets.MonthEnd(1)
    fx_frame = fx.rename_axis("Date").reset_index()
    portfolio = portfolio.merge(
        fx_frame.rename(columns={"TWD_per_USD": "FX_End"}), on="Date", how="left"
    )
    fx_start = fx_frame.rename(columns={"Date": "Prev_Date", "TWD_per_USD": "FX_Start"})
    portfolio = portfolio.merge(fx_start, on="Prev_Date", how="left")

    # Convert a TWD asset return to USD: (1+R_TWD) * (FX_start/FX_end) - 1,
    # where FX is TWD per USD.
    for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
        if q in portfolio.columns:
            portfolio[q + "_USD"] = (
                (1 + portfolio[q]) * (portfolio["FX_Start"] / portfolio["FX_End"]) - 1
            )
    portfolio = portfolio.merge(ff3, on="Date", how="inner")
    portfolio = portfolio.dropna(subset=["MKT_RF", "SMB", "HML", "RF", "FX_Start", "FX_End"])
    portfolio = portfolio.sort_values("Date").drop_duplicates("Date")
    if len(portfolio) < 24:
        raise RuntimeError(
            f"Only {len(portfolio)} common monthly observations after matching Taiwan portfolio "
            "returns, FX and Asia-Pacific ex-Japan FF3. At least 24 are required for this report."
        )

    portfolio["DRF_USD"] = portfolio["Q5_USD"] - portfolio["Q1_USD"]
    portfolio.to_csv(TABLES / "factor_model_matched_monthly_data.csv", index=False, encoding="utf-8-sig")

    models = {
        "CAPM": ["MKT_RF"],
        "FF3": ["MKT_RF", "SMB", "HML"],
        "FF3_plus_DRF": ["MKT_RF", "SMB", "HML", "DRF_USD"],
    }
    result_rows = []
    for asset in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
        y_col = asset + "_USD"
        if y_col not in portfolio.columns:
            continue
        y = (portfolio[y_col] - portfolio["RF"]).to_numpy(dtype=float)
        for model_name, factors in models.items():
            cols = ["const"] + factors
            xdf = pd.DataFrame({"const": 1.0}, index=portfolio.index)
            for factor in factors:
                xdf[factor] = portfolio[factor].to_numpy(dtype=float)
            x = xdf.to_numpy(dtype=float)
            fit = nw_ols(y, x, max_lags=3)
            row = {
                "Test_Portfolio": asset, "Model": model_name, "Observations": fit["n"],
                "Alpha": fit["beta"][0], "Alpha_NW_SE": fit["se"][0],
                "Alpha_NW_t": fit["t"][0], "R2": fit["r2"], "Adjusted_R2": fit["adj_r2"],
                "AIC": fit["aic"], "BIC": fit["bic"], "NW_Lags": fit["lags"],
            }
            for j, factor in enumerate(factors, start=1):
                row[f"Beta_{factor}"] = fit["beta"][j]
                row[f"t_{factor}"] = fit["t"][j]
            result_rows.append(row)

    # Test whether the constructed long-short DRF return is subsumed by CAPM / FF3.
    spread_rows = []
    y = portfolio["DRF_USD"].to_numpy(dtype=float)
    for model_name, factors in {"CAPM": ["MKT_RF"], "FF3": ["MKT_RF", "SMB", "HML"]}.items():
        xdf = pd.DataFrame({"const": 1.0}, index=portfolio.index)
        for factor in factors:
            xdf[factor] = portfolio[factor].to_numpy(dtype=float)
        fit = nw_ols(y, xdf.to_numpy(dtype=float), max_lags=3)
        spread_rows.append({
            "Dependent_Return": "DRF_Q5_minus_Q1_USD", "Model": model_name,
            "Observations": fit["n"], "Alpha": fit["beta"][0],
            "Alpha_NW_SE": fit["se"][0], "Alpha_NW_t": fit["t"][0],
            "R2": fit["r2"], "Adjusted_R2": fit["adj_r2"],
            "AIC": fit["aic"], "BIC": fit["bic"], "NW_Lags": fit["lags"],
        })

    portfolio_results = pd.DataFrame(result_rows)
    spread_results = pd.DataFrame(spread_rows)
    portfolio_results.to_csv(TABLES / "capm_ff3_portfolio_regressions.csv", index=False, encoding="utf-8-sig")
    spread_results.to_csv(TABLES / "capm_ff3_drf_spread_regressions.csv", index=False, encoding="utf-8-sig")

    summary = {
        "factor_source": "Kenneth French Data Library: Asia Pacific ex Japan 3 Factors",
        "factor_url": FF3_URL,
        "fx_source": "Yahoo Finance TWD=X, month-end TWD per USD",
        "currency_conversion": "USD return = (1 + TWD return) * (FX_start / FX_end) - 1",
        "sample_start": str(portfolio["Date"].min().date()),
        "sample_end": str(portfolio["Date"].max().date()),
        "observations": int(len(portfolio)),
        "regional_factor_warning": (
            "Asia Pacific ex Japan FF3 is a regional benchmark, not Taiwan-only. "
            "Returns were converted to USD to match factor currency."
        ),
        "drf_plus_ff3_warning": (
            "FF3+DRF results use DRF formed from Q5-Q1 of these same test portfolios; "
            "interpret as an in-sample augmented specification, not independent validation."
        ),
        "spread_regressions": spread_results.to_dict(orient="records"),
    }
    (REPORTS / "factor_model_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = [
        "# DRF 與 CAPM／Fama–French 三因子模型比較",
        "",
        "## 資料與可比性說明",
        f"- 因子來源：Kenneth French Data Library — Asia Pacific ex Japan 3 Factors。",
        f"- 因子下載網址：{FF3_URL}",
        f"- 樣本期間：{summary['sample_start']} 至 {summary['sample_end']}，共同有效月份 {len(portfolio)} 個。",
        "- 本資料是亞太除日本區域 FF3，不是台灣單一市場 FF3；因子與台股投資組合報酬均以美元計價。",
        "- 台幣投資組合報酬以 Yahoo Finance TWD=X 月底匯率換算美元；匯率為每美元可兌換台幣數。",
        "",
        "## 五分位投資組合模型比較",
        "比較 CAPM、FF3、FF3+DRF 對 Q1 至 Q5 投資組合超額報酬的解釋力。重點觀察調整後 R²、AIC/BIC、Alpha 與 Newey-West t 值。",
        "",
        portfolio_results.to_markdown(index=False) if not portfolio_results.empty else "無可用結果。",
        "",
        "## DRF 多空報酬是否被既有模型解釋？",
        spread_results.to_markdown(index=False) if not spread_results.empty else "無可用結果。",
        "",
        "DRF 多空報酬定義為 Q5−Q1。若其在 CAPM 或 FF3 下的 Alpha 仍顯著，代表其報酬未被該基準模型完全吸收；若不顯著，則沒有足夠證據顯示 DRF 提供獨立於基準因子的正向溢酬。",
        "",
        "## 解讀限制",
        "1. Asia Pacific ex Japan 是區域因子，不是純台灣因子；因此結果只能稱為區域 FF3 基準比較。",
        "2. 匯率換算使用 Yahoo Finance 月底 TWD=X，資料來源與時間點需在正式報告中揭露。",
        "3. FF3+DRF 模型的 DRF 因子由相同 Q1–Q5 測試組合構成，存在樣本內機械關聯，應列為補充規格，不可單獨作為因子有效的證明。",
        "4. 月資料採 Newey-West HAC 標準誤（3 期落後）；目前固定 30 檔股票仍有存續者偏誤與樣本選擇限制。",
        "5. 若共同樣本期不足 24 個月，程式會停止，不會輸出看似完整但樣本不足的模型結果。",
        "",
        "## 正式報告建議",
        "將 CAPM 與 FF3 作為主要比較；FF3+DRF 僅作增額解釋力的探索性補充。請勿將區域 FF3 寫成台灣 FF3。",
    ]
    (REPORTS / "drf_capm_ff3_comparison.md").write_text("\n".join(report), encoding="utf-8")
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    result = run_models()
    print(json.dumps(result, ensure_ascii=False, indent=2))
