#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fama-MacBeth-style monthly cross-sectional characteristic regressions for DRF.

Controls are observable from the available price/index panel: market beta,
12-2 momentum proxy, and trailing volatility. Size and book-to-market are not
available in the current no-TEJ dataset and are explicitly not fabricated.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "outputs" / "data" / "processed"
TABLES = ROOT / "outputs" / "results" / "tables"
REPORTS = ROOT / "outputs" / "reports"
TABLES.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

def nw_mean(x, lags=3):
    x = pd.Series(x).dropna().to_numpy(float)
    n = len(x)
    if n < 12:
        return np.nan, np.nan, n
    u = x - x.mean()
    lrv = np.dot(u, u) / n
    for lag in range(1, min(lags, n-1)+1):
        w = 1 - lag/(min(lags, n-1)+1)
        lrv += 2*w*np.dot(u[lag:], u[:-lag])/n
    se = np.sqrt(max(lrv, 0)/n)
    return float(x.mean()), float(se), n

def main():
    price_file = PROC / "validated_adjusted_close_matrix.csv"
    drp_file = PROC / "drp_monthly_formation.csv"
    market_file = PROC / "market_total_returns.csv"
    for p in [price_file, drp_file, market_file]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required input: {p}; run run_drf.py first.")

    prices = pd.read_csv(price_file, index_col=0, parse_dates=True).sort_index()
    drp = pd.read_csv(drp_file, parse_dates=["Formation_Date"]).set_index("Formation_Date").sort_index()
    market = pd.read_csv(market_file, parse_dates=["Date"]).set_index("Date")["Market_TR_Return"].sort_index()
    prices.index = pd.to_datetime(prices.index).normalize()
    market.index = pd.to_datetime(market.index).normalize()
    returns = prices.pct_change(fill_method=None)
    market = market.reindex(returns.index)
    daily = returns.join(market.rename("MKT"), how="inner")

    # Month-end is the last official market session in each calendar month.
    month_ends = pd.Series(daily.index, index=daily.index).groupby(daily.index.to_period("M")).max()
    dates = list(month_ends.values)
    rows = []
    # Iterate over monthly formation dates; the 252-day lookback is applied
    # to daily history below (hist = daily.loc[:form_date].tail(252)).
    # Starting at 252 here would incorrectly skip 252 MONTHS and leave no sample.
    for j in range(0, len(dates)-1):
        form_date, target_date = pd.Timestamp(dates[j]), pd.Timestamp(dates[j+1])
        if form_date not in drp.index:
            continue
        hist = daily.loc[:form_date].tail(252)
        if len(hist) < 180:
            continue
        mkt = hist["MKT"]
        for ticker in prices.columns:
            if ticker not in drp.columns:
                continue
            signal = drp.loc[form_date, ticker]
            stock = hist[ticker]
            paired = pd.concat([stock, mkt], axis=1).dropna()
            if pd.isna(signal) or len(paired) < 120:
                continue
            beta = paired.iloc[:,0].cov(paired.iloc[:,1]) / paired.iloc[:,1].var() if paired.iloc[:,1].var() > 0 else np.nan
            vol = stock.std() * np.sqrt(252)
            # 12-2 momentum: cumulative return from approximately t-252 to t-21.
            mom_slice = prices[ticker].loc[:form_date].tail(252)
            mom = mom_slice.iloc[-22] / mom_slice.iloc[0] - 1 if len(mom_slice) >= 252 and mom_slice.iloc[0] > 0 else np.nan
            p0 = prices.loc[form_date, ticker] if form_date in prices.index else np.nan
            p1 = prices.loc[target_date, ticker] if target_date in prices.index else np.nan
            if pd.isna(p0) or pd.isna(p1) or p0 <= 0:
                continue
            rows.append({"Formation_Date":form_date, "Target_Date":target_date, "Ticker":ticker,
                         "Future_Return_1M":p1/p0-1, "DRP":signal, "Market_Beta":beta,
                         "Momentum_12_2":mom, "Volatility_252D":vol})

    panel = pd.DataFrame(rows)
    if panel.empty:
        raise RuntimeError("No Fama-MacBeth panel rows generated.")
    panel.to_csv(TABLES/"fama_macbeth_stock_month_panel.csv", index=False, encoding="utf-8-sig")
    specs = {
        "DRP_only":["DRP"],
        "DRP_plus_market_beta":["DRP","Market_Beta"],
        "DRP_plus_beta_momentum":["DRP","Market_Beta","Momentum_12_2"],
        "DRP_plus_price_controls":["DRP","Market_Beta","Momentum_12_2","Volatility_252D"]
    }
    gamma_rows=[]
    for date, cross in panel.groupby("Target_Date"):
        for spec, cols in specs.items():
            d = cross[["Future_Return_1M"]+cols].dropna()
            if len(d) < len(cols)+8:
                continue
            X = np.column_stack([np.ones(len(d)), d[cols].to_numpy(float)])
            y = d["Future_Return_1M"].to_numpy(float)
            b = np.linalg.lstsq(X,y,rcond=None)[0]
            row={"Target_Date":date,"Specification":spec,"N_Stocks":len(d)}
            row.update({"Gamma_Intercept":b[0]})
            row.update({f"Gamma_{c}":b[i+1] for i,c in enumerate(cols)})
            gamma_rows.append(row)
    gammas=pd.DataFrame(gamma_rows)
    gammas.to_csv(TABLES/"fama_macbeth_monthly_coefficients.csv",index=False,encoding="utf-8-sig")
    summary=[]
    for spec, g in gammas.groupby("Specification"):
        cols=[c for c in g.columns if c.startswith("Gamma_")]
        for col in cols:
            mean,se,n=nw_mean(g[col],lags=3)
            summary.append({"Specification":spec,"Variable":col.replace("Gamma_",""),
                            "Mean_Coefficient":mean,"NW_SE":se,
                            "NW_t":mean/se if pd.notna(se) and se>0 else np.nan,
                            "Months":n,"Average_Stocks":g["N_Stocks"].mean()})
    out=pd.DataFrame(summary)
    out.to_csv(TABLES/"fama_macbeth_summary.csv",index=False,encoding="utf-8-sig")
    meta={
      "method":"Monthly cross-sectional characteristic regressions; average slopes with Newey-West HAC (3 lags).",
      "dependent_variable":"Next-month individual stock return",
      "main_variable":"DRP measured at formation date",
      "controls":["Market_Beta","Momentum_12_2","Volatility_252D"],
      "not_available":["Market capitalization / SIZE","Book-to-market / VALUE"],
      "limitation":"Fixed 30-stock pilot universe; no TEJ/fundamental panel; this is a characteristic-based Fama-MacBeth-style test, not the canonical two-pass beta-pricing test.",
      "panel_rows":len(panel),"months":int(panel["Target_Date"].nunique()),"stocks":int(panel["Ticker"].nunique())
    }
    (REPORTS/"fama_macbeth_summary.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    report=["# DRF Fama–MacBeth 橫斷面迴歸","",
            f"- 樣本股票數：{meta['stocks']}；月份數：{meta['months']}；個股月觀察值：{len(panel)}。",
            "- 應變數：形成日後下一個月的個股報酬；核心解釋變數：形成日 DRP。",
            "- 控制變數：市場 Beta、12-2 動能、252 日波動度；係數平均值使用 Newey-West HAC（3 期）標準誤。",
            "- **重要限制：目前沒有 TEJ 基本面資料，因此無法可靠控制歷史市值 SIZE 與帳面市值比 VALUE；不可把現有版本稱為完整 FF3 特徵控制。**",
            "- 目前是月度特徵橫斷面迴歸（Fama–MacBeth style），不是先估計個股因子 beta 再做第二階段風險溢酬定價的 canonical two-pass beta Fama–MacBeth。",
            "- 固定 30 檔股票會限制每月橫斷面樣本數與統計檢定力，結果應定位為課堂研究的初步檢驗。","",
            out.to_markdown(index=False) if not out.empty else "無有效迴歸結果。"]
    (REPORTS/"drf_fama_macbeth.md").write_text("\n".join(report),encoding="utf-8")
    print(json.dumps(meta,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
