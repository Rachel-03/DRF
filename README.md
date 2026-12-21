# DRF Taiwan Equity Research

> **執行方式提醒：** `DRF_Taiwan_Equity_Research.ipynb` 是先前 Colab 開發過程的歷史紀錄，不是 GitHub Actions 的執行入口。正式研究請執行 `run_drf.py`，並從 GitHub Actions 下載輸出 artifact；不需要開啟或執行 Notebook。

台灣股票下跌抗跌因子（Downside Resilience Factor, DRF）研究專案。此版本以 **GitHub Actions** 作為唯一執行環境，不需要 Google Colab 或 Google Drive。

## 執行方式

1. 開啟 GitHub Repository 的 **Actions**。
2. 選擇 **DRF Taiwan Equity Research**。
3. 點選 **Run workflow**，選擇 `main`，再按下 **Run workflow**。
4. 等待工作流程完成。
5. 在該次 workflow run 頁面底部的 **Artifacts** 下載 `drf-research-results`。

推送 `run_drf.py`、`requirements.txt` 或 workflow 設定變更時，也會自動執行。

## 研究設定

- 原始資料起點：2013-01-01
- 正式研究起點：2014-01-01
- 截止日：每次執行時的台灣當地日期（資料來源實際回傳為準）
- 樣本：25 檔 TWSE + 5 檔 TPEx 股票
- 市場指數：TWSE MFI94U 發行量加權股價報酬指數
- DRP：最近 252 個官方市場交易日內，市場報酬小於 0 的日期，個股報酬平均數；至少 30 個有效下跌日
- 月底形成、五分位等權重組合
- DRF：Q5（最高 DRP／較抗跌）減 Q1（最低 DRP／較不抗跌）
- 持有期間：1、2、3、6、12、24 個月

## 資料來源與處理

- Yahoo Finance：個股 Adj Close、股利與股票分割資料。
- TWSE MFI94U：官方市場總報酬指數。
- TWSE STOCK_DAY、TPEx tradingStock：補查 Yahoo 缺漏日官方收盤價。
- 官方原始收盤價不會直接當成 Adj Close。只有在同股票、附近日期至少 3 筆官方/Yahoo 重疊資料、調整因子變異係數不超過 0.1%，且附近無股利／分割事件時，才允許重建；其他情況保留為待人工檢查，不補 0、不前向填補。

## 輸出

執行結果位於 `outputs/`，並由 Actions 上傳為 artifact：

- `data/raw/`：Yahoo 原始資料、官方市場指數、官方價格月資料。
- `data/processed/`：驗證後價格矩陣、DRP、DRF 因子報酬。
- `results/tables/`：下載稽核、調整因子驗證、分組成分與績效摘要。
- `results/figures/`：DRF 累積因子報酬圖。
- `reports/`：執行摘要、參數 manifest、完整 log。

## 重要研究限制

1. 目前是固定 30 檔股票的 pilot universe，不是逐年 point-in-time 成分股，存在存續者偏誤與樣本選擇限制。
2. 官方 API 未找到資料不等於休市或無交易；程式會保留未找到與 API 失敗稽核。
3. 未通過價格調整驗證的觀測不會被重建；若有待檢查項目，結果不能視為完整無缺漏樣本。
4. 多月持有期為形成日到未來月末的前瞻累積報酬；不同形成月份的多月報酬彼此重疊。
5. 本專案先完成因子建構與描述統計，尚未完成 CAPM、FF3/FF5、Fama-MacBeth、交易成本與完整穩健性檢驗。
6. Yahoo 與官方資料供應端可能修訂歷史資料。每次 Actions 執行的輸出 artifact 用於保留該次執行版本。

## 本機執行（選用）

```bash
pip install -r requirements.txt
python run_drf.py
```
