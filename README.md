# DRF Taiwan Equity Research

This repository contains a reproducible research engine for testing whether
Downside Relative Performance (DRP) predicts Taiwan equity returns. The existing
`DRF_Taiwan_Equity_Research.ipynb` is the original pilot/data-diagnostics
notebook; it uses a small Yahoo Finance ticker list and is not the final
survivorship-bias-free research sample.

## What the research engine does

`drf_research.py` builds end-of-month DRP, market beta, downside beta,
annualized volatility, 12-1 momentum, and one-month reversal from daily
adjusted prices and total-return index returns. It creates strictly subsequent
1/2/3/6/12/24-month returns; equal-weighted quintile and long-short portfolios;
turnover and transaction-cost estimates; HAC portfolio inference; monthly
Spearman information coefficients; Fama–MacBeth regressions using raw and
beta-neutral DRP; and CAPM/FF3/FF5 alpha estimates when official monthly factors
are supplied.

All returns are decimals (for example, `0.01` means 1%). DRP is the average
stock-minus-market return on market-down days during the preceding 252 market
sessions, calculated using only information available at formation. Portfolios
are formed at month-end and earn subsequent returns. For DRP and defensive
characteristics, the reported long-short strategy is Low minus High; momentum
uses High minus Low.

## Required source data

The program deliberately does not download the full universe from Yahoo
Finance. The current public notebook contains only a pilot ticker list and
cannot establish the required historical universe. Supply auditable source
files, including securities that later delisted:

1. `prices.csv`: daily `Date`, `Ticker`, `Adj_Close`; optionally `Volume` and
   point-in-time `Market_Cap`.
2. `market_returns.csv`: daily `Date`, `Market_Return` from a total-return
   market index, as a decimal.
3. `monthly_factors.csv` (required for asset-pricing alphas): monthly `Date`,
   `RF`, `MKT`, `SMB`, `HML`, `RMW`, `CMA`, all decimal returns. `MKT` is the
   market excess return, and `RF` is the matching monthly risk-free return.
4. `firm_characteristics.csv` (required for full Fama–MacBeth controls):
   `Ticker`, `Available_Date`, and any of `Book_Equity`, `Profitability`,
   `Investment`. `Available_Date` must be the actual public-information date.
   `Market_Cap` should be provided point-in-time in `prices.csv`.

The required historical delisted-security universe, official risk-free/factor
series, and point-in-time accounting data are not included in this repository.
Do not treat a run on the pilot data as final evidence or infer missing factor
results as zero. Include at least 252 market sessions before the first formation
date for DRP/beta estimation, plus enough future observations to cover the
holding horizon. For example, a 24-month return formed in November 2026 requires
prices through November 2028; `forward_return_coverage.csv` reports the usable
sample for each horizon rather than silently filling unavailable outcomes.

## Six-table source database audit

Before adapting raw official downloads for the analysis engine, place the
following normalized tables in one directory:

`stock_master.csv`, `daily_prices.csv`, `corporate_actions.csv`,
`monthly_fundamentals.csv`, `market_returns.csv`, and `risk_free_rates.csv`.
Their required columns are defined in `drf_data_quality.py` and documented
above. `stock_id` must be a stable historical identifier, not a recycled ticker
symbol. `market_total_return` is a daily decimal return; `market_index` is the
corresponding positive index level. `annual_rate` and `monthly_rf` must be
decimals. `delisting_payment` is an optional corporate-action field, but still
requires manual source reconciliation.

Run the non-destructive quality audit first:

```bash
python drf_data_quality.py \
  --data-dir data/source \
  --output-dir data_audit \
  --start 2014-01-01 \
  --end 2026-11-30
```

The audit reports duplicate records, listing-period and market-calendar
consistency, active-security coverage, zero-volume observations, extreme
adjusted returns, corporate-action exceptions, announcement-date availability,
and risk-free-rate coverage. Extreme returns and unexplained date gaps are
flagged for investigation, not removed or filled. The audit is a validation
step; source-specific downloading and converting these six raw tables into
analysis inputs remains dependent on the official export formats and factor
construction choices.

## Run locally or in Colab

```bash
python -m pip install -r requirements.txt
python drf_research.py \
  --prices data/prices.csv \
  --market data/market_returns.csv \
  --factors data/monthly_factors.csv \
  --characteristics data/firm_characteristics.csv \
  --output results
```

In Colab, upload/mount the same four prepared analysis files and run the command with their
paths. The program fails explicitly on malformed data or duplicate records and
writes panel, data-quality and forward-return coverage, portfolio/cumulative-wealth,
IC, factor-alpha, robustness, and Fama–MacBeth tables as CSV files.
Outputs do not include fabricated values for unavailable source data.

## Important research limitations to resolve before interpreting results

- The researcher must document the source, adjustment policy, universe history,
  delisting returns, and treatment of suspensions/zero-volume observations.
  The engine does not invent delisting returns when prices are missing.
- Factor alphas are estimated only for one-month portfolio returns, which can
  be aligned directly to monthly factor returns. Longer-horizon returns overlap;
  their inference uses HAC lags at least as long as the holding horizon minus
  one, and their maximum drawdown is not reported as a monthly realized path.
- The monthly factor file is an input, not a factor-construction claim. Taiwan
  SMB/HML/RMW/CMA construction must be documented and based on point-in-time
  accounting data before FF3/FF5 results are considered final.
- The pipeline supports explicit transaction-cost assumptions. Borrow fees,
  short-sale availability, price limits, market impact, and capacity require
  additional source data and should be reported as limitations unless modeled.

Focused unit tests use synthetic data only:

```bash
python -m pytest -q
```
