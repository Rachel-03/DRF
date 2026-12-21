"""Reproducible analysis pipeline for the Taiwan DRP/DRF study.

All returns are decimals, not percentages. Input data must contain the full
historical universe, including delisted securities, to avoid survivorship bias.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass(frozen=True)
class ResearchConfig:
    start_date: str = "2015-01-01"
    end_date: str = "2025-12-31"
    drp_lookback_days: int = 252
    min_downside_days: int = 30
    min_beta_days: int = 60
    downside_threshold: float = 0.0
    portfolios: int = 5
    holding_periods: tuple[int, ...] = (1, 2, 3, 6, 12, 24)
    nw_lags: int = 6
    transaction_cost_bps: float = 10.0

    def __post_init__(self) -> None:
        if pd.Timestamp(self.start_date) > pd.Timestamp(self.end_date):
            raise ValueError("start_date must be on or before end_date.")
        if self.drp_lookback_days < 1:
            raise ValueError("drp_lookback_days must be positive.")
        if not 1 <= self.min_downside_days <= self.drp_lookback_days:
            raise ValueError(
                "min_downside_days must be between 1 and drp_lookback_days."
            )
        if not 1 <= self.min_beta_days <= self.drp_lookback_days:
            raise ValueError("min_beta_days must be between 1 and drp_lookback_days.")
        if self.portfolios < 2:
            raise ValueError("At least two portfolios are required.")
        if not self.holding_periods or any(horizon < 1 for horizon in self.holding_periods):
            raise ValueError("holding_periods must contain positive month counts.")
        if self.nw_lags < 0 or self.transaction_cost_bps < 0:
            raise ValueError("nw_lags and transaction_cost_bps cannot be negative.")


REQUIRED_PRICE_COLUMNS = {"Date", "Ticker", "Adj_Close"}
REQUIRED_MARKET_COLUMNS = {"Date", "Market_Return"}
REQUIRED_FACTOR_COLUMNS = {"Date", "RF", "MKT", "SMB", "HML", "RMW", "CMA"}


def _validate_unique(frame: pd.DataFrame, keys: list[str], name: str) -> None:
    duplicated = frame.duplicated(keys, keep=False)
    if duplicated.any():
        examples = frame.loc[duplicated, keys].head(5).to_dict("records")
        raise ValueError(f"{name} has duplicate {keys} rows, e.g. {examples}")


def load_prices(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["Date"])
    missing = REQUIRED_PRICE_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Prices file is missing columns: {sorted(missing)}")
    if frame["Date"].isna().any() or frame["Ticker"].isna().any():
        raise ValueError("Prices require non-missing Date and Ticker values.")
    frame["Ticker"] = frame["Ticker"].astype(str)
    frame["Adj_Close"] = pd.to_numeric(frame["Adj_Close"], errors="coerce")
    if frame["Adj_Close"].isna().any() or (frame["Adj_Close"] <= 0).any():
        raise ValueError("Adj_Close must contain positive numeric prices.")
    _validate_unique(frame, ["Date", "Ticker"], "Prices")
    return frame.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def load_market_returns(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["Date"])
    missing = REQUIRED_MARKET_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Market file is missing columns: {sorted(missing)}")
    if frame["Date"].isna().any():
        raise ValueError("Market returns require non-missing Date values.")
    frame["Market_Return"] = pd.to_numeric(frame["Market_Return"], errors="coerce")
    if frame["Market_Return"].isna().any():
        raise ValueError("Market_Return contains missing or non-numeric values.")
    if frame["Market_Return"].abs().gt(1).any():
        raise ValueError(
            "Market_Return appears to use percentage points; provide decimals."
        )
    _validate_unique(frame, ["Date"], "Market returns")
    return frame.sort_values("Date").reset_index(drop=True)


def load_monthly_factors(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["Date"])
    missing = REQUIRED_FACTOR_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(
            "Monthly factor file is missing columns: "
            f"{sorted(missing)}. Values must be decimal monthly returns."
        )
    frame["Month"] = frame["Date"].dt.to_period("M")
    _validate_unique(frame, ["Month"], "Monthly factors")
    if frame[list(REQUIRED_FACTOR_COLUMNS - {"Date"})].abs().gt(1).any().any():
        raise ValueError("Monthly factor values must be decimal returns.")
    return frame.sort_values("Month").set_index("Month")


def _rolling_beta(
    returns: pd.DataFrame,
    market: pd.Series,
    window: int,
    min_observations: int,
    mask: pd.Series | None = None,
) -> pd.DataFrame:
    y = market.reindex(returns.index)
    if mask is not None:
        y = y.where(mask)
    y_frame = pd.DataFrame(
        np.broadcast_to(y.to_numpy()[:, None], returns.shape),
        index=returns.index,
        columns=returns.columns,
    )
    x_frame = returns.where(mask, axis=0) if mask is not None else returns
    valid = x_frame.notna() & y_frame.notna()
    x = x_frame.where(valid, 0.0)
    y_frame = y_frame.where(valid, 0.0)
    n = valid.astype(float).rolling(window, min_periods=1).sum()
    sum_x = x.rolling(window, min_periods=1).sum()
    sum_y = y_frame.rolling(window, min_periods=1).sum()
    sum_xy = (x * y_frame).rolling(window, min_periods=1).sum()
    sum_yy = (y_frame * y_frame).rolling(window, min_periods=1).sum()
    covariance = sum_xy - sum_x * sum_y / n.where(n > 0)
    variance = sum_yy - sum_y.pow(2) / n.where(n > 0)
    beta = covariance.div(variance.where(variance > 0))
    return beta.where(n >= min_observations)


def _as_long(frame: pd.DataFrame, value_name: str) -> pd.DataFrame:
    return frame.rename_axis(index="Date", columns="Ticker").stack(
        future_stack=True
    ).rename(value_name).reset_index()


def _join_point_in_time_characteristics(
    panel: pd.DataFrame, characteristics: pd.DataFrame
) -> pd.DataFrame:
    required = {"Available_Date", "Ticker"}
    if not required.issubset(characteristics.columns):
        raise ValueError(
            "Characteristics require Available_Date and Ticker so that "
            "fundamental data cannot be used before publication."
        )
    chars = characteristics.copy()
    chars["Available_Date"] = pd.to_datetime(chars["Available_Date"])
    if "Date" in chars:
        chars = chars.drop(columns="Date")
    if "Market_Cap" in chars and "Market_Cap" in panel:
        chars = chars.drop(columns="Market_Cap")
    _validate_unique(chars, ["Ticker", "Available_Date"], "Characteristics")
    result = panel.copy()
    result["Formation_Date"] = result["Month"].dt.to_timestamp("M")
    result = result.sort_values(["Formation_Date", "Ticker"])
    merged = []
    for ticker, group in result.groupby("Ticker", sort=False):
        source = chars.loc[chars["Ticker"] == ticker].drop(columns="Ticker")
        if source.empty:
            merged.append(group)
            continue
        group = pd.merge_asof(
            group.sort_values("Formation_Date"),
            source.sort_values("Available_Date"),
            left_on="Formation_Date",
            right_on="Available_Date",
            direction="backward",
            allow_exact_matches=False,
        )
        merged.append(group)
    result = pd.concat(merged, ignore_index=True)
    if "Book_Equity" in result and "Market_Cap" in result:
        result["Book_to_Market"] = (
            pd.to_numeric(result["Book_Equity"], errors="coerce")
            / pd.to_numeric(result["Market_Cap"], errors="coerce")
        )
    if "Market_Cap" in result:
        result["Size"] = np.log(
            pd.to_numeric(result["Market_Cap"], errors="coerce").where(
                result["Market_Cap"] > 0
            )
        )
    return result.drop(columns="Formation_Date")


def build_monthly_panel(
    prices: pd.DataFrame,
    market_returns: pd.DataFrame,
    config: ResearchConfig = ResearchConfig(),
    characteristics: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build end-of-month signals and strictly subsequent forward returns."""
    missing = REQUIRED_PRICE_COLUMNS - set(prices.columns)
    if missing:
        raise ValueError(f"Prices are missing columns: {sorted(missing)}")
    missing = REQUIRED_MARKET_COLUMNS - set(market_returns.columns)
    if missing:
        raise ValueError(f"Market returns are missing columns: {sorted(missing)}")
    p = prices.copy()
    m = market_returns.copy()
    p["Date"] = pd.to_datetime(p["Date"])
    m["Date"] = pd.to_datetime(m["Date"])
    _validate_unique(p, ["Date", "Ticker"], "Prices")
    _validate_unique(m, ["Date"], "Market returns")
    p["Adj_Close"] = pd.to_numeric(p["Adj_Close"], errors="coerce")
    m["Market_Return"] = pd.to_numeric(m["Market_Return"], errors="coerce")
    p = p.dropna(subset=["Adj_Close"])
    m = m.dropna(subset=["Market_Return"]).sort_values("Date")
    calendar = pd.DatetimeIndex(m["Date"].drop_duplicates()).sort_values()
    if calendar.empty:
        raise ValueError("Market returns have no usable dates.")
    market = m.set_index("Date")["Market_Return"].reindex(calendar)
    tickers = sorted(p["Ticker"].astype(str).unique())
    prices_wide = (
        p.assign(Ticker=p["Ticker"].astype(str))
        .pivot(index="Date", columns="Ticker", values="Adj_Close")
        .reindex(index=calendar, columns=tickers)
    )
    daily_returns = prices_wide.pct_change(fill_method=None)
    month_ends = pd.Series(calendar, index=calendar).groupby(
        calendar.to_period("M")
    ).last()
    months = pd.PeriodIndex(month_ends.index, freq="M", name="Month")
    is_down = market < config.downside_threshold

    daily_excess_down = daily_returns.sub(market, axis=0).where(is_down, axis=0)
    drp = daily_excess_down.rolling(
        config.drp_lookback_days, min_periods=config.min_downside_days
    ).mean()
    downside_count = daily_excess_down.notna().rolling(
        config.drp_lookback_days, min_periods=1
    ).sum()
    drp = drp.where(downside_count >= config.min_downside_days)
    beta = _rolling_beta(
        daily_returns, market, config.drp_lookback_days, config.min_beta_days
    )
    downside_beta = _rolling_beta(
        daily_returns,
        market,
        config.drp_lookback_days,
        config.min_downside_days,
        mask=is_down,
    )
    volatility = daily_returns.rolling(
        config.drp_lookback_days, min_periods=config.min_beta_days
    ).std() * np.sqrt(252)
    feature_date_index = pd.DatetimeIndex(month_ends.to_numpy())
    feature_frames = {
        "DRP": drp.reindex(feature_date_index),
        "Beta": beta.reindex(feature_date_index),
        "Downside_Beta": downside_beta.reindex(feature_date_index),
        "Volatility": volatility.reindex(feature_date_index),
    }
    features = pd.concat(
        {
            name: _as_long(frame, name).set_index(["Date", "Ticker"])[name]
            for name, frame in feature_frames.items()
        },
        axis=1,
    ).reset_index()
    features["Month"] = features["Date"].dt.to_period("M")

    month_end_prices = prices_wide.loc[feature_date_index].copy()
    month_end_prices.index = months
    monthly_returns = month_end_prices.pct_change(fill_method=None)
    monthly_returns.index.name = "Month"
    monthly_long = _as_long(monthly_returns, "Return").rename(
        columns={"Date": "Month"}
    )

    # Momentum excludes the most recent month; reversal is the most recent month.
    momentum = (
        (1 + monthly_returns.shift(1))
        .rolling(11, min_periods=9)
        .apply(np.prod, raw=True)
        - 1
    )
    reversal = monthly_returns.shift(1)
    features = features.merge(monthly_long, on=["Month", "Ticker"], how="left")
    features = features.merge(
        _as_long(momentum, "Momentum").rename(columns={"Date": "Month"}),
        on=["Month", "Ticker"], how="left"
    )
    features = features.merge(
        _as_long(reversal, "Reversal").rename(columns={"Date": "Month"}),
        on=["Month", "Ticker"], how="left"
    )
    if "Market_Cap" in p.columns:
        cap_wide = (
            p.pivot(index="Date", columns="Ticker", values="Market_Cap")
            .reindex(index=feature_date_index, columns=tickers)
        )
        cap_wide.index = months
        caps = _as_long(cap_wide, "Market_Cap").rename(columns={"Date": "Month"})
        features = features.merge(caps, on=["Month", "Ticker"], how="left")
        features["Size"] = np.log(
            pd.to_numeric(features["Market_Cap"], errors="coerce").where(
                pd.to_numeric(features["Market_Cap"], errors="coerce") > 0
            )
        )
    if characteristics is not None:
        features = _join_point_in_time_characteristics(features, characteristics)

    monthly_matrix = monthly_returns.reindex(months)
    for horizon in config.holding_periods:
        forward = pd.DataFrame(
            1.0, index=months, columns=monthly_matrix.columns, dtype=float
        )
        valid = pd.DataFrame(
            True, index=months, columns=monthly_matrix.columns, dtype=bool
        )
        for offset in range(1, horizon + 1):
            step = monthly_matrix.shift(-offset)
            forward = forward * (1 + step).where(step.notna(), 1.0)
            valid &= step.notna()
        forward = (forward - 1).where(valid)
        forward_long = _as_long(forward, f"Forward_{horizon}M").rename(
            columns={"Date": "Month"}
        )
        features = features.merge(
            forward_long, on=["Month", "Ticker"], how="left"
        )

    start = pd.Period(config.start_date, freq="M")
    end = pd.Period(config.end_date, freq="M")
    features = features.loc[features["Month"].between(start, end)].copy()
    features = features.sort_values(["Month", "Ticker"]).reset_index(drop=True)
    features["DRP_Neutral"] = beta_neutralize_drp(features)
    return features


def beta_neutralize_drp(panel: pd.DataFrame) -> pd.Series:
    """Cross-sectionally residualize DRP on market beta within each month."""
    output = pd.Series(np.nan, index=panel.index, dtype=float)
    for _, group in panel.groupby("Month"):
        valid = group[["DRP", "Beta"]].dropna()
        if len(valid) < 3 or valid["Beta"].nunique() < 2:
            continue
        design = sm.add_constant(valid["Beta"])
        residuals = sm.OLS(valid["DRP"], design).fit().resid
        output.loc[valid.index] = residuals
    return output


def _assign_quantiles(values: pd.Series, count: int) -> pd.Series:
    valid = values.dropna()
    labels = pd.Series(np.nan, index=values.index, dtype=float)
    if len(valid) < count:
        return labels
    ranked = valid.rank(method="first")
    labels.loc[valid.index] = pd.qcut(
        ranked, q=count, labels=False, duplicates="drop"
    ).astype(float) + 1
    return labels


def _weights(group: pd.DataFrame, method: str) -> pd.Series:
    if method == "equal":
        return pd.Series(1.0 / len(group), index=group.index)
    if method == "value":
        if "Market_Cap" not in group:
            raise ValueError("Value weighting requires Market_Cap.")
        cap = pd.to_numeric(group["Market_Cap"], errors="coerce")
        if cap.isna().any() or (cap <= 0).any() or cap.sum() <= 0:
            return pd.Series(np.nan, index=group.index)
        return cap / cap.sum()
    raise ValueError("weighting must be 'equal' or 'value'.")


def build_portfolios(
    panel: pd.DataFrame,
    signals: Iterable[str] = (
        "DRP",
        "DRP_Neutral",
        "Momentum",
        "Reversal",
        "Volatility",
        "Beta",
        "Downside_Beta",
    ),
    weighting: str = "equal",
    transaction_cost_bps: float = 0.0,
    portfolio_count: int = 5,
) -> pd.DataFrame:
    """Construct monthly quintiles and strategy-specific long-short returns."""
    records: list[dict] = []
    for signal in signals:
        if signal not in panel:
            continue
        for horizon_column in [
            c for c in panel if c.startswith("Forward_") and c.endswith("M")
        ]:
            horizon = int(horizon_column.removeprefix("Forward_").removesuffix("M"))
            formed = panel[["Month", "Ticker", signal, horizon_column] +
                           (["Market_Cap"] if "Market_Cap" in panel else [])].copy()
            direction = -1 if signal == "Momentum" else 1
            previous_weights: dict[tuple[int, str], pd.Series] = {}
            for month, month_group in formed.groupby("Month", sort=True):
                month_group = month_group.dropna(subset=[signal])
                labels = _assign_quantiles(month_group[signal], portfolio_count)
                month_group = month_group.assign(Quantile=labels)
                month_group = month_group.dropna(subset=["Quantile"])
                legs: dict[int, tuple[float, float]] = {}
                for quantile, group in month_group.groupby("Quantile"):
                    group = group.copy()
                    if len(group) < 5:
                        continue
                    weights = _weights(group, weighting)
                    if weights.isna().any():
                        continue
                    missing_returns = int(group[horizon_column].isna().sum())
                    gross = (
                        float((weights * group[horizon_column]).sum())
                        if missing_returns == 0 else np.nan
                    )
                    key = (int(quantile), signal)
                    previous = previous_weights.get(key)
                    current = pd.Series(weights.to_numpy(), index=group["Ticker"])
                    turnover = 1.0 if previous is None else 0.5 * float(
                        current.reindex(current.index.union(previous.index), fill_value=0)
                        .sub(previous.reindex(current.index.union(previous.index), fill_value=0))
                        .abs()
                        .sum()
                    )
                    previous_weights[key] = current
                    cost = 2 * turnover * transaction_cost_bps / 10_000
                    net = gross - cost
                    records.append({
                        "Month": month, "Signal": signal, "Horizon_M": horizon,
                        "Weighting": weighting, "Portfolio": f"Q{int(quantile)}",
                        "Return_Gross": gross, "Return_Net": net,
                        "Turnover_One_Way": turnover, "Cost": cost,
                        "N_Stocks": len(group),
                        "N_Missing_Returns": missing_returns,
                    })
                    if missing_returns == 0:
                        legs[int(quantile)] = (gross, turnover)
                if 1 in legs and portfolio_count in legs:
                    low, high = legs[1], legs[portfolio_count]
                    gross = direction * (low[0] - high[0])
                    turnover = low[1] + high[1]
                    cost = 2 * turnover * transaction_cost_bps / 10_000
                    records.append({
                        "Month": month, "Signal": signal, "Horizon_M": horizon,
                        "Weighting": weighting, "Portfolio": "Long_Short",
                        "Return_Gross": gross, "Return_Net": gross - cost,
                        "Turnover_One_Way": turnover, "Cost": cost,
                        "N_Stocks": int(month_group["Ticker"].nunique()),
                        "N_Missing_Returns": 0,
                    })
    return pd.DataFrame.from_records(records)


def portfolio_summary(portfolios: pd.DataFrame, nw_lags: int = 6) -> pd.DataFrame:
    output = []
    for keys, group in portfolios.groupby(
        ["Signal", "Horizon_M", "Weighting", "Portfolio"], sort=False
    ):
        series = group.sort_values("Month")["Return_Net"].dropna()
        if series.empty:
            continue
        horizon = int(keys[1])
        annualization = 12 / horizon
        mean = float(series.mean())
        std = float(series.std(ddof=1))
        fit = sm.OLS(series.to_numpy(), np.ones((len(series), 1))).fit(
            cov_type="HAC",
            cov_kwds={
                "maxlags": min(
                    max(nw_lags, horizon - 1), max(0, len(series) - 1)
                )
            },
        )
        wealth = (1 + series).cumprod()
        drawdown = wealth.div(wealth.cummax()).sub(1)
        output.append({
            "Signal": keys[0], "Horizon_M": keys[1], "Weighting": keys[2],
            "Portfolio": keys[3], "N_Months": len(series),
            "Mean_Horizon_Return": mean,
            "Annualized_Return": (1 + mean) ** annualization - 1,
            "Annualized_Volatility": std * np.sqrt(annualization),
            "Annualized_Sharpe": mean / std * np.sqrt(annualization)
            if std > 0 else np.nan,
            "NW_t": float(fit.tvalues[0]), "NW_p": float(fit.pvalues[0]),
            "Max_Drawdown": float(drawdown.min()) if horizon == 1 else np.nan,
            "Mean_Turnover": float(group["Turnover_One_Way"].mean()),
            "Total_Cost": float(group["Cost"].sum()),
        })
    return pd.DataFrame(output)


def adjust_pvalues(pvalues: pd.Series) -> pd.DataFrame:
    """Return family-wise Bonferroni and Benjamini-Hochberg adjusted p-values."""
    p = pd.to_numeric(pvalues, errors="coerce")
    valid = p.dropna()
    result = pd.DataFrame(index=p.index, columns=["Bonferroni_p", "FDR_q"], dtype=float)
    if valid.empty:
        return result
    count = len(valid)
    result.loc[valid.index, "Bonferroni_p"] = (valid * count).clip(upper=1)
    ordered = valid.sort_values()
    ranks = np.arange(1, count + 1, dtype=float)
    adjusted = ordered.to_numpy() * count / ranks
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1].clip(0, 1)
    result.loc[ordered.index, "FDR_q"] = adjusted
    return result


def information_coefficients(
    panel: pd.DataFrame,
    signals: Iterable[str] = ("DRP", "DRP_Neutral"),
    nw_lags: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly cross-sectional Spearman ICs and HAC inference by horizon."""
    rows = []
    for signal in signals:
        if signal not in panel:
            continue
        for target in [
            c for c in panel if c.startswith("Forward_") and c.endswith("M")
        ]:
            horizon = int(target.removeprefix("Forward_").removesuffix("M"))
            for month, group in panel.groupby("Month", sort=True):
                clean = group[[signal, target]].replace(
                    [np.inf, -np.inf], np.nan
                ).dropna()
                if len(clean) < 3 or clean[signal].nunique() < 2:
                    continue
                ic = clean[signal].corr(clean[target], method="spearman")
                if pd.notna(ic):
                    rows.append({
                        "Month": month, "Signal": signal, "Horizon_M": horizon,
                        "IC": float(ic), "N_Stocks": len(clean),
                    })
    monthly = pd.DataFrame(rows)
    summary = []
    if not monthly.empty:
        for keys, group in monthly.groupby(["Signal", "Horizon_M"], sort=False):
            series = group.sort_values("Month")["IC"]
            fit = sm.OLS(series.to_numpy(), np.ones((len(series), 1))).fit(
                cov_type="HAC",
                cov_kwds={
                    "maxlags": min(
                        max(nw_lags, int(keys[1]) - 1),
                        max(0, len(series) - 1),
                    )
                },
            )
            mean = float(series.mean())
            std = float(series.std(ddof=1))
            summary.append({
                "Signal": keys[0], "Horizon_M": int(keys[1]),
                "N_Months": len(series), "Mean_IC": mean,
                "ICIR": mean / std if std > 0 else np.nan,
                "NW_t": float(fit.tvalues[0]), "NW_p": float(fit.pvalues[0]),
            })
    summary_frame = pd.DataFrame(summary)
    if not summary_frame.empty:
        adjusted = adjust_pvalues(summary_frame["NW_p"])
        summary_frame = pd.concat([summary_frame, adjusted], axis=1)
    return monthly, summary_frame


def factor_alphas(
    portfolios: pd.DataFrame,
    factors: pd.DataFrame,
    nw_lags: int = 6,
) -> pd.DataFrame:
    """Estimate CAPM, FF3, and FF5 alphas for monthly portfolio returns."""
    factor_data = factors.copy()
    if "Month" not in factor_data:
        if isinstance(factor_data.index, pd.PeriodIndex):
            factor_data["Month"] = factor_data.index
        else:
            factor_data["Month"] = pd.to_datetime(factor_data["Date"]).dt.to_period("M")
    factor_data = factor_data.reset_index(drop=True)
    model_specs = {
        "CAPM": ["MKT"],
        "FF3": ["MKT", "SMB", "HML"],
        "FF5": ["MKT", "SMB", "HML", "RMW", "CMA"],
    }
    output = []
    # Monthly factor returns only line up with one-month portfolio payoffs.
    selected = portfolios.loc[
        (portfolios["Portfolio"] == "Long_Short")
        & (portfolios["Horizon_M"] == 1)
    ].copy()
    selected["Month"] = selected["Month"] + 1
    for _, group in selected.groupby(["Signal", "Horizon_M", "Weighting"]):
        merged = group.merge(factor_data, on="Month", how="inner")
        for model, factors_used in model_specs.items():
            clean = merged[["Return_Net", "RF"] + factors_used].dropna()
            if len(clean) <= len(factors_used) + 2:
                continue
            y = clean["Return_Net"] - clean["RF"]
            x = sm.add_constant(clean[factors_used], has_constant="add")
            if np.linalg.matrix_rank(x.to_numpy()) < x.shape[1]:
                raise ValueError(
                    f"{model} factors are rank-deficient for "
                    f"{group['Signal'].iloc[0]} ({group['Weighting'].iloc[0]})."
                )
            fit = sm.OLS(y, x).fit(
                cov_type="HAC",
                cov_kwds={"maxlags": min(nw_lags, len(clean) - 1)},
            )
            output.append({
                "Signal": group["Signal"].iloc[0],
                "Horizon_M": int(group["Horizon_M"].iloc[0]),
                "Weighting": group["Weighting"].iloc[0],
                "Model": model, "Alpha": float(fit.params["const"]),
                "Alpha_NW_t": float(fit.tvalues["const"]),
                "Alpha_NW_p": float(fit.pvalues["const"]), "N_Months": len(clean),
                "R_Squared": float(fit.rsquared),
            })
    return pd.DataFrame(output)


def robustness_analysis(
    prices: pd.DataFrame,
    market_returns: pd.DataFrame,
    base_config: ResearchConfig,
    base_panel: pd.DataFrame,
) -> pd.DataFrame:
    """Run prespecified DRP window, market threshold, cost, and subperiod checks."""
    rows: list[dict] = []

    def append_result(
        label: str, value: str, portfolios: pd.DataFrame, horizon: int = 1
    ) -> None:
        if portfolios.empty:
            rows.append({"Test": label, "Setting": value, "N_Months": 0})
            return
        sample = portfolios.loc[
            (portfolios["Signal"] == "DRP")
            & (portfolios["Portfolio"] == "Long_Short")
            & (portfolios["Horizon_M"] == horizon)
        ]
        if sample.empty:
            rows.append({"Test": label, "Setting": value, "N_Months": 0})
            return
        returns = sample["Return_Net"].dropna()
        rows.append({
            "Test": label, "Setting": value, "N_Months": len(returns),
            "Mean_Monthly_Return": returns.mean(),
            "NW_p": portfolio_summary(sample, base_config.nw_lags)
            .get("NW_p", pd.Series(dtype=float)).iloc[0]
            if len(returns) else np.nan,
        })

    for days in (63, 126, 252):
        if days < base_config.min_downside_days:
            continue
        config = ResearchConfig(
            **{
                **asdict(base_config),
                "drp_lookback_days": days,
                "holding_periods": (1,),
            }
        )
        panel = build_monthly_panel(prices, market_returns, config)
        portfolios = build_portfolios(
            panel, signals=("DRP",), transaction_cost_bps=base_config.transaction_cost_bps
        )
        append_result("DRP_lookback_days", str(days), portfolios)

    for threshold in (0.0, -0.005, -0.01):
        config = ResearchConfig(
            **{
                **asdict(base_config),
                "downside_threshold": threshold,
                "holding_periods": (1,),
            }
        )
        panel = build_monthly_panel(prices, market_returns, config)
        portfolios = build_portfolios(
            panel, signals=("DRP",), transaction_cost_bps=base_config.transaction_cost_bps
        )
        append_result("Down_market_threshold", str(threshold), portfolios)

    for cost in (0.0, 10.0, 25.0, 50.0):
        portfolios = build_portfolios(
            base_panel,
            signals=("DRP",),
            transaction_cost_bps=cost,
            portfolio_count=base_config.portfolios,
        )
        append_result("Transaction_cost_bps", str(cost), portfolios)

    base = build_portfolios(
        base_panel,
        signals=("DRP",),
        transaction_cost_bps=base_config.transaction_cost_bps,
        portfolio_count=base_config.portfolios,
    )
    long_short = base.loc[base["Portfolio"] == "Long_Short"].copy()
    start_year = int(base_config.start_date[:4])
    end_year = int(base_config.end_date[:4])
    split_year = start_year + max(1, int((end_year - start_year + 1) * 0.6))
    split = pd.Period(f"{split_year}-01", freq="M")
    for label, mask in (
        ("In_sample", long_short["Month"] < split),
        ("Out_of_sample_fixed_rule", long_short["Month"] >= split),
    ):
        append_result(label, f"formation month split at {split}", long_short.loc[mask])

    for horizon, group in long_short.groupby("Horizon_M"):
        ordered = group.sort_values("Month").copy()
        first_month = ordered["Month"].iloc[0].ordinal
        nonoverlap = ordered.loc[
            ordered["Month"].map(
                lambda month: (month.ordinal - first_month) % int(horizon) == 0
            )
        ]
        append_result(
            "Non_overlapping_holding", f"{horizon}M", nonoverlap,
            horizon=int(horizon),
        )
    return pd.DataFrame(rows)


def fama_macbeth(
    panel: pd.DataFrame,
    target: str = "Forward_1M",
    predictors: tuple[str, ...] = (
        "DRP", "Beta", "Size", "Book_to_Market", "Momentum", "Reversal",
        "Volatility", "Downside_Beta", "Profitability",
    ),
    nw_lags: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run monthly cross-sectional regressions and HAC inference on mean slopes."""
    available = [column for column in predictors if column in panel.columns]
    if "DRP" not in available or target not in panel:
        raise ValueError(f"Fama-MacBeth requires DRP and target {target}.")
    monthly_coefficients = []
    for month, group in panel.groupby("Month", sort=True):
        clean = group[[target, *available]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(clean) < len(available) + 3:
            continue
        # Standardize characteristics within each cross-section for comparability.
        x = clean[available].copy()
        std = x.std(ddof=0).replace(0, np.nan)
        x = (x - x.mean()) / std
        data = pd.concat([clean[target].rename(target), x], axis=1).dropna()
        if len(data) < len(available) + 3:
            continue
        fit = sm.OLS(data[target], sm.add_constant(data[available])).fit()
        row = {"Month": month, "N_Stocks": len(data)}
        row.update(fit.params.to_dict())
        monthly_coefficients.append(row)
    coefficients = pd.DataFrame(monthly_coefficients)
    if coefficients.empty:
        return coefficients, pd.DataFrame()
    estimates = []
    for name in ["const", *available]:
        series = coefficients[name].dropna()
        fit = sm.OLS(series.to_numpy(), np.ones((len(series), 1))).fit(
            cov_type="HAC",
            cov_kwds={"maxlags": min(nw_lags, max(0, len(series) - 1))},
        )
        estimates.append({
            "Variable": name, "Mean_Premium": float(fit.params[0]),
            "NW_t": float(fit.tvalues[0]), "NW_p": float(fit.pvalues[0]),
            "N_Months": len(series),
        })
    return coefficients, pd.DataFrame(estimates)


def portfolio_growth(portfolios: pd.DataFrame) -> pd.DataFrame:
    """Create realized cumulative wealth paths for one-month portfolios only."""
    monthly = portfolios.loc[portfolios["Horizon_M"] == 1].copy()
    paths = []
    for _, group in monthly.groupby(
        ["Signal", "Weighting", "Portfolio"], sort=False
    ):
        group = group.sort_values("Month").copy()
        group["Cumulative_Wealth"] = (1 + group["Return_Net"]).cumprod()
        group["Drawdown"] = (
            group["Cumulative_Wealth"]
            / group["Cumulative_Wealth"].cummax()
            - 1
        )
        paths.append(group)
    return pd.concat(paths, ignore_index=True) if paths else pd.DataFrame()


def strategy_correlations(portfolios: pd.DataFrame) -> pd.DataFrame:
    sample = portfolios.loc[
        (portfolios["Portfolio"] == "Long_Short")
        & (portfolios["Horizon_M"] == 1)
    ]
    if sample.empty:
        return pd.DataFrame()
    return (
        sample.pivot_table(
            index=["Month", "Weighting"], columns="Signal", values="Return_Net"
        )
        .corr(method="pearson")
        .rename_axis(index="Signal_1", columns="Signal_2")
        .stack(future_stack=True)
        .rename("Correlation")
        .reset_index()
    )


def data_quality_report(prices: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    market_dates = pd.DatetimeIndex(market["Date"].drop_duplicates())
    counts = prices.groupby("Ticker")["Date"].agg(
        First_Date="min", Last_Date="max", Observed_Days="nunique"
    )
    counts["Market_Sessions_In_Range"] = [
        int(((market_dates >= first) & (market_dates <= last)).sum())
        for first, last in zip(counts["First_Date"], counts["Last_Date"])
    ]
    counts["Daily_Price_Coverage"] = (
        counts["Observed_Days"] / counts["Market_Sessions_In_Range"]
    )
    if "Volume" in prices:
        zero_volume = prices.assign(Zero_Volume=prices["Volume"].eq(0))
        counts["Zero_Volume_Observations"] = zero_volume.groupby("Ticker")[
            "Zero_Volume"
        ].sum()
    counts["Total_Securities"] = len(counts)
    counts["Market_Start"] = market["Date"].min()
    counts["Market_End"] = market["Date"].max()
    return counts.reset_index()


def forward_return_coverage(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in [
        name for name in panel if name.startswith("Forward_") and name.endswith("M")
    ]:
        horizon = int(column.removeprefix("Forward_").removesuffix("M"))
        eligible = panel.loc[panel["DRP"].notna()]
        observed = eligible.loc[eligible[column].notna()]
        rows.append({
            "Horizon_M": horizon,
            "Eligible_Formation_Observations": len(eligible),
            "Observed_Forward_Returns": len(observed),
            "Coverage": len(observed) / len(eligible) if len(eligible) else np.nan,
            "First_Formation_Month": observed["Month"].min()
            if not observed.empty else pd.NaT,
            "Last_Formation_Month": observed["Month"].max()
            if not observed.empty else pd.NaT,
            "Formation_Months": observed["Month"].nunique(),
        })
    return pd.DataFrame(rows)


def run_research(
    prices_path: str | Path,
    market_path: str | Path,
    output_dir: str | Path,
    config: ResearchConfig = ResearchConfig(),
    factor_path: str | Path | None = None,
    characteristics_path: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    prices = load_prices(prices_path)
    market = load_market_returns(market_path)
    characteristics = (
        pd.read_csv(characteristics_path, parse_dates=["Available_Date"])
        if characteristics_path else None
    )
    panel = build_monthly_panel(prices, market, config, characteristics)
    weightings = ["equal"]
    if "Market_Cap" in panel:
        weightings.append("value")
    portfolios = pd.concat(
        [
            build_portfolios(
                panel,
                weighting=weighting,
                transaction_cost_bps=config.transaction_cost_bps,
                portfolio_count=config.portfolios,
            )
            for weighting in weightings
        ],
        ignore_index=True,
    )
    tables = {
        "monthly_panel": panel,
        "portfolio_returns": portfolios,
        "portfolio_summary": portfolio_summary(portfolios, config.nw_lags),
        "portfolio_growth": portfolio_growth(portfolios),
        "strategy_correlations": strategy_correlations(portfolios),
        "data_quality": data_quality_report(prices, market),
        "forward_return_coverage": forward_return_coverage(panel),
    }
    long_short_summary = tables["portfolio_summary"].loc[
        tables["portfolio_summary"]["Portfolio"] == "Long_Short"
    ].reset_index(drop=True)
    if not long_short_summary.empty:
        adjusted = adjust_pvalues(long_short_summary["NW_p"])
        tables["portfolio_inference"] = pd.concat(
            [long_short_summary, adjusted], axis=1
        )
    ic_monthly, ic_summary = information_coefficients(
        panel, nw_lags=config.nw_lags
    )
    tables["monthly_information_coefficients"] = ic_monthly
    tables["information_coefficient_summary"] = ic_summary
    tables["robustness"] = robustness_analysis(
        prices, market, config, panel
    )
    if factor_path:
        factors = load_monthly_factors(factor_path)
        tables["factor_alphas"] = factor_alphas(
            portfolios, factors, config.nw_lags
        )
    fm_tables = []
    fm_summaries = []
    for variant, source_column in [
        ("Raw", "DRP"),
        ("Beta_Neutral", "DRP_Neutral"),
    ]:
        if source_column not in panel:
            continue
        fm_panel = panel.copy()
        fm_panel["DRP"] = panel[source_column]
        coefficients, summary = fama_macbeth(fm_panel, nw_lags=config.nw_lags)
        if not coefficients.empty:
            coefficients["DRP_Variant"] = variant
            fm_tables.append(coefficients)
        if not summary.empty:
            summary["DRP_Variant"] = variant
            fm_summaries.append(summary)
    tables["fama_macbeth_monthly"] = (
        pd.concat(fm_tables, ignore_index=True) if fm_tables else pd.DataFrame()
    )
    tables["fama_macbeth_summary"] = (
        pd.concat(fm_summaries, ignore_index=True)
        if fm_summaries else pd.DataFrame()
    )
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    pd.Series(asdict(config)).to_json(
        output / "research_config.json", force_ascii=False, indent=2
    )
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", required=True, help="Daily adjusted prices CSV")
    parser.add_argument("--market", required=True, help="Daily market returns CSV")
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument("--factors", help="Monthly RF/MKT/SMB/HML/RMW/CMA CSV")
    parser.add_argument("--characteristics", help="Point-in-time firm data CSV")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--lookback", type=int, default=252)
    parser.add_argument("--min-downside-days", type=int, default=30)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    args = parser.parse_args()
    config = ResearchConfig(
        start_date=args.start,
        end_date=args.end,
        drp_lookback_days=args.lookback,
        min_downside_days=args.min_downside_days,
        transaction_cost_bps=args.cost_bps,
    )
    results = run_research(
        args.prices, args.market, args.output, config,
        args.factors, args.characteristics,
    )
    print(f"Research tables saved to {Path(args.output).resolve()}")
    print(f"Panel rows: {len(results['monthly_panel']):,}")
    print(f"Portfolio observations: {len(results['portfolio_returns']):,}")


if __name__ == "__main__":
    main()
