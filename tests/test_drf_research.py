import numpy as np
import pandas as pd

from drf_research import (
    ResearchConfig,
    adjust_pvalues,
    beta_neutralize_drp,
    build_monthly_panel,
    build_portfolios,
    _join_point_in_time_characteristics,
    run_research,
)


def synthetic_inputs():
    dates = pd.bdate_range("2020-01-01", "2022-12-30")
    market_return = np.where(np.arange(len(dates)) % 2, -0.006, 0.003)
    market = pd.DataFrame({"Date": dates, "Market_Return": market_return})
    rows = []
    for number in range(25):
        daily_return = (
            market_return * (0.5 + number / 20)
            + ((np.arange(len(dates)) + number) % 7 - 3) * 0.0004
        )
        prices = 20 * np.cumprod(1 + daily_return)
        rows.extend(
            {
                "Date": date,
                "Ticker": f"T{number:02}",
                "Adj_Close": price,
                "Market_Cap": (number + 1) * 1_000_000,
            }
            for date, price in zip(dates, prices)
        )
    return pd.DataFrame(rows), market


def test_monthly_panel_uses_only_subsequent_returns_and_month_end_prices():
    prices, market = synthetic_inputs()
    config = ResearchConfig(
        start_date="2022-01-01",
        end_date="2022-12-31",
        drp_lookback_days=40,
        min_downside_days=8,
        min_beta_days=8,
        holding_periods=(1, 2),
    )
    panel = build_monthly_panel(prices, market, config)
    row = panel.loc[
        (panel["Month"] == pd.Period("2022-01", freq="M"))
        & (panel["Ticker"] == "T24")
    ].iloc[0]
    closes = (
        prices.loc[prices["Ticker"] == "T24"]
        .assign(Month=lambda frame: frame["Date"].dt.to_period("M"))
        .groupby("Month")["Adj_Close"]
        .last()
    )
    expected = closes.loc[pd.Period("2022-02", freq="M")] / closes.loc[
        pd.Period("2022-01", freq="M")
    ] - 1
    assert np.isclose(row["Forward_1M"], expected)
    expected_two_month = closes.loc[pd.Period("2022-03", freq="M")] / closes.loc[
        pd.Period("2022-01", freq="M")
    ] - 1
    assert np.isclose(row["Forward_2M"], expected_two_month)
    assert pd.isna(
        panel.loc[
            (panel["Month"] == pd.Period("2022-12", freq="M"))
            & (panel["Ticker"] == "T24"),
            "Forward_1M",
        ].iloc[0]
    )
    assert row["DRP"] < 0


def test_beta_neutral_drp_is_cross_sectionally_orthogonal_to_beta():
    panel = pd.DataFrame({
        "Month": [pd.Period("2022-01", freq="M")] * 5,
        "DRP": [0.1, 0.4, 0.2, 0.9, 0.5],
        "Beta": [0.8, 1.0, 0.9, 1.4, 1.1],
    })
    residual = beta_neutralize_drp(panel)
    assert abs(np.corrcoef(residual, panel["Beta"])[0, 1]) < 1e-10


def test_fundamental_information_is_unavailable_on_its_publication_date():
    panel = pd.DataFrame({
        "Month": [pd.Period("2022-01", freq="M"), pd.Period("2022-02", freq="M")],
        "Ticker": ["T00", "T00"],
        "Market_Cap": [100.0, 105.0],
    })
    characteristics = pd.DataFrame({
        "Ticker": ["T00"],
        "Available_Date": [pd.Timestamp("2022-01-31")],
        "Book_Equity": [50.0],
    })
    joined = _join_point_in_time_characteristics(panel, characteristics)
    assert pd.isna(joined.loc[0, "Book_Equity"])
    assert joined.loc[1, "Book_Equity"] == 50.0


def test_missing_future_returns_do_not_change_portfolio_membership():
    panel = pd.DataFrame({
        "Month": [pd.Period("2022-01", freq="M")] * 25,
        "Ticker": [f"T{i:02}" for i in range(25)],
        "DRP": np.arange(25),
        "Forward_1M": np.linspace(0.01, 0.25, 25),
    })
    panel.loc[0, "Forward_1M"] = np.nan
    portfolios = build_portfolios(
        panel,
        signals=("DRP",),
        transaction_cost_bps=0,
        portfolio_count=5,
    )
    low = portfolios.loc[portfolios["Portfolio"] == "Q1"].iloc[0]
    assert low["N_Stocks"] == 5
    assert low["N_Missing_Returns"] == 1
    assert pd.isna(low["Return_Net"])
    assert portfolios.loc[portfolios["Portfolio"] == "Long_Short"].empty


def test_multiple_testing_adjustments():
    adjusted = adjust_pvalues(pd.Series([0.01, 0.04, 0.03]))
    assert np.allclose(adjusted["Bonferroni_p"], [0.03, 0.12, 0.09])
    assert np.allclose(adjusted["FDR_q"], [0.03, 0.04, 0.04])


def test_end_to_end_pipeline_writes_research_tables(tmp_path):
    prices, market = synthetic_inputs()
    prices_path = tmp_path / "prices.csv"
    market_path = tmp_path / "market.csv"
    factors_path = tmp_path / "factors.csv"
    characteristics_path = tmp_path / "characteristics.csv"
    prices.to_csv(prices_path, index=False)
    market.to_csv(market_path, index=False)
    months = pd.period_range("2020-01", "2022-12", freq="M")
    pd.DataFrame({
        "Date": months.to_timestamp("M"),
        "RF": 0.001,
        "MKT": np.linspace(-0.02, 0.02, len(months)),
        "SMB": np.sin(np.arange(len(months))) * 0.01,
        "HML": np.cos(np.arange(len(months))) * 0.01,
        "RMW": np.sin(np.arange(len(months)) / 2) * 0.01,
        "CMA": np.cos(np.arange(len(months)) / 2) * 0.01,
    }).to_csv(factors_path, index=False)
    pd.DataFrame({
        "Ticker": [f"T{i:02}" for i in range(25)],
        "Available_Date": pd.Timestamp("2019-01-01"),
        "Book_Equity": np.arange(25) + 1_000_000,
        "Profitability": np.linspace(-0.1, 0.2, 25),
        "Investment": np.linspace(-0.05, 0.1, 25),
    }).to_csv(characteristics_path, index=False)
    tables = run_research(
        prices_path,
        market_path,
        tmp_path / "results",
        ResearchConfig(
            start_date="2020-01-01",
            end_date="2022-12-31",
            drp_lookback_days=40,
            min_downside_days=8,
            min_beta_days=8,
            holding_periods=(1, 2),
        ),
        factors_path,
        characteristics_path,
    )
    assert "CAPM" in set(tables["factor_alphas"]["Model"])
    assert {"Raw", "Beta_Neutral"}.issubset(
        set(tables["fama_macbeth_summary"]["DRP_Variant"])
    )
    assert (tmp_path / "results" / "portfolio_growth.csv").is_file()
    assert len(tables["robustness"]) >= 8
