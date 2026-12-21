import pandas as pd

from drf_data_quality import audit_research_database


def write_source_tables(directory):
    dates = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-02-03", "2020-02-04"])
    pd.DataFrame({
        "stock_id": ["2330", "9999"],
        "market": ["TWSE", "TPEx"],
        "listing_date": ["2019-01-02", "2019-01-02"],
        "delisting_date": [None, "2020-02-04"],
        "industry": ["Semiconductors", "Technology"],
    }).to_csv(directory / "stock_master.csv", index=False)
    price_rows = []
    for stock_id in ["2330", "9999"]:
        values = [100.0, 200.0 if stock_id == "2330" else 101.0, 102.0, 103.0]
        for date, price in zip(dates, values):
            price_rows.append({
                "date": date,
                "stock_id": stock_id,
                "close": price,
                "adjusted_close": price,
                "volume": 1000,
                "turnover": 100000,
                "trading_status": "TRADED",
            })
    pd.DataFrame(price_rows).to_csv(directory / "daily_prices.csv", index=False)
    pd.DataFrame(columns=[
        "stock_id", "ex_date", "action_type", "cash_dividend",
        "stock_dividend", "split_ratio",
    ]).to_csv(directory / "corporate_actions.csv", index=False)
    pd.DataFrame({
        "stock_id": ["2330", "9999"],
        "fiscal_period": ["2019-12-31", "2019-12-31"],
        "announcement_date": ["2020-01-15", "2020-01-20"],
        "market_cap": [1_000_000, 500_000],
        "book_equity": [500_000, 250_000],
        "total_assets": [2_000_000, 1_000_000],
        "net_income": [100_000, 50_000],
    }).to_csv(directory / "monthly_fundamentals.csv", index=False)
    pd.DataFrame({
        "date": dates,
        "market_total_return": [0.01, -0.01, 0.005, -0.002],
        "market_index": [100, 99, 100, 101],
    }).to_csv(directory / "market_returns.csv", index=False)
    pd.DataFrame({
        "date": ["2020-01-31", "2020-02-29"],
        "annual_rate": [0.02, 0.02],
        "monthly_rf": [0.001, 0.001],
        "source": ["CBC", "CBC"],
    }).to_csv(directory / "risk_free_rates.csv", index=False)


def test_audit_flags_extreme_returns_without_deleting_source_rows(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    write_source_tables(source)
    original_rows = len(pd.read_csv(source / "daily_prices.csv"))

    results = audit_research_database(
        source,
        tmp_path / "reports",
        start_date="2020-01-01",
        end_date="2020-02-29",
    )

    extreme_check = results["quality_checks"].set_index("check").loc[
        "extreme_adjusted_returns"
    ]
    assert extreme_check["status"] == "WARN"
    assert extreme_check["issue_count"] == 1
    delisting_check = results["quality_checks"].set_index("check").loc[
        "delisted_security_returns"
    ]
    assert delisting_check["status"] == "WARN"
    assert delisting_check["issue_count"] == 1
    assert results["passed"]
    assert len(pd.read_csv(source / "daily_prices.csv")) == original_rows
    assert (tmp_path / "reports" / "security_coverage.csv").is_file()
    assert (tmp_path / "reports" / "delisted_security_review.csv").is_file()
