"""Audit the six normalized source tables required by the Taiwan DRF study."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


TABLE_SCHEMAS = {
    "stock_master.csv": {
        "columns": {
            "stock_id", "market", "listing_date", "delisting_date", "industry"
        },
        "dates": ["listing_date", "delisting_date"],
    },
    "daily_prices.csv": {
        "columns": {
            "date", "stock_id", "close", "adjusted_close", "volume",
            "turnover", "trading_status",
        },
        "dates": ["date"],
    },
    "corporate_actions.csv": {
        "columns": {
            "stock_id", "ex_date", "action_type", "cash_dividend",
            "stock_dividend", "split_ratio",
        },
        "optional_columns": {"delisting_payment"},
        "dates": ["ex_date"],
    },
    "monthly_fundamentals.csv": {
        "columns": {
            "stock_id", "fiscal_period", "announcement_date", "market_cap",
            "book_equity", "total_assets", "net_income",
        },
        "dates": ["fiscal_period", "announcement_date"],
    },
    "market_returns.csv": {
        "columns": {"date", "market_total_return", "market_index"},
        "dates": ["date"],
    },
    "risk_free_rates.csv": {
        "columns": {"date", "annual_rate", "monthly_rf", "source"},
        "dates": ["date"],
    },
}


def _read_table(directory: Path, filename: str) -> pd.DataFrame:
    path = directory / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required source table not found: {path}")
    frame = pd.read_csv(path, dtype={"stock_id": "string"})
    schema = TABLE_SCHEMAS[filename]
    missing = schema["columns"] - set(frame.columns)
    if missing:
        raise ValueError(f"{filename} is missing columns: {sorted(missing)}")
    for column in schema["dates"]:
        frame[column] = pd.to_datetime(frame[column], errors="coerce")
    if "stock_id" in frame:
        frame["stock_id"] = frame["stock_id"].str.strip()
    return frame


def _duplicate_count(frame: pd.DataFrame, keys: list[str]) -> int:
    return int(frame.duplicated(keys, keep=False).sum())


def audit_research_database(
    data_dir: str | Path,
    output_dir: str | Path,
    start_date: str = "2014-01-01",
    end_date: str = "2026-11-30",
    extreme_return_threshold: float = 0.50,
) -> dict[str, pd.DataFrame | bool]:
    """Write audit reports without deleting or imputing source observations."""
    data_path = Path(data_dir)
    report_path = Path(output_dir)
    report_path.mkdir(parents=True, exist_ok=True)
    tables = {
        name.removesuffix(".csv"): _read_table(data_path, name)
        for name in TABLE_SCHEMAS
    }
    master = tables["stock_master"]
    prices = tables["daily_prices"]
    actions = tables["corporate_actions"]
    fundamentals = tables["monthly_fundamentals"]
    market = tables["market_returns"]
    risk_free = tables["risk_free_rates"]
    risk_free["month"] = risk_free["date"].dt.to_period("M")
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    checks: list[dict] = []

    def record(name: str, status: str, count: int, detail: str) -> None:
        checks.append({
            "check": name, "status": status, "issue_count": int(count),
            "detail": detail,
        })

    duplicate_specs = {
        "stock_master": (master, ["stock_id"]),
        "daily_prices": (prices, ["date", "stock_id"]),
        "corporate_actions": (actions, ["stock_id", "ex_date", "action_type"]),
        "monthly_fundamentals": (
            fundamentals, ["stock_id", "fiscal_period", "announcement_date"]
        ),
        "market_returns": (market, ["date"]),
        "risk_free_rates": (risk_free, ["month"]),
    }
    for name, (frame, keys) in duplicate_specs.items():
        count = _duplicate_count(frame, keys)
        record(
            f"{name}_duplicates",
            "FAIL" if count else "PASS",
            count,
            f"Duplicate key: {', '.join(keys)}.",
        )

    invalid_master = (
        master["stock_id"].isna()
        | master["stock_id"].eq("")
        | master["market"].isna()
        | master["listing_date"].isna()
        | (
            master["delisting_date"].notna()
            & (master["delisting_date"] < master["listing_date"])
        )
    )
    record(
        "stock_master_dates_and_ids",
        "FAIL" if invalid_master.any() else "PASS",
        int(invalid_master.sum()),
        "Listing date is required; delisting date cannot precede listing.",
    )

    market["market_total_return"] = pd.to_numeric(
        market["market_total_return"], errors="coerce"
    )
    market["market_index"] = pd.to_numeric(market["market_index"], errors="coerce")
    bad_market = (
        market["date"].isna()
        | market["market_total_return"].isna()
        | market["market_index"].isna()
        | (market["market_index"] <= 0)
        | (market["market_total_return"].abs() > 1)
    )
    record(
        "market_returns_values",
        "FAIL" if bad_market.any() else "PASS",
        int(bad_market.sum()),
        "Requires dated total-return decimals and a positive index level.",
    )
    market_dates = pd.DatetimeIndex(market["date"].dropna().drop_duplicates()).sort_values()
    date_range_ok = (
        not market_dates.empty
        and market_dates.min().to_period("M") <= start.to_period("M")
        and market_dates.max().to_period("M") >= end.to_period("M")
    )
    record(
        "market_date_range",
        "PASS" if date_range_ok else "FAIL",
        0 if date_range_ok else 1,
        f"Requested {start.date()} through {end.date()}; "
        f"observed {market_dates.min() if len(market_dates) else 'none'} through "
        f"{market_dates.max() if len(market_dates) else 'none'}.",
    )

    for column in ["close", "adjusted_close", "volume", "turnover"]:
        prices[column] = pd.to_numeric(prices[column], errors="coerce")
    bad_prices = (
        prices["date"].isna()
        | prices["stock_id"].isna()
        | prices["stock_id"].eq("")
        | prices["close"].isna()
        | prices["adjusted_close"].isna()
        | prices["volume"].isna()
        | prices["turnover"].isna()
        | (prices["close"] <= 0)
        | (prices["adjusted_close"] <= 0)
        | (prices["volume"] < 0)
        | (prices["turnover"] < 0)
        | prices["trading_status"].isna()
    )
    record(
        "daily_price_values",
        "FAIL" if bad_prices.any() else "PASS",
        int(bad_prices.sum()),
        "Invalid/missing values are reported; no prices are imputed.",
    )

    known_ids = set(master["stock_id"].dropna())
    unknown_price_ids = int((~prices["stock_id"].isin(known_ids)).sum())
    record(
        "daily_prices_stock_master_match",
        "FAIL" if unknown_price_ids else "PASS",
        unknown_price_ids,
        "Every daily price security must exist in stock_master.",
    )
    outside_calendar = int((~prices["date"].isin(set(market_dates))).sum())
    record(
        "daily_prices_market_calendar",
        "FAIL" if outside_calendar else "PASS",
        outside_calendar,
        "Price dates absent from the supplied official market calendar.",
    )

    master_dates = master.set_index("stock_id")[["listing_date", "delisting_date"]]
    price_period = prices[["stock_id", "date"]].join(
        master_dates, on="stock_id", how="left"
    )
    outside_listing = (
        (price_period["date"] < price_period["listing_date"])
        | (
            price_period["delisting_date"].notna()
            & (price_period["date"] > price_period["delisting_date"])
        )
    )
    outside_listing_count = int(outside_listing.fillna(True).sum())
    record(
        "prices_within_listing_period",
        "FAIL" if outside_listing_count else "PASS",
        outside_listing_count,
        "Daily prices must fall between listing and delisting dates.",
    )

    trading_dates = set(market_dates)
    coverage_rows = []
    for row in master.itertuples(index=False):
        if pd.isna(row.listing_date) or not row.stock_id:
            continue
        active_end = min(
            end,
            row.delisting_date if pd.notna(row.delisting_date) else end,
        )
        active_dates = market_dates[
            (market_dates >= max(start, row.listing_date))
            & (market_dates <= active_end)
        ]
        observed = set(
            prices.loc[prices["stock_id"] == row.stock_id, "date"].dropna()
        ) & trading_dates
        missing_dates = active_dates.difference(pd.DatetimeIndex(observed))
        expected = len(active_dates)
        coverage_rows.append({
            "stock_id": row.stock_id,
            "market": row.market,
            "listing_date": row.listing_date,
            "delisting_date": row.delisting_date,
            "expected_market_sessions": expected,
            "observed_price_rows": expected - len(missing_dates),
            "missing_market_sessions": len(missing_dates),
            "coverage": (expected - len(missing_dates)) / expected
            if expected else np.nan,
        })
    coverage = pd.DataFrame(coverage_rows)
    missing_session_count = (
        int(coverage["missing_market_sessions"].sum()) if not coverage.empty else 0
    )
    record(
        "active_security_daily_coverage",
        "WARN" if missing_session_count else "PASS",
        missing_session_count,
        "Gaps are not classified as suspensions; resolve against trading_status "
        "and source records.",
    )

    zero_volume = prices["volume"].eq(0)
    record(
        "zero_volume_observations",
        "WARN" if zero_volume.any() else "PASS",
        int(zero_volume.sum()),
        "Zero-volume observations are flagged, never treated as proof of resilience.",
    )

    price_check = prices.loc[
        prices["date"].isin(trading_dates), ["date", "stock_id", "adjusted_close"]
    ].sort_values(["stock_id", "date"]).copy()
    date_number = {date: position for position, date in enumerate(market_dates)}
    price_check["session_number"] = price_check["date"].map(date_number)
    price_check["prior_date"] = price_check.groupby("stock_id")["date"].shift()
    price_check["prior_price"] = price_check.groupby("stock_id")[
        "adjusted_close"
    ].shift()
    price_check["prior_session_number"] = price_check["prior_date"].map(date_number)
    consecutive = (
        price_check["session_number"] - price_check["prior_session_number"] == 1
    )
    price_check["return"] = (
        price_check["adjusted_close"] / price_check["prior_price"] - 1
    ).where(consecutive)
    extreme = price_check.loc[
        price_check["return"].abs() > extreme_return_threshold,
        ["date", "stock_id", "return"],
    ].copy()
    record(
        "extreme_adjusted_returns",
        "WARN" if not extreme.empty else "PASS",
        len(extreme),
        f"Absolute daily adjusted returns above {extreme_return_threshold:.0%}; "
        "investigate, do not delete automatically.",
    )

    action_unknown_ids = int((~actions["stock_id"].isin(known_ids)).sum())
    action_bad_dates = int(
        (actions["ex_date"].isna() | ~actions["ex_date"].isin(trading_dates)).sum()
    )
    record(
        "corporate_action_references",
        "WARN" if action_unknown_ids or action_bad_dates else "PASS",
        action_unknown_ids + action_bad_dates,
        "Review actions with unknown securities or ex-dates outside the market calendar.",
    )
    action_numeric_issues = 0
    if "delisting_payment" not in actions:
        actions["delisting_payment"] = np.nan
    for column in [
        "cash_dividend", "stock_dividend", "split_ratio", "delisting_payment"
    ]:
        original = actions[column]
        actions[column] = pd.to_numeric(original, errors="coerce")
        action_numeric_issues += int((original.notna() & actions[column].isna()).sum())
    invalid_split = actions["split_ratio"].notna() & (actions["split_ratio"] <= 0)
    record(
        "corporate_action_values",
        "WARN" if action_numeric_issues or invalid_split.any() else "PASS",
        action_numeric_issues + int(invalid_split.sum()),
        "Non-numeric actions or non-positive split ratios need source review.",
    )
    delisted = master.loc[
        master["delisting_date"].between(start, end, inclusive="both"),
        ["stock_id", "delisting_date"],
    ].copy()
    settlement_type = actions["action_type"].astype("string").str.contains(
        "delist|liquid|settle|redemption", case=False, na=False
    )
    settlement_ids = set(
        actions.loc[
            settlement_type | actions["delisting_payment"].notna(), "stock_id"
        ].dropna()
    )
    delisted["has_settlement_record"] = delisted["stock_id"].isin(settlement_ids)
    unverified_delistings = int((~delisted["has_settlement_record"]).sum())
    record(
        "delisted_security_returns",
        "WARN" if unverified_delistings else "PASS",
        unverified_delistings,
        "A settlement record is not proof of a complete delisting return; "
        "manually reconcile every delisted security.",
    )
    actions_review = actions.loc[
        (~actions["stock_id"].isin(known_ids))
        | actions["ex_date"].isna()
        | (~actions["ex_date"].isin(trading_dates))
    ].copy()

    fundamentals["announcement_date"] = pd.to_datetime(
        fundamentals["announcement_date"], errors="coerce"
    )
    announcement_missing = int(fundamentals["announcement_date"].isna().sum())
    record(
        "fundamental_announcement_dates",
        "FAIL" if announcement_missing else "PASS",
        announcement_missing,
        "Every financial observation needs its actual public-availability date.",
    )
    fundamentals_missing = 0
    invalid_fundamental_values = 0
    for column in ["market_cap", "book_equity", "total_assets", "net_income"]:
        original = fundamentals[column]
        fundamentals[column] = pd.to_numeric(original, errors="coerce")
        fundamentals_missing += int(fundamentals[column].isna().sum())
        invalid_fundamental_values += int(
            (original.notna() & fundamentals[column].isna()).sum()
        )
    invalid_fundamental_values += int(
        (
            fundamentals["market_cap"].notna()
            & (fundamentals["market_cap"] <= 0)
        ).sum()
    )
    record(
        "fundamental_values",
        "WARN" if fundamentals_missing or invalid_fundamental_values else "PASS",
        fundamentals_missing + invalid_fundamental_values,
        "Missing financial fields are retained and reported; market cap must be positive.",
    )
    after_sample = int((fundamentals["announcement_date"] > end).sum())
    record(
        "fundamental_publication_after_sample",
        "WARN" if after_sample else "PASS",
        after_sample,
        "Future announcement dates must not enter formation-period characteristics.",
    )

    risk_free["monthly_rf"] = pd.to_numeric(
        risk_free["monthly_rf"], errors="coerce"
    )
    risk_free["annual_rate"] = pd.to_numeric(
        risk_free["annual_rate"], errors="coerce"
    )
    expected_months = pd.period_range(start.to_period("M"), end.to_period("M"), freq="M")
    observed_months = pd.PeriodIndex(risk_free["month"].dropna().unique(), freq="M")
    missing_rf_months = expected_months.difference(observed_months)
    invalid_rf = (
        risk_free["date"].isna()
        | risk_free["monthly_rf"].isna()
        | risk_free["annual_rate"].isna()
        | risk_free["monthly_rf"].abs().gt(1)
        | risk_free["source"].isna()
    )
    rf_issues = len(missing_rf_months) + int(invalid_rf.sum())
    record(
        "risk_free_monthly_coverage",
        "FAIL" if rf_issues else "PASS",
        rf_issues,
        "Requires one sourced decimal monthly rate for every requested month.",
    )

    summary = pd.DataFrame(checks)
    reports = {
        "quality_checks": summary,
        "security_coverage": coverage,
        "extreme_returns": extreme,
        "corporate_actions_review": actions_review,
        "delisted_security_review": delisted,
    }
    for name, frame in reports.items():
        frame.to_csv(report_path / f"{name}.csv", index=False)
    passed = not summary["status"].eq("FAIL").any()
    return {**reports, "passed": passed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Directory with six source CSVs")
    parser.add_argument("--output-dir", default="data_audit")
    parser.add_argument("--start", default="2014-01-01")
    parser.add_argument("--end", default="2026-11-30")
    parser.add_argument("--extreme-return-threshold", type=float, default=0.50)
    args = parser.parse_args()
    result = audit_research_database(
        args.data_dir,
        args.output_dir,
        start_date=args.start,
        end_date=args.end,
        extreme_return_threshold=args.extreme_return_threshold,
    )
    checks = result["quality_checks"]
    print(checks.to_string(index=False))
    print(f"Audit reports saved to {Path(args.output_dir).resolve()}")
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
