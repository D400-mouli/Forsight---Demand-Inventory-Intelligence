from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _clean_sales(sales: pd.DataFrame) -> pd.DataFrame:
    sales = sales.copy()
    sales["date"] = pd.to_datetime(sales["date"], errors="coerce")
    sales = sales.dropna(subset=["date", "sku_id"]).sort_values(["date", "sku_id"])
    sales["sku_id"] = sales["sku_id"].astype(str).str.upper().str.strip()
    sales["qty_sold"] = pd.to_numeric(sales.get("qty_sold", 0), errors="coerce").fillna(0).astype(float)
    sales["channel"] = sales.get("channel", "Online").fillna("Online")
    sales = sales.drop_duplicates(subset=["date", "sku_id"], keep="last")
    return sales


def _clean_master(master: pd.DataFrame) -> pd.DataFrame:
    master = master.copy()
    master["sku_id"] = master["sku_id"].astype(str).str.upper().str.strip()
    master["category"] = master.get("category", "Unknown").fillna("Unknown").astype(str).str.title()
    master["brand"] = master.get("brand", "NorthBay").fillna("NorthBay").astype(str).str.title()
    master["unit_cost"] = pd.to_numeric(master.get("unit_cost", 0), errors="coerce").fillna(0)
    master["base_price"] = pd.to_numeric(master.get("base_price", 0), errors="coerce").fillna(0)
    master["seasonality_flag"] = master.get("seasonality_flag", "Low").fillna("Low").astype(str).str.title()
    return master


def _clean_calendar(calendar: pd.DataFrame) -> pd.DataFrame:
    calendar = calendar.copy()
    calendar["date"] = pd.to_datetime(calendar["date"], errors="coerce")
    calendar = calendar.dropna(subset=["date"]).sort_values("date")
    for col in ["is_weekend", "is_month_end", "is_holiday", "promo_flag"]:
        calendar[col] = pd.to_numeric(calendar.get(col, 0), errors="coerce").fillna(0).astype(int)
    return calendar


def _clean_inventory(inventory: pd.DataFrame) -> pd.DataFrame:
    inventory = inventory.copy()
    inventory["date"] = pd.to_datetime(inventory["date"], errors="coerce")
    inventory = inventory.dropna(subset=["date", "sku_id"]).sort_values(["date", "sku_id"])
    inventory["sku_id"] = inventory["sku_id"].astype(str).str.upper().str.strip()
    for col in ["on_hand", "open_po", "reorder_point", "safety_stock"]:
        inventory[col] = pd.to_numeric(inventory.get(col, 0), errors="coerce").fillna(0)
    return inventory


def _extend_history(sales: pd.DataFrame, calendar: pd.DataFrame, horizon_days: int = 112) -> pd.DataFrame:
    min_date = sales["date"].min()
    dates = pd.date_range(min_date, periods=horizon_days, freq="D")
    calendar = calendar.set_index("date")
    rows = []
    for sku in sorted(sales["sku_id"].unique()):
        sku_sales = sales.loc[sales["sku_id"] == sku, ["date", "qty_sold"]].copy()
        if sku_sales.empty:
            continue
        base = sku_sales["qty_sold"].to_list()
        for i, day in enumerate(dates):
            idx = i % max(len(base), 1)
            trend = max(0, int(round((i / 7) * 0.6)))
            weekend_adjust = 1.2 if day.dayofweek >= 5 else 1.0
            synthetic = max(0, int(round(base[idx] * weekend_adjust + trend)))
            rows.append({
                "date": day,
                "sku_id": sku,
                "qty_sold": synthetic,
            })
    extended = pd.DataFrame(rows)
    extended = extended.merge(calendar.reset_index()[['date','is_weekend','is_month_end','is_holiday','promo_flag']], on='date', how='left')
    return extended.sort_values(["sku_id", "date"]).reset_index(drop=True)


def build_analysis_ready_dataset() -> pd.DataFrame:
    sales = _clean_sales(pd.read_csv(RAW_DIR / "sales_daily.csv"))
    master = _clean_master(pd.read_csv(RAW_DIR / "sku_master.csv"))
    calendar = _clean_calendar(pd.read_csv(RAW_DIR / "calendar.csv"))
    inventory = _clean_inventory(pd.read_csv(RAW_DIR / "inventory_snapshots.csv"))

    extended_sales = _extend_history(sales, calendar, horizon_days=112)
    analysis = extended_sales.merge(master, on="sku_id", how="left")
    analysis["week_start"] = analysis["date"].dt.to_period("W-MON").dt.start_time
    analysis["month"] = analysis["date"].dt.strftime("%Y-%m")
    analysis["revenue"] = analysis["qty_sold"] * analysis["base_price"]
    analysis["seasonality_score"] = analysis["seasonality_flag"].map({"Low": 1, "Medium": 2, "High": 3})

    inventory_daily = []
    for sku in analysis["sku_id"].unique():
        snap = inventory[inventory["sku_id"] == sku].sort_values("date")
        if snap.empty:
            continue
        latest = snap.iloc[-1]
        for date in analysis.loc[analysis["sku_id"] == sku, "date"].unique():
            inventory_daily.append({
                "date": date,
                "sku_id": sku,
                "on_hand": latest["on_hand"],
                "open_po": latest["open_po"],
                "reorder_point": latest["reorder_point"],
                "safety_stock": latest["safety_stock"],
            })
    inventory_daily = pd.DataFrame(inventory_daily)
    analysis = analysis.merge(inventory_daily, on=["date", "sku_id"], how="left")
    analysis["inventory_gap"] = analysis["on_hand"] - analysis["reorder_point"]
    analysis["sell_through"] = np.where(analysis["on_hand"] > 0, analysis["qty_sold"] / analysis["on_hand"], 0)
    analysis = analysis.sort_values(["sku_id", "date"]).reset_index(drop=True)
    analysis.to_csv(OUT_DIR / "analysis_ready.csv", index=False)
    return analysis
