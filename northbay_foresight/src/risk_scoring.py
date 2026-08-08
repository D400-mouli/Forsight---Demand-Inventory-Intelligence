from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def score_risks(forecast_df: pd.DataFrame, analysis: pd.DataFrame) -> pd.DataFrame:
    latest_inventory = analysis.groupby(["sku_id", "date"])[["on_hand", "open_po", "reorder_point", "safety_stock", "unit_cost"]].last().reset_index()
    latest_inventory = latest_inventory.sort_values(["sku_id", "date"]).groupby("sku_id").tail(1).reset_index(drop=True)
    latest_inventory["unit_cost"] = latest_inventory.get("unit_cost", 0).fillna(0)
    forecast_summary = forecast_df.groupby("sku_id")["forecast"].sum().reset_index().rename(columns={"forecast": "forecast_8w"})
    risk_df = forecast_summary.merge(latest_inventory[["sku_id", "on_hand", "open_po", "reorder_point", "safety_stock", "unit_cost"]], on="sku_id", how="left")
    risk_df["projected_end_stock"] = risk_df["on_hand"] + risk_df["open_po"] - risk_df["forecast_8w"]
    risk_df["risk_flag"] = "Healthy"
    risk_df.loc[risk_df["projected_end_stock"] <= 0, "risk_flag"] = "Stockout"
    risk_df.loc[(risk_df["projected_end_stock"] > 0) & (risk_df["projected_end_stock"] <= risk_df["reorder_point"]), "risk_flag"] = "Watch"
    risk_df.loc[(risk_df["projected_end_stock"] > risk_df["reorder_point"]) & (risk_df["projected_end_stock"] <= 2 * risk_df["reorder_point"]), "risk_flag"] = "Healthy"
    risk_df.loc[risk_df["projected_end_stock"] > 2 * risk_df["reorder_point"], "risk_flag"] = "Overstock"
    risk_df["action"] = risk_df["risk_flag"].map({
        "Stockout": "Reorder",
        "Watch": "Watch",
        "Healthy": "Healthy",
        "Overstock": "Markdown",
    })
    risk_df["value_at_stake"] = (risk_df["forecast_8w"] * risk_df["unit_cost"]).round(2)
    risk_df = risk_df[["sku_id", "forecast_8w", "projected_end_stock", "risk_flag", "action", "value_at_stake", "on_hand", "open_po", "reorder_point", "safety_stock"]]
    risk_df.to_csv(OUT_DIR / "risk_scores.csv", index=False)
    return risk_df
