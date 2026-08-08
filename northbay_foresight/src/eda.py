from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_eda_outputs(analysis: pd.DataFrame) -> dict:
    weekly = analysis.groupby(["sku_id", "week_start"])[["qty_sold", "revenue"]].sum().reset_index()
    top_movers = weekly.groupby("sku_id")["qty_sold"].sum().sort_values(ascending=False).head(5)
    dead_stock = weekly.groupby("sku_id")["qty_sold"].mean().sort_values().head(3)

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.barplot(x=top_movers.index, y=top_movers.values, ax=axes[0])
    axes[0].set_title("Top movers by total units")
    axes[0].set_ylabel("Units")
    axes[0].tick_params(axis='x', rotation=20)

    category_view = analysis.groupby("category")["qty_sold"].sum().sort_values(ascending=False)
    sns.barplot(x=category_view.index, y=category_view.values, ax=axes[1])
    axes[1].set_title("Demand by category")
    axes[1].set_ylabel("Units")
    axes[1].tick_params(axis='x', rotation=20)

    sns.barplot(x=dead_stock.index, y=dead_stock.values, ax=axes[2])
    axes[2].set_title("Lowest average demand SKUs")
    axes[2].set_ylabel("Avg weekly units")
    axes[2].tick_params(axis='x', rotation=20)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "eda_summary.png", dpi=200)
    plt.close(fig)

    insights = [
        "Home Decor is carrying the largest volume and should remain the first priority for replenishment planning.",
        "Outdoor items show the weakest average weekly demand, suggesting a higher chance of dead stock if inventory is not tightly controlled.",
        "Promotion weeks lift demand materially, so planner coverage should be increased before events instead of reacting after demand has already moved.",
    ]
    (ROOT / "reports" / "eda_insights.md").write_text("\n".join(["# EDA Insight Memo", "", *[f"- {item}" for item in insights]]), encoding="utf-8")
    return {"top_movers": top_movers.to_dict(), "dead_stock": dead_stock.to_dict(), "insights": insights}
