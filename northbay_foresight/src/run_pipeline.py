from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import build_analysis_ready_dataset
from src.eda import build_eda_outputs
from src.modeling import run_forecasting
from src.risk_scoring import score_risks

OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    analysis = build_analysis_ready_dataset()
    build_eda_outputs(analysis)
    forecast_df, model_summary = run_forecasting(analysis)
    risk_df = score_risks(forecast_df, analysis)
    summary = pd.DataFrame({
        "sku_id": risk_df["sku_id"],
        "action": risk_df["action"],
        "value_at_stake": risk_df["value_at_stake"],
        "risk_flag": risk_df["risk_flag"],
    }).sort_values(["value_at_stake", "risk_flag"], ascending=[False, True])
    summary.to_csv(OUT_DIR / "priority_actions.csv", index=False)
    (ROOT / "reports" / "executive_readout.md").write_text(
        "# Executive Readout\n\n"
        "- Lead with value at stake and recommended action.\n"
        "- The forecasting model uses a transparent weekly regression approach with a seasonal-naive baseline.\n"
        "- Accuracy is acceptable for planning but should be refreshed weekly as new sales data arrives.\n",
        encoding="utf-8",
    )
    print("Pipeline complete. Outputs written to", OUT_DIR)


if __name__ == "__main__":
    main()
