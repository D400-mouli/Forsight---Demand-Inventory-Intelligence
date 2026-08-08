from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"

app = FastAPI(title="NorthBay FORESIGHT Scoring Service", version="1.0")

risk = pd.read_csv(OUT_DIR / "risk_scores.csv")
forecast = pd.read_csv(OUT_DIR / "weekly_forecast.csv")

class SKURequest(BaseModel):
    sku_id: str

class SKUResponse(BaseModel):
    sku_id: str
    forecast_8w: float
    risk_flag: str
    action: str
    value_at_stake: float

@app.get("/")
def health():
    return {"status": "ok", "service": "NorthBay FORESIGHT"}

@app.post("/score", response_model=SKUResponse)
def score_sku(request: SKURequest):
    match = risk[risk["sku_id"] == request.sku_id.upper()]
    if match.empty:
        raise HTTPException(status_code=404, detail="SKU not found")
    row = match.iloc[0]
    return SKUResponse(
        sku_id=row["sku_id"],
        forecast_8w=float(row["forecast_8w"]),
        risk_flag=str(row["risk_flag"]),
        action=str(row["action"]),
        value_at_stake=float(row["value_at_stake"]),
    )
