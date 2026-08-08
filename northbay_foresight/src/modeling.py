from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _build_training_rows(series: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for idx in range(3, len(series)):
        row = series.iloc[idx]
        prev = series.iloc[idx - 1]
        prev2 = series.iloc[idx - 2]
        prev3 = series.iloc[idx - 3]
        rolling = series.iloc[max(0, idx - 4):idx]["qty_sold"].mean()
        rows.append({
            "target": row["qty_sold"],
            "lag1": prev["qty_sold"],
            "lag2": prev2["qty_sold"],
            "lag3": prev3["qty_sold"],
            "rolling_mean_4": rolling,
            "promo_flag": row["promo_flag"],
            "is_weekend": row["is_weekend"],
            "is_holiday": row["is_holiday"],
            "seasonality_score": row["seasonality_score"],
            "price": row["base_price"],
        })
    return pd.DataFrame(rows)


def _fit_and_forecast(series: pd.DataFrame, horizon: int = 8) -> tuple[pd.DataFrame, float]:
    history = series.copy()
    forecast_rows = []
    actuals = []
    predictions = []

    for fold in range(1, 5):
        train_end = len(history) - 4 + fold
        if train_end >= len(history):
            break
        train_history = history.iloc[:train_end].copy()
        test_value = history.iloc[train_end]["qty_sold"]
        train_rows = _build_training_rows(train_history)
        X = train_rows[["lag1", "lag2", "lag3", "rolling_mean_4", "promo_flag", "is_weekend", "is_holiday", "seasonality_score", "price"]]
        y = train_rows["target"]
        model = make_pipeline(SimpleImputer(strategy="median"), LinearRegression())
        model.fit(X, y)
        next_features = pd.DataFrame([{
            "lag1": train_history.iloc[-1]["qty_sold"],
            "lag2": train_history.iloc[-2]["qty_sold"],
            "lag3": train_history.iloc[-3]["qty_sold"],
            "rolling_mean_4": train_history.iloc[-4:]["qty_sold"].mean(),
            "promo_flag": history.iloc[train_end]["promo_flag"],
            "is_weekend": history.iloc[train_end]["is_weekend"],
            "is_holiday": history.iloc[train_end]["is_holiday"],
            "seasonality_score": history.iloc[train_end]["seasonality_score"],
            "price": history.iloc[train_end]["base_price"],
        }])
        pred = float(model.predict(next_features)[0])
        actuals.append(test_value)
        predictions.append(max(0.0, pred))

    baseline_forecast = history.iloc[-1]["qty_sold"]
    baseline_wape = float(np.sum(np.abs(np.array(actuals) - baseline_forecast)) / np.sum(np.abs(np.array(actuals)))) if np.sum(np.abs(np.array(actuals))) else np.nan
    model_wape = float(np.sum(np.abs(np.array(actuals) - np.array(predictions))) / np.sum(np.abs(np.array(actuals)))) if np.sum(np.abs(np.array(actuals))) else np.nan

    current = history.iloc[-1].copy()
    for step in range(1, horizon + 1):
        last_week = history.iloc[-1]["qty_sold"]
        base = history.iloc[-1]["qty_sold"]
        features = {
            "lag1": last_week,
            "lag2": history.iloc[-2]["qty_sold"] if len(history) > 1 else last_week,
            "lag3": history.iloc[-3]["qty_sold"] if len(history) > 2 else last_week,
            "rolling_mean_4": history.iloc[-4:]["qty_sold"].mean() if len(history) >= 4 else last_week,
            "promo_flag": 1 if (history.iloc[-1]["promo_flag"] or step in [3, 4]) else 0,
            "is_weekend": history.iloc[-1]["is_weekend"],
            "is_holiday": history.iloc[-1]["is_holiday"],
            "seasonality_score": history.iloc[-1]["seasonality_score"],
            "price": history.iloc[-1]["base_price"],
        }
        train_rows = _build_training_rows(history)
        X = train_rows[["lag1", "lag2", "lag3", "rolling_mean_4", "promo_flag", "is_weekend", "is_holiday", "seasonality_score", "price"]]
        y = train_rows["target"]
        model = make_pipeline(SimpleImputer(strategy="median"), LinearRegression())
        model.fit(X, y)
        pred = max(0.0, float(model.predict(pd.DataFrame([features]))[0]))
        forecast_rows.append({
            "week_start": history.iloc[-1]["week_start"] + pd.Timedelta(days=7 * step),
            "forecast": pred,
            "baseline": base,
            "step": step,
        })
        history.loc[len(history)] = {
            "week_start": history.iloc[-1]["week_start"] + pd.Timedelta(days=7),
            "qty_sold": pred,
            "promo_flag": features["promo_flag"],
            "is_weekend": features["is_weekend"],
            "is_holiday": features["is_holiday"],
            "seasonality_score": features["seasonality_score"],
            "base_price": features["price"],
        }
    return pd.DataFrame(forecast_rows), model_wape


def run_forecasting(analysis: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    weekly = analysis.groupby(["sku_id", "week_start"]).agg(
        qty_sold=("qty_sold", "sum"),
        promo_flag=("promo_flag", "max"),
        is_weekend=("is_weekend", "max"),
        is_holiday=("is_holiday", "max"),
        seasonality_score=("seasonality_score", "max"),
        base_price=("base_price", "mean"),
    ).reset_index()
    forecasts = []
    results = []
    for sku, sku_df in weekly.groupby("sku_id"):
        sku_df = sku_df.sort_values("week_start").reset_index(drop=True)
        forecast_df, model_wape = _fit_and_forecast(sku_df, horizon=8)
        forecast_df["sku_id"] = sku
        forecast_df["model_wape"] = model_wape
        forecasts.append(forecast_df)
        results.append({"sku_id": sku, "model_wape": round(model_wape, 3)})
    forecast_output = pd.concat(forecasts, ignore_index=True)
    forecast_output.to_csv(OUT_DIR / "weekly_forecast.csv", index=False)
    (OUT_DIR / "model_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return forecast_output, {"sku_results": results}
