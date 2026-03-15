"""
API FastAPI para previsão de preços de energia.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Energy Price Forecasting API",
    description="Previsão de preços do mercado day-ahead com dados reais ENTSO-E",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MERGED_PATH = Path("data/processed/merged_dataset.parquet")
QUALITY_REPORT_PATH = Path("data/processed/data_quality_report.json")


def load_df() -> pd.DataFrame:
    if not MERGED_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Dados não disponíveis. Execute: make fetch-data",
        )
    df = pd.read_parquet(MERGED_PATH)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df


# ------------------------------------------------------------------
# Models
# ------------------------------------------------------------------

class PricePrediction(BaseModel):
    timestamp: str
    predicted_price_eur_mwh: float
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None


class DataStatus(BaseModel):
    last_updated: str
    country: str
    total_records: int
    date_range: dict
    data_quality: dict
    source: str


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------

@app.get("/", tags=["health"])
def root():
    return {"status": "ok", "service": "Energy Price Forecasting API v2.0"}


@app.get("/health", tags=["health"])
def health():
    data_available = MERGED_PATH.exists()
    return {
        "status": "healthy" if data_available else "degraded",
        "data_available": data_available,
    }


@app.get("/data/status", response_model=DataStatus, tags=["data"])
def data_status():
    """
    Retorna metadados e métricas de qualidade do dataset carregado.
    """
    df = load_df()

    # Quality report
    quality = {}
    if QUALITY_REPORT_PATH.exists():
        with open(QUALITY_REPORT_PATH) as f:
            report = json.load(f)
        quality = {
            "completeness_pct": report.get("completeness", {}).get("overall_completeness_pct", 0),
            "negative_price_events": report.get("outliers", {}).get("negative_price_events", 0),
            "spike_events": report.get("outliers", {}).get("spike_events", 0),
        }
    elif "price_eur_mwh" in df.columns:
        prices = df["price_eur_mwh"]
        quality = {
            "completeness_pct": round(prices.notna().mean() * 100, 1),
            "negative_price_events": int((prices < 0).sum()),
            "spike_events": int((prices > 500).sum()),
        }

    return DataStatus(
        last_updated=df.index.max().isoformat(),
        country="PT",
        total_records=len(df),
        date_range={
            "start": df.index.min().isoformat(),
            "end": df.index.max().isoformat(),
        },
        data_quality=quality,
        source="ENTSO-E Transparency Platform",
    )


@app.get("/prices/history", tags=["prices"])
def prices_history(
    start: str = Query(None, description="ISO date YYYY-MM-DD"),
    end: str = Query(None, description="ISO date YYYY-MM-DD"),
    resample: str = Query("1h", description="Frequência: 1h, 1D, 1W"),
):
    """
    Retorna histórico de preços day-ahead.
    """
    df = load_df()

    if "price_eur_mwh" not in df.columns:
        raise HTTPException(status_code=404, detail="Coluna price_eur_mwh não encontrada")

    series = df["price_eur_mwh"]

    if start:
        series = series.loc[start:]
    if end:
        series = series.loc[:end]

    if resample != "1h":
        series = series.resample(resample).mean()

    return {
        "timestamps": [t.isoformat() for t in series.index],
        "prices": series.round(2).tolist(),
        "unit": "EUR/MWh",
        "count": len(series),
    }


@app.get("/prices/stats", tags=["prices"])
def price_stats(
    year: Optional[int] = Query(None, description="Filtrar por ano"),
):
    """
    Estatísticas descritivas dos preços.
    """
    df = load_df()

    if "price_eur_mwh" not in df.columns:
        raise HTTPException(status_code=404, detail="Dados de preço não disponíveis")

    prices = df["price_eur_mwh"]
    if year:
        prices = prices[prices.index.year == year]

    return {
        "min": round(float(prices.min()), 2),
        "max": round(float(prices.max()), 2),
        "mean": round(float(prices.mean()), 2),
        "median": round(float(prices.median()), 2),
        "std": round(float(prices.std()), 2),
        "pct_negative": round(float((prices < 0).mean() * 100), 2),
        "pct_above_500": round(float((prices > 500).mean() * 100), 2),
        "count": len(prices),
        "year": year or "all",
    }


@app.get("/generation/mix", tags=["generation"])
def generation_mix(
    start: str = Query(None),
    end: str = Query(None),
    resample: str = Query("1D"),
):
    """
    Mix de geração energética (solar, wind, gas, nuclear, etc.)
    """
    df = load_df()
    gen_cols = [c for c in df.columns if c.startswith("gen_")]

    if not gen_cols:
        raise HTTPException(status_code=404, detail="Dados de geração não disponíveis")

    subset = df[gen_cols]
    if start:
        subset = subset.loc[start:]
    if end:
        subset = subset.loc[:end]

    resampled = subset.resample(resample).mean()

    return {
        "timestamps": [t.isoformat() for t in resampled.index],
        "sources": {col: resampled[col].round(1).tolist() for col in gen_cols},
        "unit": "MW",
        "count": len(resampled),
    }


@app.get("/forecast/naive", tags=["forecast"])
def naive_forecast(
    hours_ahead: int = Query(24, ge=1, le=168, description="Horizonte em horas (1–168)"),
):
    """
    Previsão ingénua: repete padrão da semana anterior (seasonal naive 168h).
    Ponto de partida para comparação com modelos avançados.
    """
    df = load_df()

    if "price_eur_mwh" not in df.columns:
        raise HTTPException(status_code=404, detail="Dados de preço não disponíveis")

    last_week = df["price_eur_mwh"].iloc[-168:]
    forecast_values = last_week.values[:hours_ahead]

    last_ts = df.index[-1]
    forecast_index = pd.date_range(
        start=last_ts + pd.Timedelta(hours=1),
        periods=hours_ahead,
        freq="1h",
        tz="UTC",
    )

    return {
        "model": "seasonal_naive_168h",
        "forecasts": [
            {"timestamp": ts.isoformat(), "predicted_price_eur_mwh": round(float(v), 2)}
            for ts, v in zip(forecast_index, forecast_values)
        ],
        "horizon_hours": hours_ahead,
        "unit": "EUR/MWh",
    }
