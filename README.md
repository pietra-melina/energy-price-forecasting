# ⚡ Energy Price Forecasting

> Real-time European electricity price forecasting using live data from the **ENTSO-E Transparency Platform**.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-ff4b4b?logo=streamlit)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Overview

This project fetches hourly electricity market data (day-ahead prices, load, and generation mix) from the ENTSO-E Transparency Platform and provides:

- **Data pipeline** — automated download, caching, validation, and feature engineering
- **Interactive dashboard** — built with Streamlit + Plotly (5 pages)
- **REST API** — FastAPI with forecasting endpoints
- **Forecasting models** — Seasonal Naive baseline, with hooks for XGBoost, SARIMA, and Prophet

Supports **8 European countries** and multi-year historical data (2015–present).

---

## Dashboard Preview

| Page | Description |
|------|-------------|
| 🏠 Overview | Price history, renewable correlation, key metrics |
| 📊 EDA | Distribution, hourly/monthly profiles, box plots by year |
| 🤖 Models | Seasonal Naive evaluation with MAE/RMSE |
| 🔮 Forecasts | Interactive forecast chart with uncertainty band |
| 🗄️ Data & Quality | Completeness report, dataset explorer |

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/pietra-melina/energy-price-forecasting.git
cd energy-price-forecasting

make install       # creates .venv and installs all dependencies
make setup-env     # creates .env from .env.example
```

### 2. Configure API token

Register at [transparency.entsoe.eu](https://transparency.entsoe.eu/), generate a token under **My Account Settings → Web API Security Token**, then add it to `.env`:

```
ENTSOE_API_TOKEN=xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
```

### 3. Fetch data & run

```bash
make fetch-data        # download PT 2021–2024 (default)
make dashboard         # open Streamlit at localhost:8501
make api               # open FastAPI at localhost:8000
```

---

## Usage

```bash
# Fetch a specific country and date range
make fetch-data COUNTRY=DE START=2019 END=2024

# Validate data quality
make validate-data

# Full pipeline (fetch + validate + feature engineering)
make pipeline

# Run tests
make test

# Update with current year data
make update-data
```

**Available countries:** `PT` `ES` `DE` `FR` `IT` `NL` `BE` `PL`

---

## Project Structure

```
energy-price-forecasting/
├── data/
│   ├── raw/                      # raw endpoint data per year
│   ├── processed/                # processed datasets (Parquet)
│   └── cache/                    # API response cache
├── src/
│   ├── ingestion/
│   │   ├── entsoe_client.py      # API wrapper with retry + cache
│   │   ├── data_fetcher.py       # annual chunk orchestrator
│   │   └── data_validator.py     # completeness, outliers, gaps
│   ├── features.py               # feature engineering
│   ├── models/                   # SARIMA, Prophet, XGBoost, RF
│   └── utils.py
├── notebooks/
│   ├── 00_data_ingestion.ipynb   # setup, download, validation
│   ├── 01_eda.ipynb              # exploratory data analysis
│   └── 02_modeling.ipynb         # model training & comparison
├── api/main.py                   # FastAPI app
├── dashboard/app.py              # Streamlit app (5 pages)
├── scripts/fetch_all_data.py     # CLI for data download
├── tests/                        # pytest test suite
├── Makefile                      # all commands
└── requirements.txt
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/data/status` | Dataset metadata & quality |
| GET | `/prices/history` | Price history |
| GET | `/prices/stats` | Descriptive statistics |
| GET | `/generation/mix` | Energy generation mix |
| GET | `/forecast/naive` | Seasonal naive forecast |

Interactive docs available at `localhost:8000/docs`.

---

## Data Notes

### Negative prices
Negative prices are **legitimate market events** — they occur when excess renewable generation forces producers to pay to dispatch energy. They are flagged (`is_negative_price`) but **never removed** from the dataset. Most common in Germany and the Netherlands.

### 2021–2022 energy crisis
The European gas crisis caused record prices (some countries exceeded 600 EUR/MWh in August 2022). This creates structural non-stationarity — take care when training models across this period.

### Timezones
All data is stored in **UTC**. The day-ahead market operates in CET/CEST, but the ENTSO-E API returns UTC. Adjust when analysing hourly patterns locally.

### Missing data handling

| Gap size | Strategy |
|----------|----------|
| < 3h | Linear interpolation |
| 3h – 24h | Seasonal naive (same hour, previous day) |
| > 24h | Kept as NaN, documented in quality report |

---

## Requirements

- Python 3.11+
- ENTSO-E API token (free registration)
- ~500 MB disk space per country per 4 years

---

## Data Source

```
ENTSO-E Transparency Platform
https://transparency.entsoe.eu/
```

---

## License

MIT
