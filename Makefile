.PHONY: help install setup-env fetch-data update-data validate-data pipeline \
        api dashboard test lint clean

# Default country and years (override on CLI: make fetch-data COUNTRY=DE START=2019)
COUNTRY ?= PT
START   ?= 2021
END     ?= 2024

PYTHON = .venv/bin/python

help:  ## Mostra esta ajuda
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# ------------------------------------------------------------------
# Setup
# ------------------------------------------------------------------

install:  ## Instala dependências Python
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

setup-env:  ## Cria .env a partir de .env.example
	@if [ ! -f .env ]; then \
		cp .env.example .env; \
		echo ".env criado. Adicione o seu ENTSOE_API_TOKEN."; \
	else \
		echo ".env já existe."; \
	fi

# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------

fetch-data:  ## Download dados históricos da ENTSO-E (ex: make fetch-data COUNTRY=DE START=2019)
	$(PYTHON) scripts/fetch_all_data.py --country $(COUNTRY) --start $(START) --end $(END)

update-data:  ## Fetch apenas o ano corrente (dados recentes)
	$(PYTHON) scripts/fetch_all_data.py --country $(COUNTRY) --start $(shell date +%Y) --end $(shell date +%Y) --no-cache

validate-data:  ## Corre DataValidator e imprime relatório
	$(PYTHON) -c "\
import sys; sys.path.insert(0, '.'); \
from src.utils import load_processed_data; \
from src.ingestion.data_validator import DataValidator; \
import json; \
df = load_processed_data(); \
v = DataValidator(); \
r = v.generate_quality_report(df); \
print(json.dumps(r, indent=2, default=str))"

# ------------------------------------------------------------------
# Pipeline completo
# ------------------------------------------------------------------

pipeline:  ## fetch + validate + feature engineering
	$(MAKE) fetch-data
	$(MAKE) validate-data
	$(PYTHON) -c "\
import sys; sys.path.insert(0, '.'); \
from src.utils import load_processed_data, save_parquet; \
from src.ingestion.data_validator import DataValidator; \
from src.features import build_feature_dataset; \
df = load_processed_data(); \
v = DataValidator(); \
df = v.handle_missing_values(df); \
df = v.detect_outliers(df); \
df_feat = build_feature_dataset(df); \
save_parquet(df_feat, 'data/processed/features_dataset.parquet'); \
print('Pipeline completo!')"

# ------------------------------------------------------------------
# Services
# ------------------------------------------------------------------

api:  ## Inicia a API FastAPI em localhost:8000
	.venv/bin/uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

dashboard:  ## Inicia o dashboard Streamlit em localhost:8501
	.venv/bin/streamlit run dashboard/app.py

# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------

test:  ## Corre todos os testes
	.venv/bin/pytest tests/ -v --tb=short

test-cov:  ## Testes com cobertura
	.venv/bin/pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing

# ------------------------------------------------------------------
# Housekeeping
# ------------------------------------------------------------------

lint:  ## Linting com ruff (instale: pip install ruff)
	.venv/bin/ruff check src/ tests/ scripts/

clean:  ## Remove ficheiros temporários e cache Python
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; \
	find . -name "*.pyc" -delete; \
	find . -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null; \
	echo "Limpo."

clean-cache:  ## Remove apenas a cache da API ENTSO-E
	rm -rf data/cache/*.parquet
	@echo "Cache ENTSO-E removida."
