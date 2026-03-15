"""
Utilitários partilhados entre módulos.
"""

import logging
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def load_env(env_file: str = ".env") -> dict:
    """
    Carrega variáveis de ambiente do ficheiro .env.
    Retorna dicionário com as chaves necessárias.
    """
    load_dotenv(env_file)

    token = os.getenv("ENTSOE_API_TOKEN")
    if not token or token == "your_token_here":
        raise EnvironmentError(
            "ENTSOE_API_TOKEN não está configurado.\n"
            "1. Registe-se em https://transparency.entsoe.eu/\n"
            "2. Gere o token em 'My Account Settings' → 'Web API Security Token'\n"
            "3. Adicione ao ficheiro .env: ENTSOE_API_TOKEN=<seu_token>"
        )

    return {
        "api_token": token,
        "country_code": os.getenv("COUNTRY_CODE", "PT"),
        "start_date": os.getenv("START_DATE", "2021-01-01"),
        "end_date": os.getenv("END_DATE", "2024-12-31"),
    }


def load_processed_data(path: str = "data/processed/merged_dataset.parquet") -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Ficheiro não encontrado: {p}\n"
            "Execute primeiro: make fetch-data"
        )
    df = pd.read_parquet(p)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df


def save_parquet(df: pd.DataFrame, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=True)
    print(f"Guardado: {path} ({len(df):,} linhas)")
