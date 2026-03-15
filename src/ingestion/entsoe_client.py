"""
ENTSO-E Transparency Platform API wrapper.
Documentação: https://transparency.entsoe.eu/content/static_content/Static%20content/web%20api/Guide.html
"""

import logging
import time
from pathlib import Path

import pandas as pd
from entsoe import EntsoePandasClient
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)

logger = logging.getLogger(__name__)


class EntsoEClient:
    """
    Wrapper robusto para a ENTSO-E Transparency Platform API.

    Funcionalidades:
    - Retry automático com exponential backoff (tenacity)
    - Cache por (country, endpoint, year) em formato Parquet
    - Rate limit: 400 requests/hour — os retries respeitam limites
    """

    def __init__(self, api_token: str, cache_dir: str = "data/cache"):
        self.client = EntsoePandasClient(api_key=api_token)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _cache_path(self, country: str, endpoint: str, year: int) -> Path:
        return self.cache_dir / f"{country}_{endpoint}_{year}.parquet"

    def _load_cache(self, country: str, endpoint: str, year: int) -> pd.DataFrame | None:
        path = self._cache_path(country, endpoint, year)
        if path.exists():
            logger.debug("Cache hit: %s", path.name)
            return pd.read_parquet(path)
        return None

    def _save_cache(self, data: pd.DataFrame | pd.Series, country: str, endpoint: str, year: int) -> None:
        path = self._cache_path(country, endpoint, year)
        if isinstance(data, pd.Series):
            data = data.to_frame(name=endpoint)
        data.to_parquet(path)
        logger.debug("Cache saved: %s", path.name)

    # ------------------------------------------------------------------
    # Internal retry-wrapped API calls
    # ------------------------------------------------------------------

    def _retry_call(self, func, *args, **kwargs):
        """
        Executa func com retry: 3 tentativas, backoff 2→4→8 s.
        Loga cada tentativa falhada.
        """

        @retry(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=2, max=8),
            retry=retry_if_exception_type(Exception),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,
        )
        def _inner():
            return func(*args, **kwargs)

        return _inner()

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def fetch_day_ahead_prices(
        self,
        country_code: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        use_cache: bool = True,
    ) -> pd.Series:
        """
        Endpoint: query_day_ahead_prices
        Retorna preços horários em EUR/MWh (mercado day-ahead).
        """
        year = start.year
        endpoint = "day_ahead_prices"

        if use_cache:
            cached = self._load_cache(country_code, endpoint, year)
            if cached is not None:
                series = cached.iloc[:, 0]
                series.name = "price_eur_mwh"
                return series.loc[start:end]

        logger.info("Fetching day-ahead prices: %s %d", country_code, year)
        result = self._retry_call(
            self.client.query_day_ahead_prices,
            country_code,
            start=start,
            end=end,
        )
        result.name = "price_eur_mwh"
        self._save_cache(result, country_code, endpoint, year)
        return result

    def fetch_load_forecast(
        self,
        country_code: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """
        Endpoint: query_load_forecast + query_load_and_forecast
        Retorna DataFrame com colunas: load_actual_mw, load_forecast_mw
        """
        year = start.year
        endpoint = "load_forecast"

        if use_cache:
            cached = self._load_cache(country_code, endpoint, year)
            if cached is not None:
                return cached.loc[start:end]

        logger.info("Fetching load forecast: %s %d", country_code, year)
        df = self._retry_call(
            self.client.query_load_and_forecast,
            country_code,
            start=start,
            end=end,
        )
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]

        # Garante nomes normalizados
        rename_map = {}
        for col in df.columns:
            if "actual" in col:
                rename_map[col] = "load_actual_mw"
            elif "forecast" in col:
                rename_map[col] = "load_forecast_mw"
        df = df.rename(columns=rename_map)

        self._save_cache(df, country_code, endpoint, year)
        return df.loc[start:end]

    def fetch_generation_per_source(
        self,
        country_code: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """
        Endpoint: query_generation
        Retorna geração por fonte (solar, wind, hydro, gas, nuclear…).
        Colunas são normalizadas para gen_<source>_mw.
        """
        year = start.year
        endpoint = "generation"

        if use_cache:
            cached = self._load_cache(country_code, endpoint, year)
            if cached is not None:
                return cached.loc[start:end]

        logger.info("Fetching generation per source: %s %d", country_code, year)
        df = self._retry_call(
            self.client.query_generation,
            country_code,
            start=start,
            end=end,
            psr_type=None,
        )

        # Flatten MultiIndex se existir
        if isinstance(df.columns, pd.MultiIndex):
            df = df.xs("Actual Aggregated", level=1, axis=1)

        # Normaliza nomes: "Solar" → "gen_solar_mw"
        df.columns = [
            "gen_" + c.lower().replace(" ", "_").replace("/", "_").replace("-", "_") + "_mw"
            for c in df.columns
        ]

        self._save_cache(df, country_code, endpoint, year)
        return df.loc[start:end]

    def fetch_cross_border_flows(
        self,
        country_code_from: str,
        country_code_to: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        use_cache: bool = True,
    ) -> pd.Series:
        """
        Endpoint: query_crossborder_flows
        Retorna fluxos de importação/exportação entre dois países em MW.
        """
        year = start.year
        endpoint = f"flows_{country_code_from}_{country_code_to}"

        if use_cache:
            cached = self._load_cache(country_code_from, endpoint, year)
            if cached is not None:
                series = cached.iloc[:, 0]
                return series.loc[start:end]

        logger.info("Fetching cross-border flows: %s→%s %d", country_code_from, country_code_to, year)
        result = self._retry_call(
            self.client.query_crossborder_flows,
            country_code_from,
            country_code_to,
            start=start,
            end=end,
        )
        result.name = f"flow_{country_code_from}_{country_code_to}_mw"
        self._save_cache(result, country_code_from, endpoint, year)
        return result
