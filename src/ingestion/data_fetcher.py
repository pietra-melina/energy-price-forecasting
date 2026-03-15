"""
Orquestrador de fetch — chunking anual, merge de todas as fontes.
A API da ENTSO-E limita janelas a ~1 ano por request.
"""

import logging
from typing import List

import pandas as pd
from tqdm import tqdm

from .entsoe_client import EntsoEClient

logger = logging.getLogger(__name__)

RENEWABLE_SOURCES = [
    "gen_solar_mw",
    "gen_wind_onshore_mw",
    "gen_wind_offshore_mw",
    "gen_hydro_water_reservoir_mw",
    "gen_hydro_run_of_river_and_poundage_mw",
    "gen_hydro_pumped_storage_mw",
    "gen_other_renewable_mw",
    "gen_biomass_mw",
    "gen_geothermal_mw",
    "gen_marine_mw",
]


class DataFetcher:
    """
    Fetcha dados por chunks anuais para evitar timeouts.
    """

    def __init__(self, client: EntsoEClient):
        self.client = client

    # ------------------------------------------------------------------
    # Fetch full history
    # ------------------------------------------------------------------

    def fetch_full_history(
        self,
        country_code: str,
        start_year: int,
        end_year: int,
        endpoints: List[str] | None = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """
        Fetcha dados ano a ano, depois faz merge de todas as fontes.

        Parameters
        ----------
        country_code : str
            EIC country code (ex: 'PT', 'ES', 'DE')
        start_year : int
        end_year : int  (inclusive)
        endpoints : list[str]
            Subconjunto de ['prices', 'load', 'generation']. Default: todos.
        use_cache : bool
        """
        if endpoints is None:
            endpoints = ["prices", "load", "generation"]

        years = range(start_year, end_year + 1)
        all_prices, all_load, all_gen = [], [], []

        for year in tqdm(years, desc=f"Fetching {country_code}"):
            start = pd.Timestamp(f"{year}-01-01", tz="UTC")
            end = pd.Timestamp(f"{year}-12-31 23:00", tz="UTC")

            if "prices" in endpoints:
                try:
                    prices = self.client.fetch_day_ahead_prices(
                        country_code, start, end, use_cache=use_cache
                    )
                    all_prices.append(prices)
                    logger.info("Prices OK: %s %d — %d records", country_code, year, len(prices))
                except Exception as exc:
                    logger.error("Prices FAILED: %s %d — %s", country_code, year, exc)

            if "load" in endpoints:
                try:
                    load = self.client.fetch_load_forecast(
                        country_code, start, end, use_cache=use_cache
                    )
                    all_load.append(load)
                    logger.info("Load OK: %s %d — %d records", country_code, year, len(load))
                except Exception as exc:
                    logger.error("Load FAILED: %s %d — %s", country_code, year, exc)

            if "generation" in endpoints:
                try:
                    gen = self.client.fetch_generation_per_source(
                        country_code, start, end, use_cache=use_cache
                    )
                    all_gen.append(gen)
                    logger.info("Generation OK: %s %d — %d records", country_code, year, len(gen))
                except Exception as exc:
                    logger.error("Generation FAILED: %s %d — %s", country_code, year, exc)

        prices_full = pd.concat(all_prices) if all_prices else None
        load_full = pd.concat(all_load) if all_load else None
        gen_full = pd.concat(all_gen) if all_gen else None

        return self.merge_all_sources(prices_full, load_full, gen_full)

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------

    def merge_all_sources(
        self,
        prices: pd.Series | None = None,
        load: pd.DataFrame | None = None,
        generation: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """
        Merge de preços + load + generation num único DataFrame horário.

        Colunas resultantes:
          timestamp, price_eur_mwh, load_actual_mw, load_forecast_mw,
          load_forecast_error_mw, gen_solar_mw, gen_wind_onshore_mw,
          gen_wind_offshore_mw, gen_hydro_mw, gen_gas_mw, gen_nuclear_mw,
          total_gen_mw, renewable_share_pct
        """
        frames = []

        if prices is not None:
            prices = _resample_hourly(prices.to_frame("price_eur_mwh"))
            frames.append(prices)

        if load is not None:
            load = _resample_hourly(load)
            frames.append(load)

        if generation is not None:
            generation = _resample_hourly(generation)
            frames.append(generation)

        if not frames:
            raise ValueError("Nenhuma fonte de dados fornecida ao merge.")

        df = frames[0]
        for frame in frames[1:]:
            df = df.join(frame, how="outer")

        df.index.name = "timestamp"
        df = df.sort_index()

        # Calcula load_forecast_error
        if {"load_actual_mw", "load_forecast_mw"}.issubset(df.columns):
            df["load_forecast_error_mw"] = df["load_actual_mw"] - df["load_forecast_mw"]

        # Calcula total_gen_mw e renewable_share_pct
        gen_cols = [c for c in df.columns if c.startswith("gen_")]
        if gen_cols:
            df["total_gen_mw"] = df[gen_cols].sum(axis=1)

            renewable_cols = [c for c in RENEWABLE_SOURCES if c in df.columns]
            if renewable_cols and "total_gen_mw" in df.columns:
                renewable_total = df[renewable_cols].sum(axis=1)
                df["renewable_share_pct"] = (
                    (renewable_total / df["total_gen_mw"].replace(0, float("nan"))) * 100
                )

        logger.info(
            "Merge completo: %d linhas, %d colunas, de %s a %s",
            len(df),
            len(df.columns),
            df.index.min(),
            df.index.max(),
        )
        return df


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _resample_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Resample para frequência horária (média).
    Remove duplicados de índice antes de resamplar.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True)
    elif df.index.tz is None:
        df.index = df.index.tz_localize("UTC")

    df = df[~df.index.duplicated(keep="first")]
    return df.resample("1h").mean()
