"""
Testes unitários para o pipeline de ingestão ENTSO-E.
Usa mocks — não faz requests reais à API.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch, call
import pytest
import pandas as pd
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.entsoe_client import EntsoEClient
from src.ingestion.data_fetcher import DataFetcher, _resample_hourly
from src.ingestion.data_validator import DataValidator


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture
def sample_price_series():
    idx = pd.date_range("2023-01-01", periods=48, freq="1h", tz="UTC")
    prices = np.random.uniform(20, 150, size=48)
    prices[10] = -5.0    # preço negativo legítimo
    prices[20] = 600.0   # spike
    return pd.Series(prices, index=idx, name="price_eur_mwh")


@pytest.fixture
def sample_dataframe(sample_price_series):
    idx = sample_price_series.index
    df = pd.DataFrame({
        "price_eur_mwh": sample_price_series.values,
        "load_actual_mw": np.random.uniform(5000, 8000, 48),
        "load_forecast_mw": np.random.uniform(5000, 8000, 48),
        "renewable_share_pct": np.random.uniform(10, 80, 48),
    }, index=idx)
    return df


@pytest.fixture
def client_with_mock_cache(tmp_path):
    """EntsoEClient com cache dir temporária."""
    with patch("src.ingestion.entsoe_client.EntsoePandasClient"):
        c = EntsoEClient(api_token="fake_token", cache_dir=str(tmp_path / "cache"))
    return c


# ------------------------------------------------------------------
# Tests: EntsoEClient
# ------------------------------------------------------------------

class TestEntsoEClientCache:
    def test_cache_saves_and_loads(self, client_with_mock_cache, sample_price_series):
        client = client_with_mock_cache
        client._save_cache(sample_price_series, "PT", "day_ahead_prices", 2023)
        loaded = client._load_cache("PT", "day_ahead_prices", 2023)
        assert loaded is not None
        assert len(loaded) == 48

    def test_cache_prevents_duplicate_requests(self, client_with_mock_cache, sample_price_series):
        """Segunda chamada usa cache, não faz request à API."""
        client = client_with_mock_cache
        # Pré-popula cache
        client._save_cache(sample_price_series, "PT", "day_ahead_prices", 2023)

        start = pd.Timestamp("2023-01-01", tz="UTC")
        end = pd.Timestamp("2023-01-02 23:00", tz="UTC")

        # mock da chamada real da API
        client.client.query_day_ahead_prices = MagicMock(return_value=sample_price_series)

        result = client.fetch_day_ahead_prices("PT", start, end, use_cache=True)

        # API NÃO deve ter sido chamada (cache hit)
        client.client.query_day_ahead_prices.assert_not_called()
        assert result is not None

    def test_cache_miss_calls_api(self, client_with_mock_cache, sample_price_series):
        """Cache miss faz chamada à API."""
        client = client_with_mock_cache
        client.client.query_day_ahead_prices = MagicMock(return_value=sample_price_series)

        start = pd.Timestamp("2023-01-01", tz="UTC")
        end = pd.Timestamp("2023-01-02 23:00", tz="UTC")

        result = client.fetch_day_ahead_prices("PT", start, end, use_cache=True)

        client.client.query_day_ahead_prices.assert_called_once()
        assert result is not None


class TestRetryBehavior:
    def test_client_handles_rate_limit(self, client_with_mock_cache, sample_price_series):
        """Simula falha e verifica que retry funciona."""
        client = client_with_mock_cache

        call_count = {"n": 0}

        def flaky_api(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] < 3:
                raise ConnectionError("429 Too Many Requests")
            return sample_price_series

        client.client.query_day_ahead_prices = flaky_api

        start = pd.Timestamp("2023-01-01", tz="UTC")
        end = pd.Timestamp("2023-01-02 23:00", tz="UTC")

        result = client.fetch_day_ahead_prices("PT", start, end, use_cache=False)
        assert call_count["n"] == 3
        assert result is not None


# ------------------------------------------------------------------
# Tests: DataFetcher
# ------------------------------------------------------------------

class TestDataFetcher:
    def test_merge_handles_timezone_correctly(self):
        """UTC deve ser preservado no merge."""
        idx = pd.date_range("2023-01-01", periods=24, freq="1h", tz="UTC")
        prices = pd.DataFrame({"price_eur_mwh": np.random.uniform(30, 100, 24)}, index=idx)
        load = pd.DataFrame({"load_actual_mw": np.random.uniform(5000, 7000, 24)}, index=idx)

        with patch("src.ingestion.entsoe_client.EntsoePandasClient"):
            client = EntsoEClient("fake", cache_dir="/tmp/cache")
        fetcher = DataFetcher(client=client)

        df = fetcher.merge_all_sources(
            prices=prices["price_eur_mwh"],
            load=load,
        )
        assert df.index.tz is not None
        assert str(df.index.tz) in ("UTC", "utc")

    def test_resample_hourly_removes_duplicates(self):
        idx = pd.date_range("2023-01-01", periods=5, freq="30min", tz="UTC")
        df = pd.DataFrame({"val": range(5)}, index=idx)
        resampled = _resample_hourly(df)
        assert resampled.index.freq == pd.tseries.frequencies.to_offset("1h")


# ------------------------------------------------------------------
# Tests: DataValidator
# ------------------------------------------------------------------

class TestDataValidator:
    def test_negative_prices_not_removed(self, sample_dataframe):
        """Preços negativos devem gerar flag, não serem removidos."""
        validator = DataValidator()
        df_flagged = validator.detect_outliers(sample_dataframe)

        assert "is_negative_price" in df_flagged.columns
        # O registo com preço negativo continua no dataset
        assert (df_flagged["price_eur_mwh"] < 0).any()
        assert df_flagged["is_negative_price"].sum() >= 1

    def test_spike_flag_added(self, sample_dataframe):
        """Preços >500 EUR/MWh recebem flag is_spike."""
        validator = DataValidator()
        df_flagged = validator.detect_outliers(sample_dataframe)

        assert "is_spike" in df_flagged.columns
        assert df_flagged["is_spike"].sum() >= 1

    def test_gap_detection_finds_missing_hours(self, sample_dataframe):
        """Gaps temporais devem ser detetados corretamente."""
        validator = DataValidator()
        # Remove uma hora do meio
        df_with_gap = sample_dataframe.drop(sample_dataframe.index[24])
        report = validator.validate_completeness(df_with_gap)

        assert report["missing_timestamps"] >= 1
        assert report["overall_completeness_pct"] < 100

    def test_small_gap_interpolated(self):
        """Gaps < 3h são preenchidos por interpolação linear."""
        idx = pd.date_range("2023-01-01", periods=10, freq="1h", tz="UTC")
        prices = pd.Series([100.0] * 10, index=idx, name="price_eur_mwh")
        df = prices.to_frame()

        # Introduz gaps de 2h
        df.iloc[4] = np.nan
        df.iloc[5] = np.nan

        validator = DataValidator()
        df_filled = validator.handle_missing_values(df)

        # Devem estar preenchidos (interpolação linear entre 100 e 100 → 100)
        assert df_filled["price_eur_mwh"].isna().sum() == 0

    def test_quality_report_saved(self, tmp_path, sample_dataframe):
        """Report de qualidade deve ser guardado como JSON."""
        output = str(tmp_path / "report.json")
        validator = DataValidator()
        report = validator.generate_quality_report(sample_dataframe, output_path=output)

        assert Path(output).exists()
        with open(output) as f:
            loaded = json.load(f)
        assert "completeness" in loaded
        assert "outliers" in loaded
        assert loaded["outliers"]["negative_price_events"] >= 1
