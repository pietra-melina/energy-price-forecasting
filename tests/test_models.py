"""
Testes básicos para modelos e feature engineering.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features import (
    add_temporal_features,
    add_lag_features,
    add_rolling_features,
    add_entsoe_specific_features,
    build_feature_dataset,
)


@pytest.fixture
def hourly_df():
    idx = pd.date_range("2023-01-01", periods=200, freq="1h", tz="UTC")
    return pd.DataFrame({
        "price_eur_mwh": np.random.uniform(20, 150, 200),
        "load_actual_mw": np.random.uniform(5000, 8000, 200),
        "load_forecast_mw": np.random.uniform(5000, 8000, 200),
        "renewable_share_pct": np.random.uniform(10, 80, 200),
        "gen_solar_mw": np.random.uniform(0, 1000, 200),
        "gen_wind_onshore_mw": np.random.uniform(500, 3000, 200),
        "gen_gas_mw": np.random.uniform(200, 2000, 200),
        "total_gen_mw": np.random.uniform(8000, 12000, 200),
    }, index=idx)


class TestTemporalFeatures:
    def test_adds_expected_columns(self, hourly_df):
        df = add_temporal_features(hourly_df)
        for col in ["hour", "day_of_week", "month", "is_weekend", "hour_sin", "hour_cos"]:
            assert col in df.columns

    def test_hour_range(self, hourly_df):
        df = add_temporal_features(hourly_df)
        assert df["hour"].between(0, 23).all()

    def test_cyclic_encoding_bounded(self, hourly_df):
        df = add_temporal_features(hourly_df)
        assert df["hour_sin"].between(-1.01, 1.01).all()
        assert df["hour_cos"].between(-1.01, 1.01).all()


class TestLagFeatures:
    def test_lag_24h_created(self, hourly_df):
        df = add_lag_features(hourly_df)
        assert "price_eur_mwh_lag_24h" in df.columns

    def test_lag_shifts_correctly(self, hourly_df):
        df = add_lag_features(hourly_df)
        # O valor no índice 24 deve ser igual ao valor no índice 0
        assert df["price_eur_mwh_lag_24h"].iloc[24] == pytest.approx(
            hourly_df["price_eur_mwh"].iloc[0], rel=1e-6
        )

    def test_first_values_are_nan(self, hourly_df):
        df = add_lag_features(hourly_df)
        assert pd.isna(df["price_eur_mwh_lag_168h"].iloc[0])


class TestEntsoEFeatures:
    def test_load_forecast_error(self, hourly_df):
        df = add_entsoe_specific_features(hourly_df)
        assert "load_forecast_error" in df.columns
        expected = hourly_df["load_actual_mw"] - hourly_df["load_forecast_mw"]
        pd.testing.assert_series_equal(
            df["load_forecast_error"], expected, check_names=False
        )

    def test_negative_price_flag(self):
        idx = pd.date_range("2023-01-01", periods=5, freq="1h", tz="UTC")
        df = pd.DataFrame({
            "price_eur_mwh": [-10, 50, -5, 100, 200],
            "load_actual_mw": [6000] * 5,
            "load_forecast_mw": [6000] * 5,
        }, index=idx)
        df_feat = add_entsoe_specific_features(df)
        assert df_feat["is_negative_price"].sum() == 2

    def test_gas_share_pct(self, hourly_df):
        df = add_entsoe_specific_features(hourly_df)
        assert "gas_share_pct" in df.columns
        assert df["gas_share_pct"].between(0, 100).all()

    def test_renewable_share_lag(self, hourly_df):
        df = add_entsoe_specific_features(hourly_df)
        assert "renewable_share_lag_24h" in df.columns
        # Primeiros 24 valores devem ser NaN
        assert df["renewable_share_lag_24h"].iloc[:24].isna().all()


class TestBuildFeatureDataset:
    def test_no_nan_in_target(self, hourly_df):
        df = build_feature_dataset(hourly_df)
        assert df["price_eur_mwh"].notna().all()

    def test_row_count_reasonable(self, hourly_df):
        df = build_feature_dataset(hourly_df)
        # Deve ter menos linhas que o original devido aos lags
        assert len(df) < len(hourly_df)
        assert len(df) > 0
