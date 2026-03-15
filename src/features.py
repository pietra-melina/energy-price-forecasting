"""
Feature engineering para previsão de preços de energia.
Combina features temporais, lag, rolling e features específicas ENTSO-E.
"""

import numpy as np
import pandas as pd


# ------------------------------------------------------------------
# Features temporais
# ------------------------------------------------------------------

def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    idx = df.index

    df["hour"] = idx.hour
    df["day_of_week"] = idx.dayofweek          # 0=Mon, 6=Sun
    df["month"] = idx.month
    df["quarter"] = idx.quarter
    df["day_of_year"] = idx.dayofyear
    df["week_of_year"] = idx.isocalendar().week.astype(int)
    df["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    df["is_business_hour"] = ((idx.hour >= 8) & (idx.hour <= 20) & (idx.dayofweek < 5)).astype(int)

    # Encoding cíclico (preserva continuidade)
    df["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    df["month_sin"] = np.sin(2 * np.pi * idx.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * idx.month / 12)
    df["dow_sin"] = np.sin(2 * np.pi * idx.dayofweek / 7)
    df["dow_cos"] = np.cos(2 * np.pi * idx.dayofweek / 7)

    return df


# ------------------------------------------------------------------
# Lag features
# ------------------------------------------------------------------

def add_lag_features(df: pd.DataFrame, target_col: str = "price_eur_mwh") -> pd.DataFrame:
    df = df.copy()

    if target_col not in df.columns:
        return df

    lags = [1, 2, 3, 6, 12, 24, 48, 168]  # 168h = 1 semana
    for lag in lags:
        df[f"{target_col}_lag_{lag}h"] = df[target_col].shift(lag)

    return df


# ------------------------------------------------------------------
# Rolling window features
# ------------------------------------------------------------------

def add_rolling_features(df: pd.DataFrame, target_col: str = "price_eur_mwh") -> pd.DataFrame:
    df = df.copy()

    if target_col not in df.columns:
        return df

    windows = {"24h": 24, "7d": 168, "30d": 720}
    for name, window in windows.items():
        df[f"{target_col}_roll_mean_{name}"] = df[target_col].rolling(window).mean()
        df[f"{target_col}_roll_std_{name}"] = df[target_col].rolling(window).std()
        df[f"{target_col}_roll_min_{name}"] = df[target_col].rolling(window).min()
        df[f"{target_col}_roll_max_{name}"] = df[target_col].rolling(window).max()

    df["price_rolling_7d_percentile_75"] = df[target_col].rolling(168).quantile(0.75)
    df["price_rolling_7d_percentile_25"] = df[target_col].rolling(168).quantile(0.25)

    return df


# ------------------------------------------------------------------
# Features específicas ENTSO-E
# ------------------------------------------------------------------

def add_entsoe_specific_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Features derivadas dos dados reais ENTSO-E.
    Inclui: load forecast error, renewable share lags, spike flags, gas proxy.
    """
    df = df.copy()

    # Erro de previsão do TSO
    if {"load_actual_mw", "load_forecast_mw"}.issubset(df.columns):
        df["load_forecast_error"] = df["load_actual_mw"] - df["load_forecast_mw"]
        df["load_forecast_error_pct"] = (
            df["load_forecast_error"] / df["load_forecast_mw"].replace(0, np.nan) * 100
        )

    # Lag do renewable share (24h — infromação disponível no dia anterior)
    if "renewable_share_pct" in df.columns:
        df["renewable_share_lag_24h"] = df["renewable_share_pct"].shift(24)
        df["renewable_share_lag_48h"] = df["renewable_share_pct"].shift(48)
        df["renewable_share_roll_7d"] = df["renewable_share_pct"].rolling(168).mean()

    # Flags de preço
    if "price_eur_mwh" in df.columns:
        df["is_negative_price"] = (df["price_eur_mwh"] < 0).astype(int)
        spike_threshold = df["price_eur_mwh"].quantile(0.99)
        df["price_spike_flag"] = (df["price_eur_mwh"] > spike_threshold).astype(int)

    # Gas como proxy de custo marginal
    if "gen_gas_mw" in df.columns and "total_gen_mw" in df.columns:
        df["gas_share_pct"] = (
            df["gen_gas_mw"] / df["total_gen_mw"].replace(0, np.nan) * 100
        )

    # Nuclear share
    if "gen_nuclear_mw" in df.columns and "total_gen_mw" in df.columns:
        df["nuclear_share_pct"] = (
            df["gen_nuclear_mw"] / df["total_gen_mw"].replace(0, np.nan) * 100
        )

    return df


# ------------------------------------------------------------------
# Pipeline completo
# ------------------------------------------------------------------

def build_feature_dataset(df: pd.DataFrame, target_col: str = "price_eur_mwh") -> pd.DataFrame:
    """
    Aplica todas as transformações de feature engineering em sequência.
    """
    df = add_temporal_features(df)
    df = add_lag_features(df, target_col)
    df = add_rolling_features(df, target_col)
    df = add_entsoe_specific_features(df)

    n_before = len(df)
    df = df.dropna(subset=[target_col])
    n_after = len(df)
    if n_before - n_after:
        print(f"Removidas {n_before - n_after} linhas sem target após feature engineering.")

    return df
