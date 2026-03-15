"""
Modelos de Machine Learning: XGBoost e Random Forest.
Feature importance com destaque para renewable_share_pct vs load_actual_mw.
"""

import logging
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

logger = logging.getLogger(__name__)


FEATURE_COLS = [
    # Temporais
    "hour", "day_of_week", "month", "quarter", "is_weekend", "is_business_hour",
    "hour_sin", "hour_cos", "month_sin", "month_cos", "dow_sin", "dow_cos",
    # Lags
    "price_eur_mwh_lag_1h", "price_eur_mwh_lag_24h",
    "price_eur_mwh_lag_48h", "price_eur_mwh_lag_168h",
    # Rolling
    "price_eur_mwh_roll_mean_24h", "price_eur_mwh_roll_std_24h",
    "price_eur_mwh_roll_mean_7d", "price_rolling_7d_percentile_75",
    # ENTSO-E específicas
    "load_actual_mw", "load_forecast_mw", "load_forecast_error",
    "renewable_share_pct", "renewable_share_lag_24h", "renewable_share_roll_7d",
    "gas_share_pct", "nuclear_share_pct",
    "is_negative_price", "price_spike_flag",
]

TARGET_COL = "price_eur_mwh"


def prepare_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    available = [c for c in FEATURE_COLS if c in df.columns]
    missing = set(FEATURE_COLS) - set(available)
    if missing:
        logger.debug("Features não disponíveis (ignoradas): %s", missing)
    X = df[available].copy()
    y = df[TARGET_COL].copy()
    mask = y.notna() & X.notna().all(axis=1)
    return X[mask], y[mask]


def evaluate(y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true.replace(0, np.nan))) * 100
    return {"MAE": round(mae, 3), "RMSE": round(rmse, 3), "R2": round(r2, 4), "MAPE_%": round(mape, 2)}


# ------------------------------------------------------------------
# XGBoost
# ------------------------------------------------------------------

class XGBoostModel:
    """
    XGBoost com feature importance explicando o papel do renewable_share_pct.
    """

    def __init__(self, **kwargs):
        try:
            from xgboost import XGBRegressor
        except ImportError:
            raise ImportError("Instale xgboost: pip install xgboost")
        self.params = {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            **kwargs,
        }
        self.model = None
        self.feature_names: List[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostModel":
        from xgboost import XGBRegressor
        self.feature_names = list(X.columns)
        logger.info("Fitting XGBoost — %d amostras, %d features", len(X), len(self.feature_names))
        self.model = XGBRegressor(**self.params)
        self.model.fit(X, y, verbose=False)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def feature_importance(self) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Modelo não treinado.")
        importance = pd.DataFrame({
            "feature": self.feature_names,
            "importance": self.model.feature_importances_,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

        # Destaque das features ENTSO-E chave
        entsoe_key = ["renewable_share_pct", "load_actual_mw", "gas_share_pct"]
        importance["is_entsoe_key"] = importance["feature"].isin(entsoe_key)
        return importance

    def cross_validate(self, df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
        X, y = prepare_xy(df)
        tscv = TimeSeriesSplit(n_splits=n_splits)
        results = []
        for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
            X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
            y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
            self.fit(X_tr, y_tr)
            preds = self.predict(X_te)
            metrics = evaluate(y_te, preds)
            metrics["fold"] = fold + 1
            results.append(metrics)
            logger.info("Fold %d: %s", fold + 1, metrics)
        return pd.DataFrame(results)


# ------------------------------------------------------------------
# Random Forest
# ------------------------------------------------------------------

class RandomForestModel:
    """
    Random Forest — interpretável, bom baseline vs XGBoost.
    """

    def __init__(self, **kwargs):
        self.params = {
            "n_estimators": 200,
            "max_depth": 12,
            "min_samples_leaf": 5,
            "random_state": 42,
            "n_jobs": -1,
            **kwargs,
        }
        self.model = RandomForestRegressor(**self.params)
        self.feature_names: List[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestModel":
        self.feature_names = list(X.columns)
        logger.info("Fitting RandomForest — %d amostras, %d features", len(X), len(self.feature_names))
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def feature_importance(self) -> pd.DataFrame:
        return pd.DataFrame({
            "feature": self.feature_names,
            "importance": self.model.feature_importances_,
        }).sort_values("importance", ascending=False).reset_index(drop=True)
