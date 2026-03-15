"""
SARIMA model para previsão de séries temporais de preços de energia.
"""

import logging
import warnings
from typing import Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


class SarimaModel:
    """
    SARIMA(p,d,q)(P,D,Q)[s] com sazonalidade diária (s=24).

    Com dados reais, os padrões são mais irregulares do que dados sintéticos:
    - A crise energética de 2021–2022 cria não-estacionariedade estrutural
    - Preços negativos violam algumas assunções gaussianas — aceitável
    - Recomendado: treinar em janelas deslizantes de 90 dias
    """

    DEFAULT_ORDER = (1, 1, 1)
    DEFAULT_SEASONAL = (1, 1, 1, 24)

    def __init__(self, order: Tuple = None, seasonal_order: Tuple = None):
        self.order = order or self.DEFAULT_ORDER
        self.seasonal_order = seasonal_order or self.DEFAULT_SEASONAL
        self.model = None
        self.result = None

    def fit(self, series: pd.Series, exog: pd.DataFrame | None = None) -> "SarimaModel":
        logger.info(
            "Fitting SARIMA%s x %s — %d observações",
            self.order, self.seasonal_order, len(series),
        )
        self.model = SARIMAX(
            series,
            exog=exog,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self.result = self.model.fit(disp=False, maxiter=200)
        logger.info("AIC: %.2f | BIC: %.2f", self.result.aic, self.result.bic)
        return self

    def predict(self, steps: int, exog_future: pd.DataFrame | None = None) -> pd.Series:
        if self.result is None:
            raise RuntimeError("Modelo não treinado. Chame fit() primeiro.")
        forecast = self.result.forecast(steps=steps, exog=exog_future)
        return forecast

    def summary(self) -> str:
        if self.result is None:
            return "Modelo não treinado."
        return str(self.result.summary())
