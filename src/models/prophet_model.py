"""
Prophet model para previsão de preços de energia.
"""

import logging

import pandas as pd

logger = logging.getLogger(__name__)


class ProphetModel:
    """
    Meta Prophet com sazonalidade horária, diária e anual.

    Nota com dados reais:
    - Inclui 'changepoints' para capturar a crise energética 2021-2022
    - Preços negativos são preservados (clip_floor=None)
    - multiplicative_seasonality pode ser mais adequado para dados reais
    """

    def __init__(
        self,
        yearly_seasonality: bool = True,
        weekly_seasonality: bool = True,
        daily_seasonality: bool = True,
        changepoint_prior_scale: float = 0.05,
        seasonality_mode: str = "additive",
    ):
        self.params = dict(
            yearly_seasonality=yearly_seasonality,
            weekly_seasonality=weekly_seasonality,
            daily_seasonality=daily_seasonality,
            changepoint_prior_scale=changepoint_prior_scale,
            seasonality_mode=seasonality_mode,
        )
        self.model = None

    def fit(self, df: pd.DataFrame, target_col: str = "price_eur_mwh") -> "ProphetModel":
        try:
            from prophet import Prophet
        except ImportError:
            raise ImportError("Instale prophet: pip install prophet")

        prophet_df = df[[target_col]].reset_index()
        prophet_df.columns = ["ds", "y"]
        prophet_df["ds"] = pd.to_datetime(prophet_df["ds"]).dt.tz_localize(None)

        logger.info("Fitting Prophet — %d observações", len(prophet_df))
        self.model = Prophet(**self.params)

        # Adiciona sazonalidade horária explícita
        self.model.add_seasonality(name="hourly", period=1 / 24, fourier_order=5)

        self.model.fit(prophet_df)
        return self

    def predict(self, periods: int, freq: str = "h") -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Modelo não treinado.")
        future = self.model.make_future_dataframe(periods=periods, freq=freq, include_history=False)
        forecast = self.model.predict(future)
        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]]

    def plot_components(self):
        if self.model is None:
            raise RuntimeError("Modelo não treinado.")
        import matplotlib.pyplot as plt
        fig = self.model.plot_components(self.model.predict(
            self.model.make_future_dataframe(periods=0, include_history=True)
        ))
        return fig
