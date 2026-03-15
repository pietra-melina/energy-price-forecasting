"""
Validação e controlo de qualidade dos dados ENTSO-E.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SPIKE_THRESHOLD_EUR_MWH = 500.0


class DataValidator:
    """
    Valida completude, outliers e missing values de datasets horários.
    """

    # ------------------------------------------------------------------
    # Completeness
    # ------------------------------------------------------------------

    def validate_completeness(self, df: pd.DataFrame) -> dict:
        """
        Verifica gaps temporais (timestamps em falta).
        Retorna relatório: % de completude por coluna e por mês.
        """
        if df.empty:
            return {"error": "DataFrame vazio"}

        full_range = pd.date_range(df.index.min(), df.index.max(), freq="1h")
        missing_timestamps = full_range.difference(df.index)
        completeness_overall = 1 - len(missing_timestamps) / len(full_range)

        per_column = {}
        for col in df.columns:
            non_null = df[col].notna().sum()
            per_column[col] = round(non_null / len(df) * 100, 2)

        # Completude por mês (baseada na coluna price_eur_mwh se existir)
        target_col = "price_eur_mwh" if "price_eur_mwh" in df.columns else df.columns[0]
        monthly = (
            df[target_col]
            .notna()
            .resample("ME")
            .mean()
            .mul(100)
            .round(2)
            .rename("completeness_pct")
        )

        report = {
            "total_expected_hours": len(full_range),
            "total_actual_hours": len(df),
            "missing_timestamps": len(missing_timestamps),
            "overall_completeness_pct": round(completeness_overall * 100, 2),
            "per_column_completeness_pct": per_column,
            "monthly_completeness": {k.isoformat(): v for k, v in monthly.to_dict().items()},
        }
        logger.info(
            "Completeness: %.1f%% (%d timestamps em falta)",
            report["overall_completeness_pct"],
            report["missing_timestamps"],
        )
        return report

    # ------------------------------------------------------------------
    # Outlier detection
    # ------------------------------------------------------------------

    def detect_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preços negativos: legítimos (sobre-geração renovável) — NÃO remover,
        adiciona flag is_negative_price=True.

        Preços extremos (> SPIKE_THRESHOLD_EUR_MWH): adiciona flag is_spike=True.
        Usa IQR e z-score para detecção de outliers gerais.
        """
        df = df.copy()

        if "price_eur_mwh" in df.columns:
            prices = df["price_eur_mwh"]

            # Preços negativos — legítimos, só flag
            df["is_negative_price"] = (prices < 0).astype(int)
            n_negative = df["is_negative_price"].sum()
            if n_negative:
                logger.info("Preços negativos detetados: %d eventos", n_negative)

            # Spikes absolutos
            df["is_spike"] = (prices > SPIKE_THRESHOLD_EUR_MWH).astype(int)
            n_spikes = df["is_spike"].sum()
            if n_spikes:
                logger.warning("Price spikes >%d EUR/MWh: %d eventos", SPIKE_THRESHOLD_EUR_MWH, n_spikes)

            # Outliers por IQR
            q1 = prices.quantile(0.25)
            q3 = prices.quantile(0.75)
            iqr = q3 - q1
            df["is_iqr_outlier"] = (
                (prices < q1 - 3 * iqr) | (prices > q3 + 3 * iqr)
            ).astype(int)

            # Outliers por z-score
            mean = prices.mean()
            std = prices.std()
            if std > 0:
                df["price_zscore"] = ((prices - mean) / std).round(3)
                df["is_zscore_outlier"] = (df["price_zscore"].abs() > 4).astype(int)

        return df

    # ------------------------------------------------------------------
    # Missing value handling
    # ------------------------------------------------------------------

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Gaps < 3h: interpolação linear.
        Gaps 3h–24h: seasonal naive (mesmo período dia anterior).
        Gaps > 24h: log warning + mantém NaN, documenta no report.
        """
        df = df.copy()

        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                continue

            null_mask = df[col].isna()
            if not null_mask.any():
                continue

            # Detecta grupos de gaps contíguos
            groups = (null_mask != null_mask.shift()).cumsum()
            null_groups = groups[null_mask]

            for group_id, indices in null_groups.groupby(null_groups):
                gap_length = len(indices)

                if gap_length < 3:
                    # Interpolação linear
                    df[col] = df[col].interpolate(method="time", limit=2)

                elif gap_length <= 24:
                    # Seasonal naive: copia do mesmo horário do dia anterior
                    for idx in indices.index:
                        prev_day = idx - pd.Timedelta(hours=24)
                        if prev_day in df.index and not pd.isna(df.loc[prev_day, col]):
                            df.loc[idx, col] = df.loc[prev_day, col]

                else:
                    logger.warning(
                        "Gap de %d horas em '%s' a partir de %s — mantém NaN",
                        gap_length,
                        col,
                        indices.index[0],
                    )

        return df

    # ------------------------------------------------------------------
    # Quality report
    # ------------------------------------------------------------------

    def generate_quality_report(
        self,
        df: pd.DataFrame,
        output_path: str = "data/processed/data_quality_report.json",
    ) -> dict:
        """
        Gera relatório completo de qualidade.
        Salva em output_path como JSON.
        """
        df_flagged = self.detect_outliers(df)
        completeness = self.validate_completeness(df)

        report = {
            "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "country": "unknown",
            "date_range": {
                "start": df.index.min().isoformat() if not df.empty else None,
                "end": df.index.max().isoformat() if not df.empty else None,
            },
            "total_records": len(df),
            "completeness": completeness,
            "outliers": {},
        }

        if "is_negative_price" in df_flagged.columns:
            neg = int(df_flagged["is_negative_price"].sum())
            spike = int(df_flagged["is_spike"].sum()) if "is_spike" in df_flagged.columns else 0
            iqr_out = int(df_flagged["is_iqr_outlier"].sum()) if "is_iqr_outlier" in df_flagged.columns else 0
            z_out = int(df_flagged["is_zscore_outlier"].sum()) if "is_zscore_outlier" in df_flagged.columns else 0

            report["outliers"] = {
                "negative_price_events": neg,
                "spike_events": spike,
                "iqr_outliers": iqr_out,
                "zscore_outliers": z_out,
            }

        if "price_eur_mwh" in df.columns:
            prices = df["price_eur_mwh"].dropna()
            report["price_stats"] = {
                "min": round(float(prices.min()), 2),
                "max": round(float(prices.max()), 2),
                "mean": round(float(prices.mean()), 2),
                "median": round(float(prices.median()), 2),
                "std": round(float(prices.std()), 2),
                "pct_negative": round(float((prices < 0).mean() * 100), 2),
            }

        # Guarda JSON
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)

        logger.info("Data quality report guardado em %s", path)
        return report
