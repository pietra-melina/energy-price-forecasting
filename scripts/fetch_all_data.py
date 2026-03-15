#!/usr/bin/env python3
"""
CLI para download de dados históricos da ENTSO-E Transparency Platform.

Uso:
    python scripts/fetch_all_data.py --country PT --start 2021 --end 2024
    python scripts/fetch_all_data.py --country DE --start 2019 --end 2024 --fast
    python scripts/fetch_all_data.py --country ES --start 2021 --end 2024 --no-cache
"""

import argparse
import logging
import sys
from pathlib import Path

# Garante que src/ está no path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
import os

from src.ingestion.entsoe_client import EntsoEClient
from src.ingestion.data_fetcher import DataFetcher
from src.ingestion.data_validator import DataValidator
from src.features import build_feature_dataset
from src.utils import setup_logging, save_parquet


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download dados históricos da ENTSO-E Transparency Platform",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python scripts/fetch_all_data.py --country PT --start 2021 --end 2024
  python scripts/fetch_all_data.py --country DE --start 2019 --end 2024 --fast
  python scripts/fetch_all_data.py --country ES --fast --no-cache

Códigos de país disponíveis:
  PT (Portugal), ES (Espanha), DE (Alemanha), FR (França),
  IT (Itália), NL (Holanda), BE (Bélgica), PL (Polónia)
        """,
    )
    parser.add_argument(
        "--country", default="PT",
        help="Código EIC do país (default: PT)"
    )
    parser.add_argument(
        "--start", type=int, default=2021,
        help="Ano de início (default: 2021)"
    )
    parser.add_argument(
        "--end", type=int, default=2024,
        help="Ano de fim inclusive (default: 2024)"
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="Download apenas 1 ano (para testes rápidos)"
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Ignora cache existente e faz novo download"
    )
    parser.add_argument(
        "--endpoints", nargs="+",
        default=["prices", "load", "generation"],
        choices=["prices", "load", "generation"],
        help="Endpoints a descarregar (default: todos)"
    )
    parser.add_argument(
        "--no-features", action="store_true",
        help="Salta feature engineering (guarda apenas merged_dataset)"
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.log_level)
    logger = logging.getLogger("fetch_all_data")

    # Carrega token
    load_dotenv(".env")
    token = os.getenv("ENTSOE_API_TOKEN")
    if not token or token == "your_token_here":
        logger.error(
            "Token ENTSO-E não configurado.\n"
            "  1. Registe-se em https://transparency.entsoe.eu/\n"
            "  2. Gere token em 'My Account Settings' → 'Web API Security Token'\n"
            "  3. Adicione ao .env: ENTSOE_API_TOKEN=<seu_token>"
        )
        sys.exit(1)

    # Ajuste --fast: usa apenas o último ano disponível
    start_year = args.start
    end_year = args.end
    if args.fast:
        end_year = start_year  # apenas 1 ano
        logger.info("Modo --fast: a descarregar apenas %d", end_year)

    logger.info(
        "Iniciando download — País: %s | Anos: %d–%d | Endpoints: %s",
        args.country, start_year, end_year, args.endpoints,
    )

    # Pipeline
    client = EntsoEClient(api_token=token, cache_dir="data/cache")
    fetcher = DataFetcher(client=client)
    validator = DataValidator()

    df = fetcher.fetch_full_history(
        country_code=args.country,
        start_year=start_year,
        end_year=end_year,
        endpoints=args.endpoints,
        use_cache=not args.no_cache,
    )

    if df.empty:
        logger.error("Nenhum dado foi descarregado. Verifique o token e os parâmetros.")
        sys.exit(1)

    # Validação
    logger.info("A validar dados...")
    df = validator.handle_missing_values(df)
    df = validator.detect_outliers(df)
    report = validator.generate_quality_report(df)

    logger.info(
        "Qualidade: %.1f%% completo | %d preços negativos | %d spikes",
        report["completeness"]["overall_completeness_pct"],
        report["outliers"].get("negative_price_events", 0),
        report["outliers"].get("spike_events", 0),
    )

    # Guarda merged dataset
    out_merged = f"data/processed/{args.country}_merged_{start_year}_{end_year}.parquet"
    save_parquet(df, out_merged)

    # Feature engineering
    if not args.no_features and "price_eur_mwh" in df.columns:
        logger.info("A construir features...")
        df_feat = build_feature_dataset(df)
        out_feat = f"data/processed/{args.country}_features_{start_year}_{end_year}.parquet"
        save_parquet(df_feat, out_feat)

        # Symlinks convenientes
        import shutil
        for src, dst in [
            (out_merged, "data/processed/merged_dataset.parquet"),
            (out_feat, "data/processed/features_dataset.parquet"),
        ]:
            dst_path = Path(dst)
            if dst_path.exists() or dst_path.is_symlink():
                dst_path.unlink()
            shutil.copy2(src, dst)
        logger.info("Aliases criados: merged_dataset.parquet + features_dataset.parquet")

    logger.info("Download completo!")


if __name__ == "__main__":
    main()
