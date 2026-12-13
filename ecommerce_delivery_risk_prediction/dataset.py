from pathlib import Path
import shutil

import kagglehub
import typer
from loguru import logger

from ecommerce_delivery_risk_prediction.config import RAW_DATA_DIR

app = typer.Typer()

EXPECTED_FILES = {
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
}


@app.command()
def main():
    """Download the Olist Brazilian E-Commerce dataset from Kaggle."""

    dataset_handle = "olistbr/brazilian-ecommerce"

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    existing = {
        file.name: file
        for file in RAW_DATA_DIR.glob("*.csv")
    }

    if EXPECTED_FILES.issubset(existing) and all(
        existing[name].is_file() and existing[name].stat().st_size > 0
        for name in EXPECTED_FILES
    ):
        logger.info("All 9 Olist CSV files already exist and are non-empty. Skipping download.")
        return

    logger.info("Starting Olist dataset download...")

    try:
        cached_path = Path(kagglehub.dataset_download(dataset_handle))
        csv_files = list(cached_path.rglob("*.csv"))

        downloaded = {
            file.name: file
            for file in csv_files
            if file.name in EXPECTED_FILES
        }

        missing = EXPECTED_FILES - downloaded.keys()

        if missing:
            logger.error(f"Dataset is missing files: {sorted(missing)}")
            raise typer.Exit(code=1)

        for filename in sorted(EXPECTED_FILES):
            destination = RAW_DATA_DIR / filename

            if destination.exists() and destination.stat().st_size > 0:
                logger.info(f"Keeping existing file: {filename}")
                continue

            source = downloaded[filename]

            if source.stat().st_size == 0:
                logger.error(f"Downloaded file is empty: {filename}")
                raise typer.Exit(code=1)

            shutil.copy2(source, destination)
            logger.info(f"Copied {filename}")

        logger.success("Olist dataset is ready.")

    except typer.Exit:
        raise
    except Exception as error:
        logger.exception(f"Dataset download failed: {error}")
        raise typer.Exit(code=1) from error


if __name__ == "__main__":
    app()
