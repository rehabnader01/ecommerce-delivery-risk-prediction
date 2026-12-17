
from pathlib import Path

import pandas as pd
from loguru import logger

from ecommerce_delivery_risk_prediction.config import RAW_DATA_DIR


EXPECTED_FILES = {
    "olist_customers_dataset.csv": "customers",
    "olist_geolocation_dataset.csv": "geolocation",
    "olist_orders_dataset.csv": "orders",
    "olist_order_items_dataset.csv": "order_items",
    "olist_order_payments_dataset.csv": "order_payments",
    "olist_order_reviews_dataset.csv": "order_reviews",
    "olist_products_dataset.csv": "products",
    "olist_sellers_dataset.csv": "sellers",
    "product_category_name_translation.csv": "product_category_name_translation",
}


def load_raw_data(
    data_dir: Path = RAW_DATA_DIR,
) -> dict[str, pd.DataFrame]:
    """Load the required Olist CSV files into a dictionary of DataFrames."""

    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Raw data directory not found: {data_dir}"
        )

    missing_files = [
        filename
        for filename in EXPECTED_FILES
        if not (data_dir / filename).is_file()
    ]

    if missing_files:
        raise FileNotFoundError(
            f"Missing dataset files: {missing_files}"
        )

    empty_files = [
        filename
        for filename in EXPECTED_FILES
        if (data_dir / filename).stat().st_size == 0
    ]

    if empty_files:
        raise ValueError(
            f"Empty dataset files: {empty_files}"
        )

    dataframes = {}

    for filename, table_name in EXPECTED_FILES.items():
        file_path = data_dir / filename

        dataframes[table_name] = pd.read_csv(file_path)

        logger.info(
            f"Loaded {table_name}: {dataframes[table_name].shape}"
        )

    logger.success(
        f"Successfully loaded {len(dataframes)} Olist tables."
    )

    return dataframes
