
import pandas as pd


DATETIME_COLUMNS = {
    "orders": [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "order_items": [
        "shipping_limit_date",
    ],
}


def convert_datetime_columns(
    dataframes: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Convert relevant date columns to pandas datetime."""

    for table_name, columns in DATETIME_COLUMNS.items():

        if table_name not in dataframes:
            raise KeyError(
                f"Required table not found: {table_name}"
            )

        df = dataframes[table_name]

        for column in columns:
            if column not in df.columns:
                raise KeyError(
                    f"Column '{column}' not found in {table_name}"
                )

            df[column] = pd.to_datetime(
                df[column],
                errors="coerce",
            )

    return dataframes
