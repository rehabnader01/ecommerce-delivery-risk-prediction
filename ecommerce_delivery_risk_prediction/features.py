import numpy as np
import pandas as pd


def prepare_item_features(
    order_items: pd.DataFrame,
    products: pd.DataFrame,
    sellers: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge order items with product and seller information,
    then calculate product volume.
    """
    items = order_items.merge(
        products,
        on="product_id",
        how="left",
    )

    items = items.merge(
        sellers,
        on="seller_id",
        how="left",
    )

    items["product_volume_cm3"] = (
        items["product_length_cm"]
        * items["product_height_cm"]
        * items["product_width_cm"]
    )

    return items


def aggregate_order_item_features(
    items: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate item-level information into order-level features.
    """
    order_item_features = items.groupby("order_id").agg(
        item_count=("order_item_id", "count"),
        unique_products=("product_id", "nunique"),
        unique_sellers=("seller_id", "nunique"),
        unique_categories=("product_category_name", "nunique"),

        total_price=("price", "sum"),
        average_item_price=("price", "mean"),
        max_item_price=("price", "max"),

        total_freight_value=("freight_value", "sum"),
        average_freight_value=("freight_value", "mean"),

        total_product_weight=(
            "product_weight_g",
            lambda x: x.sum(min_count=1),
        ),
        average_product_weight=("product_weight_g", "mean"),

        total_product_volume=(
            "product_volume_cm3",
            lambda x: x.sum(min_count=1),
        ),
        average_product_volume=("product_volume_cm3", "mean"),

        first_shipping_limit=("shipping_limit_date", "min"),
        last_shipping_limit=("shipping_limit_date", "max"),

        seller_states=("seller_state", "nunique"),
    ).reset_index()

    order_item_features["total_order_value"] = (
        order_item_features["total_price"]
        + order_item_features["total_freight_value"]
    )

    return order_item_features


def create_order_features(
    orders: pd.DataFrame,
    order_item_features: pd.DataFrame,
    customers: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge order-level item features with order and customer information.
    """
    order_features = orders[
        [
            "order_id",
            "customer_id",
            "order_purchase_timestamp",
            "order_approved_at",
            "order_estimated_delivery_date",
        ]
    ].copy()

    order_dataset = order_features.merge(
        order_item_features,
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    order_dataset = order_dataset.merge(
        customers[
            [
                "customer_id",
                "customer_zip_code_prefix",
                "customer_state",
            ]
        ],
        on="customer_id",
        how="left",
        validate="many_to_one",
    )

    order_dataset["customer_zip_code_prefix"] = (
        order_dataset["customer_zip_code_prefix"]
        .astype("Int64")
        .astype("string")
        .str.zfill(5)
    )

    return order_dataset


def create_time_features(
    order_dataset: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create time-based features using information available
    at the defined prediction point.
    """
    order_dataset = order_dataset.copy()

    order_dataset["purchase_hour"] = (
        order_dataset["order_purchase_timestamp"].dt.hour
    )

    order_dataset["purchase_day_of_week"] = (
        order_dataset["order_purchase_timestamp"].dt.day_of_week
    )

    order_dataset["purchase_month"] = (
        order_dataset["order_purchase_timestamp"].dt.month
    )

    order_dataset["purchase_day"] = (
        order_dataset["order_purchase_timestamp"].dt.day
    )

    order_dataset["approval_delay_minutes"] = (
        order_dataset["order_approved_at"]
        - order_dataset["order_purchase_timestamp"]
    ).dt.total_seconds() / 60

    order_dataset["estimated_delivery_days"] = (
        order_dataset["order_estimated_delivery_date"]
        - order_dataset["order_approved_at"]
    ).dt.total_seconds() / (60 * 60 * 24)

    order_dataset["shipping_limit_days"] = (
        order_dataset["last_shipping_limit"]
        - order_dataset["order_approved_at"]
    ).dt.total_seconds() / (60 * 60 * 24)

    return order_dataset


def build_feature_dataset(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    customers: pd.DataFrame,
    products: pd.DataFrame,
    sellers: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build the order-level feature dataset.
    """
    items = prepare_item_features(
        order_items=order_items,
        products=products,
        sellers=sellers,
    )

    order_item_features = aggregate_order_item_features(items)

    order_dataset = create_order_features(
        orders=orders,
        order_item_features=order_item_features,
        customers=customers,
    )

    order_dataset = create_time_features(order_dataset)

    return order_dataset


def create_delivery_target(
    orders: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create delivery delay and classification target
    for eligible delivered orders.
    """
    eligible_orders = orders[
        (orders["order_status"] == "delivered")
        & (orders["order_delivered_customer_date"].notna())
        & (orders["order_estimated_delivery_date"].notna())
    ].copy()

    eligible_orders["delay_days"] = (
        eligible_orders["order_delivered_customer_date"].dt.normalize()
        - eligible_orders["order_estimated_delivery_date"].dt.normalize()
    ).dt.days

    eligible_orders["delivery_risk"] = np.where(
        eligible_orders["delay_days"] > 0,
        "Late",
        "On-time",
    )

    return eligible_orders[
        ["order_id", "delay_days", "delivery_risk"]
    ].copy()
