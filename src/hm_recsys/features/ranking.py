import polars as pl

FEATURES: dict[str, type[pl.DataType]] = {
    "user_purchase_count": pl.Int32,
    "user_recent_7d_count": pl.Int32,
    "user_recent_28d_count": pl.Int32,
    "user_unique_item_count": pl.Int32,
    "user_average_price": pl.Float32,
    "days_since_last_purchase": pl.Int32,
    "item_recent_7d_popularity": pl.Int32,
    "item_recent_28d_popularity": pl.Int32,
    "item_average_price": pl.Float32,
    "category_match": pl.Int8,
    "price_difference": pl.Float32,
    "als_score": pl.Float32,
    "als_rank": pl.Int16,
}
KEYS = ["user_idx", "item_idx"]


def request_features() -> list[pl.Expr]:
    match = pl.col("favorite") == pl.col("product_type_no")
    return [
        match.is_null().alias("missing_category"),
        match.fill_null(False).alias("category_match"),
        (pl.col("user_average_price") - pl.col("item_average_price"))
        .abs()
        .alias("price_difference"),
    ]
