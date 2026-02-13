import polars as pl
import numpy as np

def add_event_vectors(calendar_df, window=15):
    """
    Creates 'countdown' vectors for events.
    Source: function_def.py
    """
    unique_events = calendar_df["event_name_1"].unique().to_list()
    unique_events = [e for e in unique_events if e is not None]
    
    calendar_df = calendar_df.with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
    
    for event in unique_events:
        event_dates = calendar_df.filter(pl.col("event_name_1") == event)["date"].to_list()
        
        # Calculate distance and urgency score
        calendar_df = calendar_df.with_columns([
            pl.col("date").map_elements(
                lambda d: min([(ev - d).days for ev in event_dates if (ev - d).days >= 0], default=999)
            ).alias(f"days_to_{event.lower().replace(' ', '_')}")
        ])
        
        calendar_df = calendar_df.with_columns([
            pl.when(pl.col(f"days_to_{event.lower().replace(' ', '_')}") <= window)
            .then(window - pl.col(f"days_to_{event.lower().replace(' ', '_')}"))
            .otherwise(0)
            .alias(f"dist_{event.lower().replace(' ', '_')}")
        ])
    return calendar_df

def get_item_dynamic_matrix(item_idx, indices_matrix, calendar_df, prices_df, sales_matrix=None):
    """
    Constructs the (Features, Time) matrix for DeepAR/LSTM.
    Includes SNAP logic, Price stats, and Event vectors.
    """
    state_idx = indices_matrix[item_idx, 0]
    store_id = f"store_{indices_matrix[item_idx, 1]}"
    item_id = f"item_{item_idx}"

    # 1. Base Calendar + Events
    cal = add_event_vectors(calendar_df, window=15)
    
    # 2. Add SNAP Allowed logic
    cal = cal.with_columns([
        pl.when(pl.lit(state_idx) == 0).then(pl.col("snap_CA"))
        .when(pl.lit(state_idx) == 1).then(pl.col("snap_TX"))
        .otherwise(pl.col("snap_WI")).alias("snap_allowed")
    ])

    # 3. Join Prices and compute rolling stats
    item_prices = prices_df.filter((pl.col("item_id") == item_id) & (pl.col("store_id") == store_id))
    cal = cal.with_columns(pl.col("d").str.extract(r"(\d+)").cast(pl.Int32).alias("day_idx"))
    cal = cal.join(item_prices, on=["wm_yr_wk"], how="left").fill_null(strategy="forward")

    cal = cal.with_columns([
        pl.col("sell_price").rolling_mean(7).alias("price_roll_7"),
        (pl.col("sell_price") / pl.col("sell_price").rolling_mean(28)).alias("price_momentum")
    ]).fill_null(strategy="backward")

    # 4. Final selection
    dist_cols = [c for c in cal.columns if c.startswith("dist_")]
    feature_cols = ["snap_allowed", "sell_price", "price_roll_7", "price_momentum", "wday", "month"] + dist_cols
    
    return cal.select(feature_cols).to_numpy().astype(np.float32).T

def create_recursive_features(sales_matrix, indices_matrix, calendar_df, prices_df, lookback=30):
    """
    Generates the long-format DataFrame for LightGBM.
    Source: function_def.py
    """
    num_items, total_days = sales_matrix.shape
    calendar = add_event_vectors(calendar_df)
    calendar = calendar.with_columns(pl.col("d").str.extract(r"(\d+)").cast(pl.Int32).alias("day_idx"))
    
    # Prices processing
    prices = prices_df.with_columns([
        pl.col("sell_price").rolling_mean(window_size=7).over(["store_id", "item_id"]).alias("avg_price_7")
    ])

    data_list = []
    for i in range(num_items):
        item_df = pl.DataFrame({
            "day_idx": np.arange(1, total_days + 1),
            "y": sales_matrix[i, :],
            "item_idx": i,
            "state_idx": indices_matrix[i, 0], 
            "store_idx": indices_matrix[i, 1], 
            "cat_idx": indices_matrix[i, 2],
            "item_id": f"item_{i}",
            "store_id": f"store_{indices_matrix[i, 1]}" 
        })

        item_df = item_df.with_columns([
            pl.col("y").shift(1).alias("lag_1"),
            pl.col("y").rolling_mean(7).shift(1).alias("roll_mean_7"),
            pl.col("y").rolling_mean(lookback).shift(1).alias(f"roll_mean_{lookback}")
        ])
        data_list.append(item_df)

    full_df = pl.concat(data_list)
    full_df = full_df.join(calendar, on="day_idx", how="left")
    full_df = full_df.join(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")

    full_df = full_df.with_columns([
        pl.when(pl.col("state_idx") == 0).then(pl.col("snap_CA"))
        .when(pl.col("state_idx") == 1).then(pl.col("snap_TX"))
        .otherwise(pl.col("snap_WI")).alias("snap_allowed"),
        pl.col("y").mean().over(["item_idx", "wday", "month"]).alias("seasonal_avg")
    ])

    return full_df.drop(["snap_CA", "snap_TX", "snap_WI", 'event_name_1', 'event_type_1', 'event_name_2', 'event_type_2'])