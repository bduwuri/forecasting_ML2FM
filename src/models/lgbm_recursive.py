import lightgbm as lgb
import numpy as np
import polars as pl

def train_recursive_base_model(X_train, y_train, X_val, y_val, params=None):
    """
    Trains the base h=1 model.
    Source: lightgbm_recursive.py
    """
    dtrain = lgb.Dataset(X_train, label=y_train)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
    
    if params is None:
        params = {
            "objective": "tweedie", 
            "metric": "rmse", 
            "verbosity": -1,
            "tweedie_variance_power": 1.1
        }
        
    model = lgb.train(
        params, 
        dtrain, 
        valid_sets=[dval],
        num_boost_round=1000,
        callbacks=[lgb.early_stopping(stopping_rounds=50)]
    )
    return model

def evaluate_m5_recursive(model, df, feature_cols, lookback=30, origin_day=1913, horizon=28):
    """
    The Expert Loop: Predicts h=1, updates history, slides window.
    Source: lightgbm_recursive.py
    """
    current_state = df.filter(pl.col("day_idx") == origin_day).sort("item_idx")
    num_items = current_state.height
    all_preds = np.zeros((num_items, horizon))
    
    history = df.filter((pl.col("day_idx") > (origin_day - lookback)) & (pl.col("day_idx") <= origin_day)) \
                .sort(["item_idx", "day_idx"]) \
                .select("y").to_numpy().reshape(num_items, lookback)

    for h in range(horizon):
        X = current_state.select(feature_cols).to_numpy()
        preds = model.predict(X)
        all_preds[:, h] = preds
        
        # Slide history and update rolling features
        history = np.column_stack([history[:, 1:], preds])
        
        current_state = current_state.with_columns([
            pl.lit(preds).alias("lag_1"),
            pl.lit(history[:, -7:].mean(axis=1)).alias("roll_mean_7"),
            pl.lit(history.mean(axis=1)).alias(f"roll_mean_{lookback}"),
            (pl.col("wday") % 7 + 1).alias("wday"),
            (pl.col("day_idx") + 1).alias("day_idx")
        ])
        
    return all_preds