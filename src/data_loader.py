import polars as pl
import numpy as np
# import os, sys
# sys.path.append(os.path.abspath(os.path.join('..')))

def get_trial_data(path="../data/walmart", num_samples=5000):
    """
    Ingests raw sales data and generates index matrices for categories.
    Source: function_def.py
    """

    sales = pl.read_csv(f"{path}/sales_train_evaluation.csv").head(num_samples)
    cat_cols = ['state_id', 'store_id', 'cat_id', 'dept_id', 'item_id']
    
    indices_matrix = []
    for col in cat_cols:
        print(col,len(sales[col].unique()))
        indices_matrix.append((sales[col].rank("dense").cast(pl.Int32) - 1).to_numpy())
    
    indices_matrix = np.stack(indices_matrix, axis=1)
    day_cols = [col for col in sales.columns if col.startswith("d_")]
    
    # Using raw sales for Tweedie/DeepAR as discussed
    sales_matrix = sales.select(day_cols).to_numpy().astype(np.float32)
    print("Inside", sales_matrix.shape, indices_matrix.shape, np.unique(indices_matrix[:, 0]))
    return sales_matrix, indices_matrix

def load_supplementary_data(path="./data/walmart"):
    """
    Loads calendar and price dataframes.
    """
    calendar_df = pl.read_csv(f"{path}/calendar.csv")
    prices_df = pl.read_csv(f"{path}/sell_prices.csv")
    return calendar_df, prices_df