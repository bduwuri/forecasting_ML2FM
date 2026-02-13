import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error

def calculate_rmsse(preds, actuals, train_sales_matrix):
    """
    Official M5 metric: scale error by historical volatility.
    Source: function_def.py
    """
    mse_horizon = np.mean((actuals - preds)**2, axis=1)
    diffs = np.diff(train_sales_matrix, axis=1)
    scale = np.mean(diffs**2, axis=1)
    rmsse = np.sqrt(mse_horizon / (scale + 1e-8))
    print(f"Mean RMSSE: {np.mean(rmsse):.6f}")
    return rmsse

def plot_lgbm_importance(model, feature_cols, importance_type='gain', top_n=30):
    """
    Internal importance: gain or split.
    Source: function_def.py
    """
    importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importance(importance_type=importance_type)
    }).sort_values(by='importance', ascending=False)

    plt.figure(figsize=(12, 8))
    sns.barplot(data=importance_df.head(top_n), x='importance', y='feature', palette='viridis')
    plt.title(f'LightGBM Feature Importance ({importance_type.capitalize()})')
    plt.show()
    return importance_df

def plot_forecast_comparison(item_idx, actuals, preds_dict):
    """
    Visualizes multiple models against actuals for a specific item.
    """
    plt.figure(figsize=(12, 5))
    plt.plot(actuals[item_idx, :], label="Actual", color="black", linewidth=2)
    
    for model_name, preds in preds_dict.items():
        plt.plot(preds[item_idx, :], label=f"{model_name} Forecast")
    
    plt.title(f"Forecast Comparison - Item {item_idx}")
    plt.legend()
    plt.show()