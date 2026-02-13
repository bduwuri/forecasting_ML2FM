import torch
import numpy as np
from timesfm import TimesFm

def run_timesfm_forecast(sales_matrix, origin_day=1913, horizon=28):
    """Point forecast using Google's TimesFM."""
    tfm = TimesFm(context_len=512, horizon_len=horizon, input_patch_len=32, output_patch_len=128, backend="cpu")
    tfm.load_from_checkpoint("google/timesfm-1.0-200m")
    
    inputs = [sales_matrix[i, :origin_day].astype("float32") for i in range(sales_matrix.shape[0])]
    point_fcst, _ = tfm.forecast(inputs=inputs)
    
    return np.array(point_fcst)