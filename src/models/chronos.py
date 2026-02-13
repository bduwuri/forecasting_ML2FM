import torch
import numpy as np
from chronos import ChronosPipeline

def run_chronos_forecast(sales_matrix, origin_day=1913, horizon=28, model_name="amazon/chronos-t5-small"):
    """
    Zero-shot forecast using Amazon Chronos.
    Requires: pip install chronos-forecasting
    """
    # Load model to CPU/GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = ChronosPipeline.from_pretrained(
        model_name, 
        device_map=device, 
        torch_dtype=torch.bfloat16
    )
    
    # Context is the history before our origin day
    context = torch.tensor(sales_matrix[:, :origin_day])
    
    # Predict (Index 1 is typically the median 50th percentile)
    forecast = pipeline.predict(context, prediction_length=horizon)
    
    # Convert from torch tensor to numpy (median forecast)
    return forecast.quantile(0.5).numpy()