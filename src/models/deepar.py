import torch
from functools import partial
from gluonts.dataset.common import ListDataset
from gluonts.torch.model.deepar import DeepAREstimator
from gluonts.torch.distributions import NegativeBinomialOutput
from src.features import get_item_dynamic_matrix

# PyTorch 2.6 Stability Fix
torch.serialization.add_safe_globals([partial])

def prepare_m5_gluonts(sales_matrix, indices_matrix, calendar_df, prices_df, prediction_length=28, mode="train"):
    dataset_list = []
    num_items, total_days = sales_matrix.shape
    history_length = total_days - prediction_length

    for i in range(num_items):
        dynamic_real = get_item_dynamic_matrix(i, indices_matrix, calendar_df, prices_df)
        
        if mode == "train":
            target = sales_matrix[i, :history_length]
            feat_dyn = dynamic_real[:, :history_length]
        elif mode == "val":
            target = sales_matrix[i, :total_days]
            feat_dyn = dynamic_real[:, :total_days]
        else: # mode == "test" (Inference)
            target = sales_matrix[i, :history_length]
            feat_dyn = dynamic_real[:, :total_days]
            
        dataset_list.append({
            "start": "2011-01-29",
            "target": target,
            "feat_dynamic_real": feat_dyn,
            "feat_static_cat": indices_matrix[i, :].tolist()
        })
    return ListDataset(dataset_list, freq="D")