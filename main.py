import mlflow
import os
import matplotlib.pyplot as plt
from src.data_loader import get_trial_data
from src.features import create_recursive_features, prepare_m5_gluonts
from src.models.zero_shot_chronos import run_chronos_forecast
from src.evaluator import calculate_rmsse

# 1. MLflow Configuration
MLRUNS_PATH = f"file:///{os.path.join(os.getcwd(), 'mlruns')}"
mlflow.set_tracking_uri(MLRUNS_PATH)
mlflow.set_experiment("M5_Model_Arena")

def run_experiment(model_type="chronos"):
    # Load Data
    sales_matrix, indices_matrix = get_trial_data(num_samples=30)
    origin_day = 1913
    horizon = 28

    with mlflow.start_run(run_name=f"Arena_{model_type}"):
        # --- Log Settings ---
        mlflow.log_params({
            "model_type": model_type,
            "origin_day": origin_day,
            "horizon": horizon,
            "num_items": sales_matrix.shape[0]
        })

        # --- Run Model ---
        if model_type == "chronos":
            preds = run_chronos_forecast(sales_matrix, origin_day, horizon)
        
        # --- Evaluate ---
        actuals = sales_matrix[:, origin_day : origin_day + horizon]
        rmsse_scores = calculate_rmsse(preds, actuals, sales_matrix[:, :origin_day])
        mean_rmsse = np.mean(rmsse_scores)

        # --- Log Results ---
        mlflow.log_metric("mean_rmsse", mean_rmsse)

        # --- Log Plot Artifact ---
        plt.figure(figsize=(10, 4))
        plt.plot(actuals[0, :], label="Actual")
        plt.plot(preds[0, :], label="Forecast")
        plt.title(f"{model_type} Forecast Example")
        plt.savefig("latest_forecast.png")
        mlflow.log_artifact("latest_forecast.png")
        
        print(f"Run complete. Metric: {mean_rmsse:.4f}")

if __name__ == "__main__":
    run_experiment(model_type="chronos")