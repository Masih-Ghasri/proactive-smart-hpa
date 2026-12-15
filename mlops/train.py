import os
import csv
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

DATA_PATH = os.path.join("data", "dataset.csv")
MODELS_DIR = "models"
MODEL_OUTPUT_PATH = os.path.join(MODELS_DIR, "model.onnx")


def load_data(filepath):
    """Load dataset CSV and extract feature matrix X and target vector y."""
    features = []
    targets = []

    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Input features: current packet rate, 1m/2m lags, and traffic slope
            x = [
                float(row["traffic_current"]),
                float(row["traffic_lag_1m"]),
                float(row["traffic_lag_2m"]),
                float(row["traffic_slope"]),
            ]
            # Target: total cluster CPU demand (millicores) 5 minutes ahead
            y = float(row["target_cpu_total_5m"])

            features.append(x)
            targets.append(y)

    return np.array(features, dtype=np.float32), np.array(targets, dtype=np.float32)


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print(f"[*] Loading dataset from {DATA_PATH}...")
    X, y = load_data(DATA_PATH)
    total_samples = len(X)
    print(f"[*] Total paired samples: {total_samples}")

    # 1. Chronological Split (80% train, 20% unseen future test) to prevent time-series data leakage
    split_index = int(total_samples * 0.8)
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    print(f"[*] Train set: {len(X_train)} samples | Test set: {len(X_test)} samples (Unseen future)")

    # 2. Fit Ridge Regression (L2-regularized linear model) to prevent multicollinearity
    #    weight explosion caused by traffic_slope = traffic_current - traffic_lag_1m.
    print("[*] Training Ridge Regression model (alpha=1e4)...")
    model = Ridge(alpha=1e4)
    model.fit(X_train, y_train)

    print("\n--- Model Parameters Discovered ---")
    print(f"Weights (W): {model.coef_}")
    print(f"Bias / Idle CPU (b): {model.intercept_:.2f} mCPU")

    # 3. Evaluate on unseen test set
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    # Compute 95th percentile absolute error (P95)
    abs_errors = np.abs(y_test - y_pred)
    p95_error = np.percentile(abs_errors, 95)

    print("\n--- Test Set Evaluation ---")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f} mCPU")
    print(f"95th Percentile Error (P95 Error): {p95_error:.2f} mCPU")

    # 4. Export trained model to ONNX binary format
    print(f"\n[*] Exporting trained model to ONNX format ({MODEL_OUTPUT_PATH})...")
    # Input tensor shape: [batch_size, 4 features]
    initial_type = [("float_input", FloatTensorType([None, 4]))]
    onnx_model = convert_sklearn(model, initial_types=initial_type, target_opset=12)

    with open(MODEL_OUTPUT_PATH, "wb") as f:
        f.write(onnx_model.SerializeToString())

    file_size_kb = os.path.getsize(MODEL_OUTPUT_PATH) / 1024.0
    print(f"[✓] Successfully exported model to {MODEL_OUTPUT_PATH} ({file_size_kb:.2f} KB)!")


if __name__ == "__main__":
    main()
