import numpy as np
import pickle
import os
import argparse
import pandas as pd

#  import custom models so pickle can find them
from train_model import (
    RetailLinearRegression,
    RetailPolynomialRegression,
    RetailRidgeRegression,
    RetailLassoRegression
)


def load_model(model_path):
    with open(model_path, "rb") as f:
        return pickle.load(f)


def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0


def main():
    parser = argparse.ArgumentParser(description="Retail Purchase Value Prediction")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model file (pickle)")
    parser.add_argument("--data_path", type=str, required=True, help="Path to .npy or .csv file containing features")
    parser.add_argument("--metrics_output_path", type=str, default=None, help="Path to save evaluation metrics")
    parser.add_argument("--predictions_output_path", type=str, default=None, help="Path to save predictions (CSV)")
    parser.add_argument("--summary_output_path", type=str, default="results/train_summary.txt",
                        help="Path to save training summary report")
    args = parser.parse_args()

    # -----------------------------
    # Load model
    # -----------------------------
    model = load_model(args.model_path)

    # -----------------------------
    # Load features
    # -----------------------------
    if args.data_path.endswith(".npy"):
        X = np.load(args.data_path).astype(np.float32)
        df = None
    elif args.data_path.endswith(".csv"):
        df = pd.read_csv(args.data_path)

        # Keep a copy of y_true if present
        y_true = df["avg_purchase_value"].values if "avg_purchase_value" in df.columns else None

        # Drop target from X
        if "avg_purchase_value" in df.columns:
            df = df.drop(columns=["avg_purchase_value"])

        # Force numeric conversion for all features
        df = df.apply(pd.to_numeric, errors="coerce").fillna(0)

        X = df.values.astype(np.float32)
    else:
        raise ValueError("Data file must be .npy or .csv")

    # -----------------------------
    # Predict
    # -----------------------------
    y_pred_log = model.predict(X)
    y_pred = np.expm1(y_pred_log)  # inverse log1p transform

    # -----------------------------
    # Save predictions
    # -----------------------------
    if args.predictions_output_path:
        os.makedirs(os.path.dirname(args.predictions_output_path), exist_ok=True)
        pd.DataFrame({"prediction": y_pred}).to_csv(args.predictions_output_path, index=False)
        print(f" Predictions saved to {args.predictions_output_path}")
    else:
        os.makedirs("results", exist_ok=True)
        np.save("results/predictions.npy", y_pred)
        print("Predictions saved to results/predictions.npy")

    # -----------------------------
    # Compute metrics if ground truth available
    # -----------------------------
    mse = None
    r2 = None
    if args.metrics_output_path and df is not None and "avg_purchase_value" in pd.read_csv(args.data_path).columns:
        y_true = pd.read_csv(args.data_path)["avg_purchase_value"].values
        y_true_log = np.log1p(y_true)

        mse = mean_squared_error(y_true_log, y_pred_log)
        r2 = r2_score(y_true_log, y_pred_log)

        os.makedirs(os.path.dirname(args.metrics_output_path), exist_ok=True)
        with open(args.metrics_output_path, "w") as f:
            f.write(f"Mean Squared Error (log): {mse:.4f}\n")
            f.write(f"R^2 Score (log): {r2:.4f}\n")

        print(f" Metrics saved to {args.metrics_output_path}")
    elif args.metrics_output_path:
        print("⚠️ No target column found in data; skipping metrics.")

    # -----------------------------
    # Write training summary
    # -----------------------------
    os.makedirs(os.path.dirname(args.summary_output_path), exist_ok=True)
    with open(args.summary_output_path, "w") as f:
        f.write("TRAINING SUMMARY\n")
        f.write("----\n")
        f.write(f"Data shape: {X.shape}\n")
        f.write(f"Predictions saved: {args.predictions_output_path or 'results/predictions.npy'}\n")

        if mse is not None and r2 is not None:
            f.write(f"Mean Squared Error (log): {mse:.4f}\n")
            f.write(f"R^2 Score (log): {r2:.4f}\n")
        else:
            f.write("Metrics: Skipped (no target column in data)\n")

        f.write("Sample predictions:\n")
        f.write(", ".join([f"{p:.2f}" for p in y_pred[:10]]) + "\n")

    print(f" Training summary saved to {args.summary_output_path}")


if __name__ == "__main__":
    main()
