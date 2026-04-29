"""
evaluate.py
-----------
Evaluates trained accident-severity models and generates:
  - model comparison chart
  - confusion matrix for the best model
  - feature-importance charts for tree-based models
  - confusion matrices for all saved models
"""

import math
import os

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROCESSED_DATA_PATH = os.path.join("data", "processed", "accidents_processed.csv")
MODELS_DIR = "models"
ALL_MODELS_DIR = os.path.join(MODELS_DIR, "all_models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
FEATURE_NAMES_PATH = os.path.join(MODELS_DIR, "feature_names.pkl")
BEST_MODEL_NAME_PATH = os.path.join(MODELS_DIR, "best_model_name.txt")
OUTPUT_DIR = "notebooks"

TARGET = "Severity"
TEST_SIZE = 0.2
RANDOM_STATE = 42
SAMPLE_SIZE = 1_000_000
CLASS_LABELS = [1, 2, 3, 4]
CLASS_NAMES = ["Sev-1", "Sev-2", "Sev-3", "Sev-4"]


def model_name_from_file(filename: str) -> str:
    return filename.replace(".pkl", "").replace("_", " ").title()


def load_evaluation_split() -> tuple:
    """Recreate the same sampled test split used by train.py."""
    print("[evaluate] Loading processed data ...")
    df = pd.read_csv(PROCESSED_DATA_PATH)
    print(f"[evaluate] Data shape: {df.shape}")

    if len(df) > SAMPLE_SIZE:
        print(f"[evaluate] Taking stratified sample of {SAMPLE_SIZE:,} rows ...")
        df, _ = train_test_split(
            df,
            train_size=SAMPLE_SIZE,
            random_state=RANDOM_STATE,
            stratify=df[TARGET],
        )
        df = df.reset_index(drop=True)
        print(f"[evaluate] Sampled shape: {df.shape}")

    X = df.drop(columns=[TARGET])
    y = df[TARGET] - 1

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return X_test, y_test


def evaluate_all() -> pd.DataFrame:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("[evaluate] Loading artifacts ...")
    scaler = joblib.load(SCALER_PATH)
    feature_names = joblib.load(FEATURE_NAMES_PATH)

    with open(BEST_MODEL_NAME_PATH, "r", encoding="utf-8") as f:
        best_model_name = f.read().strip()

    print(f"[evaluate] Best model: {best_model_name}")

    X_test, y_test = load_evaluation_split()
    X_test_scaled = scaler.transform(X_test)

    model_files = sorted(f for f in os.listdir(ALL_MODELS_DIR) if f.endswith(".pkl"))
    all_results = []
    predictions = {}

    for model_file in model_files:
        model = joblib.load(os.path.join(ALL_MODELS_DIR, model_file))
        y_pred = model.predict(X_test_scaled)
        name = model_name_from_file(model_file)

        predictions[name] = y_pred
        all_results.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "F1_Weighted": f1_score(y_test, y_pred, average="weighted"),
            }
        )

    results_df = pd.DataFrame(all_results).sort_values(
        "F1_Weighted",
        ascending=False,
    )

    print("\nALL MODELS EVALUATION:\n")
    print(results_df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    colors = [
        "#2ecc71" if model_name == best_model_name else "#3498db"
        for model_name in results_df["Model"]
    ]
    axes[0].barh(results_df["Model"], results_df["Accuracy"], color=colors, edgecolor="black")
    axes[0].set_xlabel("Accuracy", fontsize=12)
    axes[0].set_title("Model Comparison - Accuracy", fontsize=14, fontweight="bold")
    axes[0].set_xlim(0, 1)
    for i, value in enumerate(results_df["Accuracy"]):
        axes[0].text(value + 0.005, i, f"{value:.4f}", va="center", fontsize=10)

    axes[1].barh(results_df["Model"], results_df["F1_Weighted"], color=colors, edgecolor="black")
    axes[1].set_xlabel("F1 Score (Weighted)", fontsize=12)
    axes[1].set_title("Model Comparison - F1 Weighted", fontsize=14, fontweight="bold")
    axes[1].set_xlim(0, 1)
    for i, value in enumerate(results_df["F1_Weighted"]):
        axes[1].text(value + 0.005, i, f"{value:.4f}", va="center", fontsize=10)

    plt.tight_layout()
    comparison_path = os.path.join(OUTPUT_DIR, "model_comparison.png")
    plt.savefig(comparison_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[evaluate] Model comparison chart saved to {comparison_path}")

    best_model = joblib.load(BEST_MODEL_PATH)
    y_pred_best = best_model.predict(X_test_scaled)

    y_test_display = y_test + 1
    y_pred_display = y_pred_best + 1

    acc = accuracy_score(y_test, y_pred_best)
    f1_w = f1_score(y_test, y_pred_best, average="weighted")

    print(f"\n{'=' * 60}")
    print(f"  BEST MODEL: {best_model_name}")
    print(f"  Accuracy:      {acc:.4f}")
    print(f"  F1 (weighted): {f1_w:.4f}")
    print(f"{'=' * 60}")
    print("\nClassification Report (Severity 1-4):\n")
    print(
        classification_report(
            y_test_display,
            y_pred_display,
            labels=CLASS_LABELS,
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_test_display, y_pred_display, labels=CLASS_LABELS)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.title(f"Confusion Matrix - {best_model_name}", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix_best.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] Confusion matrix saved to {cm_path}")

    logistic_path = os.path.join(ALL_MODELS_DIR, "logistic_regression.pkl")
    if os.path.exists(logistic_path):
        logistic_model = joblib.load(logistic_path)
        if hasattr(logistic_model, "coef_"):
            coef_importance = pd.Series(
                abs(logistic_model.coef_).mean(axis=0),
                index=feature_names,
            ).sort_values(ascending=True)

            plt.figure(figsize=(10, 7))
            coef_importance.plot(kind="barh", color="steelblue", edgecolor="black")
            plt.title(
                "Coefficient Importance - Logistic Regression",
                fontsize=14,
                fontweight="bold",
            )
            plt.xlabel("Mean Absolute Coefficient")
            plt.tight_layout()
            lr_path = os.path.join(OUTPUT_DIR, "feature_importance_logistic_regression.png")
            plt.savefig(lr_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"[evaluate] Logistic regression coefficient importance saved to {lr_path}")

    tree_models = {
        "Random Forest": "random_forest.pkl",
        "Xgboost": "xgboost.pkl",
        "Lightgbm": "lightgbm.pkl",
    }

    for title_name, file_name in tree_models.items():
        model_path = os.path.join(ALL_MODELS_DIR, file_name)
        if not os.path.exists(model_path):
            continue

        model = joblib.load(model_path)
        if not hasattr(model, "feature_importances_"):
            continue

        importances = model.feature_importances_
        feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=True)

        plt.figure(figsize=(10, 7))
        feat_imp.plot(kind="barh", color="steelblue", edgecolor="black")
        plt.title(f"Feature Importance - {title_name}", fontsize=14, fontweight="bold")
        plt.xlabel("Importance")
        plt.tight_layout()
        fi_path = os.path.join(OUTPUT_DIR, f"feature_importance_{file_name.replace('.pkl', '')}.png")
        plt.savefig(fi_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[evaluate] Feature importance saved to {fi_path}")

    n_models = len(model_files)
    n_cols = 2
    n_rows = math.ceil(n_models / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 6 * n_rows))
    axes = axes.ravel() if hasattr(axes, "ravel") else [axes]

    for idx, model_file in enumerate(model_files):
        name = model_name_from_file(model_file)
        y_pred_display = predictions[name] + 1
        cm = confusion_matrix(y_test_display, y_pred_display, labels=CLASS_LABELS)

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["S1", "S2", "S3", "S4"],
            yticklabels=["S1", "S2", "S3", "S4"],
            ax=axes[idx],
        )
        acc_i = accuracy_score(y_test, predictions[name])
        axes[idx].set_title(f"{name}\nAcc: {acc_i:.4f}", fontsize=11, fontweight="bold")
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("Actual")

    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle("Confusion Matrices - All Models", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    all_cm_path = os.path.join(OUTPUT_DIR, "confusion_matrices_all.png")
    plt.savefig(all_cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[evaluate] All confusion matrices saved to {all_cm_path}")

    return results_df


if __name__ == "__main__":
    evaluate_all()
