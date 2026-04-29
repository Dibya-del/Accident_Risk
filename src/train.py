"""
train.py
--------
Trains multiple accident-severity models, compares them on the test set,
selects the best model based on weighted F1-score, and saves artifacts.
"""

import os
import time

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROCESSED_DATA_PATH = os.path.join("data", "processed", "accidents_processed.csv")
MODELS_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
FEATURE_NAMES_PATH = os.path.join(MODELS_DIR, "feature_names.pkl")
COMPARISON_PATH = os.path.join(MODELS_DIR, "model_comparison.csv")
BEST_MODEL_NAME_PATH = os.path.join(MODELS_DIR, "best_model_name.txt")
ALL_MODELS_DIR = os.path.join(MODELS_DIR, "all_models")

TARGET = "Severity"
TEST_SIZE = 0.2
RANDOM_STATE = 42
SAMPLE_SIZE = 1_000_000
INCLUDE_SLOW_MODELS = False


# ---------------------------------------------------------------------------
# Define models
# ---------------------------------------------------------------------------
def get_models() -> dict:
    """Return model names mapped to model instances."""
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softmax",
            num_class=4,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            num_class=4,
            objective="multiclass",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
    }

    if INCLUDE_SLOW_MODELS:
        models["KNN"] = KNeighborsClassifier(
            n_neighbors=7,
            weights="distance",
            n_jobs=-1,
        )
        models["SVM"] = SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            decision_function_shape="ovr",
            random_state=RANDOM_STATE,
        )

    return models


# ---------------------------------------------------------------------------
# Training pipeline
# ---------------------------------------------------------------------------
def train_all_models() -> pd.DataFrame:
    print("=" * 70)
    print("  MULTI-MODEL TRAINING PIPELINE")
    print("=" * 70)

    print("\n[train] Loading processed data ...")
    df = pd.read_csv(PROCESSED_DATA_PATH)
    print(f"[train] Data shape: {df.shape}")
    print(f"[train] Severity distribution:\n{df[TARGET].value_counts().sort_index()}\n")

    if len(df) > SAMPLE_SIZE:
        print(f"[train] Taking stratified sample of {SAMPLE_SIZE:,} rows ...")
        df, _ = train_test_split(
            df,
            train_size=SAMPLE_SIZE,
            random_state=RANDOM_STATE,
            stratify=df[TARGET],
        )
        df = df.reset_index(drop=True)
        print(f"[train] Sampled shape: {df.shape}")
        print(f"[train] Sampled severity distribution:\n{df[TARGET].value_counts().sort_index()}\n")

    X = df.drop(columns=[TARGET])
    y = df[TARGET] - 1  # Shift 1-4 to 0-3 for model training.
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"[train] Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("[train] Applying SMOTE for class balancing ...")
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=3)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
    print(f"[train] Resampled training size: {X_train_res.shape[0]}")
    print(f"[train] Resampled distribution:\n{pd.Series(y_train_res).value_counts().sort_index()}\n")

    models = get_models()
    results = []

    os.makedirs(ALL_MODELS_DIR, exist_ok=True)

    print("-" * 70)
    print(f"{'Model':<25} {'Accuracy':>10} {'F1 (weighted)':>15} {'Time (s)':>10}")
    print("-" * 70)

    for name, model in models.items():
        start_time = time.time()
        model.fit(X_train_res, y_train_res)
        train_time = time.time() - start_time

        y_pred = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        f1_w = f1_score(y_test, y_pred, average="weighted")

        results.append(
            {
                "Model": name,
                "Accuracy": round(acc, 4),
                "F1_Weighted": round(f1_w, 4),
                "Train_Time_Seconds": round(train_time, 2),
            }
        )

        print(f"{name:<25} {acc:>10.4f} {f1_w:>15.4f} {train_time:>10.2f}")

        model_file = os.path.join(ALL_MODELS_DIR, f"{name.replace(' ', '_').lower()}.pkl")
        joblib.dump(model, model_file)

    print("-" * 70)

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("F1_Weighted", ascending=False).reset_index(drop=True)

    print("\nMODEL COMPARISON (sorted by F1 Weighted):\n")
    print(results_df.to_string(index=False))

    best_row = results_df.iloc[0]
    best_model_name = best_row["Model"]
    print(f"\nBEST MODEL: {best_model_name}")
    print(f"   Accuracy:    {best_row['Accuracy']}")
    print(f"   F1 Weighted: {best_row['F1_Weighted']}")

    os.makedirs(MODELS_DIR, exist_ok=True)

    best_model_file = os.path.join(
        ALL_MODELS_DIR, f"{best_model_name.replace(' ', '_').lower()}.pkl"
    )
    best_model = joblib.load(best_model_file)

    joblib.dump(best_model, BEST_MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(feature_names, FEATURE_NAMES_PATH)
    results_df.to_csv(COMPARISON_PATH, index=False)

    with open(BEST_MODEL_NAME_PATH, "w", encoding="utf-8") as f:
        f.write(best_model_name)

    print(f"\n[train] Best model saved to   : {BEST_MODEL_PATH}")
    print(f"[train] Scaler saved to       : {SCALER_PATH}")
    print(f"[train] Feature names saved to: {FEATURE_NAMES_PATH}")
    print(f"[train] Comparison saved to   : {COMPARISON_PATH}")
    print(f"[train] All models saved to   : {ALL_MODELS_DIR}/")

    y_pred_best = best_model.predict(X_test_scaled)
    print(f"\nDETAILED REPORT - {best_model_name}:\n")
    print(
        classification_report(
            y_test + 1,
            y_pred_best + 1,
            labels=[1, 2, 3, 4],
            target_names=["Sev-1", "Sev-2", "Sev-3", "Sev-4"],
            zero_division=0,
        )
    )

    return results_df


if __name__ == "__main__":
    train_all_models()
