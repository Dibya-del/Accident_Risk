"""
preprocess.py
-------------
Loads the raw US-Accidents CSV, selects the important predictors,
engineers time features from Start_Time, handles missing values,
encodes categorical variables, and saves the processed data.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RAW_DATA_PATH = os.path.join("data", "raw", "us_accidents.csv")
PROCESSED_DIR = os.path.join("data", "processed")
PROCESSED_DATA_PATH = os.path.join(PROCESSED_DIR, "accidents_processed.csv")
ENCODERS_PATH = os.path.join(PROCESSED_DIR, "label_encoders.pkl")

# Columns we care about (from the image)
WEATHER_COLS = [
    "Temperature(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Weather_Condition",
]

ROAD_COLS = [
    "Junction",
    "Traffic_Signal",
    "Crossing",
    "Stop",
    "Railway",
]

TIME_COL = "Start_Time"
TARGET = "Severity"

KEEP_COLS = [TIME_COL] + WEATHER_COLS + ROAD_COLS + [TARGET]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def load_raw_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw CSV and keep only relevant columns."""
    print(f"[preprocess] Loading raw data from {path} ...")
    df = pd.read_csv(path, usecols=KEEP_COLS, low_memory=False)
    print(f"[preprocess] Raw shape: {df.shape}")
    return df


def engineer_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract hour, day-of-week, month, and is_weekend from Start_Time."""
    print("[preprocess] Engineering time features ...")
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")

    df["Hour"] = df[TIME_COL].dt.hour
    df["DayOfWeek"] = df[TIME_COL].dt.dayofweek          # 0=Mon, 6=Sun
    df["Month"] = df[TIME_COL].dt.month
    df["Is_Weekend"] = (df["DayOfWeek"] >= 5).astype(int)

    # Create time-of-day buckets
    bins = [-1, 6, 12, 18, 24]
    labels = [0, 1, 2, 3]   # night, morning, afternoon, evening
    df["Time_Period"] = pd.cut(df["Hour"], bins=bins, labels=labels).astype(float)

    df.drop(columns=[TIME_COL], inplace=True)
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill or drop missing values."""
    print(f"[preprocess] Missing values before handling:\n{df.isnull().sum()}\n")

    # Numerical columns – fill with median
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    # Categorical columns – fill with mode
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])

    # Drop any remaining rows with NaN (safety net)
    df.dropna(inplace=True)
    print(f"[preprocess] Shape after missing-value handling: {df.shape}")
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode Weather_Condition and save encoder for inference."""
    encoders = {}
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        print(f"[preprocess] Encoded '{col}' – {len(le.classes_)} unique classes")

    # Persist encoders
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    joblib.dump(encoders, ENCODERS_PATH)
    print(f"[preprocess] Saved label encoders to {ENCODERS_PATH}")
    return df


def convert_booleans(df: pd.DataFrame) -> pd.DataFrame:
    """Convert boolean road-condition columns to int (0/1)."""
    for col in ROAD_COLS:
        if col in df.columns:
            df[col] = df[col].astype(int)
    return df


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def preprocess_pipeline(raw_path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """Run full preprocessing and save the result."""
    df = load_raw_data(raw_path)
    df = engineer_time_features(df)
    df = convert_booleans(df)
    df = handle_missing_values(df)
    df = encode_categoricals(df)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"[preprocess] Saved processed data to {PROCESSED_DATA_PATH}  |  shape={df.shape}")
    return df


if __name__ == "__main__":
    preprocess_pipeline()