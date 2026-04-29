"""
predict.py
----------
Loads trained accident-severity models and provides prediction functions.

The current training pipeline uses severity classes 1-4. The best model is
used by default, but any saved model in models/all_models can be selected.
"""

import os

import joblib
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODELS_DIR = "models"
ALL_MODELS_DIR = os.path.join(MODELS_DIR, "all_models")

BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
FEATURE_NAMES_PATH = os.path.join(MODELS_DIR, "feature_names.pkl")
ENCODERS_PATH = os.path.join("data", "processed", "label_encoders.pkl")
BEST_MODEL_NAME_PATH = os.path.join(MODELS_DIR, "best_model_name.txt")

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "XGBoost": "xgboost.pkl",
    "LightGBM": "lightgbm.pkl",
    "KNN": "knn.pkl",
    "SVM": "svm.pkl",
}


# ---------------------------------------------------------------------------
# Lazy-loaded artifacts
# ---------------------------------------------------------------------------
_models_cache = {}
_scaler = None
_feature_names = None
_encoders = None
_best_name = None


def _load_common_artifacts() -> None:
    global _scaler, _feature_names, _encoders, _best_name

    if _scaler is None:
        _scaler = joblib.load(SCALER_PATH)
        _feature_names = joblib.load(FEATURE_NAMES_PATH)
        _encoders = joblib.load(ENCODERS_PATH)

        with open(BEST_MODEL_NAME_PATH, "r", encoding="utf-8") as f:
            _best_name = f.read().strip()


def get_best_model_name() -> str:
    """Return the model name selected as best during training."""
    _load_common_artifacts()
    return _best_name


def list_available_models() -> list:
    """Return model names that currently have saved model files."""
    available = []

    if os.path.exists(BEST_MODEL_PATH):
        available.append("Best Model")

    for model_name, file_name in MODEL_FILES.items():
        model_path = os.path.join(ALL_MODELS_DIR, file_name)
        if os.path.exists(model_path):
            available.append(model_name)

    return available


def _load_model(model_name: str | None = None):
    """Load the best model by default, or a specific saved model."""
    _load_common_artifacts()

    if model_name is None or model_name == "Best Model":
        cache_key = "Best Model"
        model_path = BEST_MODEL_PATH
    else:
        if model_name not in MODEL_FILES:
            valid_names = ", ".join(MODEL_FILES)
            raise ValueError(f"Unknown model '{model_name}'. Choose one of: {valid_names}")

        cache_key = model_name
        model_path = os.path.join(ALL_MODELS_DIR, MODEL_FILES[model_name])

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    if cache_key not in _models_cache:
        _models_cache[cache_key] = joblib.load(model_path)
        print(f"[predict] Loaded model: {cache_key}")

    return _models_cache[cache_key]


def _encode_weather_condition(weather_condition: str) -> int:
    """Encode Weather_Condition using the saved LabelEncoder."""
    wc_encoder = _encoders.get("Weather_Condition")

    if wc_encoder is None:
        raise KeyError("Weather_Condition encoder not found in label_encoders.pkl")

    if weather_condition in wc_encoder.classes_:
        return int(wc_encoder.transform([weather_condition])[0])

    fallback_class = wc_encoder.classes_[0]
    return int(wc_encoder.transform([fallback_class])[0])


def _get_time_period(hour: int) -> int:
    """Convert hour into the same time bucket used during preprocessing."""
    if 0 <= hour <= 6:
        return 0
    if 7 <= hour <= 12:
        return 1
    if 13 <= hour <= 18:
        return 2
    return 3


def predict_severity(
    temperature_f: float,
    humidity_pct: float,
    pressure_in: float,
    visibility_mi: float,
    wind_speed_mph: float,
    weather_condition: str,
    junction: bool,
    traffic_signal: bool,
    crossing: bool,
    stop: bool,
    railway: bool,
    hour: int,
    day_of_week: int,
    month: int,
    model_name: str | None = None,
) -> int:
    """
    Predict accident severity from 1 to 4.

    If model_name is not provided, the saved best model is used. You can pass
    a specific saved model name such as "XGBoost", "LightGBM",
    "Random Forest", or "Logistic Regression".
    """
    _load_common_artifacts()
    model = _load_model(model_name)

    if not 0 <= hour <= 23:
        raise ValueError("hour must be between 0 and 23")
    if not 0 <= day_of_week <= 6:
        raise ValueError("day_of_week must be between 0 and 6")
    if not 1 <= month <= 12:
        raise ValueError("month must be between 1 and 12")

    wc_encoded = _encode_weather_condition(weather_condition)
    is_weekend = 1 if day_of_week >= 5 else 0
    time_period = _get_time_period(hour)

    data = {
        "Temperature(F)": temperature_f,
        "Humidity(%)": humidity_pct,
        "Pressure(in)": pressure_in,
        "Visibility(mi)": visibility_mi,
        "Wind_Speed(mph)": wind_speed_mph,
        "Weather_Condition": wc_encoded,
        "Junction": int(junction),
        "Traffic_Signal": int(traffic_signal),
        "Crossing": int(crossing),
        "Stop": int(stop),
        "Railway": int(railway),
        "Hour": hour,
        "DayOfWeek": day_of_week,
        "Month": month,
        "Is_Weekend": is_weekend,
        "Time_Period": time_period,
    }

    df_input = pd.DataFrame([data])[_feature_names]
    X_scaled = _scaler.transform(df_input)

    pred = model.predict(X_scaled)[0]
    severity = int(pred) + 1  # Shift 0-3 back to 1-4.

    return severity


# ---------------------------------------------------------------------------
# CLI demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"\nBest model: {get_best_model_name()}")
    print(f"Available models: {', '.join(list_available_models())}\n")

    test_cases = [
        {
            "desc": "Clear morning, traffic signal",
            "params": dict(
                temperature_f=65.0,
                humidity_pct=58.0,
                pressure_in=29.7,
                visibility_mi=10.0,
                wind_speed_mph=8.0,
                weather_condition="Clear",
                junction=False,
                traffic_signal=True,
                crossing=False,
                stop=False,
                railway=False,
                hour=8,
                day_of_week=2,
                month=6,
            ),
        },
        {
            "desc": "Heavy rain, night, junction + crossing",
            "params": dict(
                temperature_f=40.0,
                humidity_pct=95.0,
                pressure_in=29.1,
                visibility_mi=2.0,
                wind_speed_mph=20.0,
                weather_condition="Heavy Rain",
                junction=True,
                traffic_signal=False,
                crossing=True,
                stop=False,
                railway=False,
                hour=23,
                day_of_week=5,
                month=12,
            ),
        },
        {
            "desc": "Fog, low visibility, railway crossing",
            "params": dict(
                temperature_f=32.0,
                humidity_pct=100.0,
                pressure_in=30.1,
                visibility_mi=0.5,
                wind_speed_mph=5.0,
                weather_condition="Fog",
                junction=False,
                traffic_signal=False,
                crossing=True,
                stop=True,
                railway=True,
                hour=6,
                day_of_week=0,
                month=1,
            ),
        },
    ]

    available_models = list_available_models()
    for test_case in test_cases:
        print(test_case["desc"])
        for model_choice in available_models:
            severity = predict_severity(**test_case["params"], model_name=model_choice)
            print(f"  {model_choice:<20} Severity: {severity}/4")
        print()
