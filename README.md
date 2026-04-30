# Accident Risk Prediction System

A machine learning project for predicting traffic accident severity from weather, road-condition, and time-based features using the US Accidents dataset.

The project includes a complete workflow:

- data preprocessing
- model training
- model evaluation
- prediction utilities
- a responsive Streamlit web app

The current model setup predicts severity on a scale of `1` to `4`.

## Project Structure

```text
Accident_Risk/
|-- app/
|   |-- main.py
|-- data/
|   |-- raw/
|   |   |-- us_accidents.csv
|   |-- processed/
|   |   |-- accidents_processed.csv
|   |   |-- label_encoders.pkl
|-- models/
|   |-- all_models/
|   |   |-- logistic_regression.pkl
|   |   |-- random_forest.pkl
|   |   |-- xgboost.pkl
|   |   |-- lightgbm.pkl
|   |-- best_model.pkl
|   |-- best_model_name.txt
|   |-- scaler.pkl
|   |-- feature_names.pkl
|   |-- model_comparison.csv
|-- notebooks/
|   |-- model_comparison.png
|   |-- confusion_matrix_best.png
|   |-- confusion_matrices_all.png
|   |-- feature_importance_logistic_regression.png
|   |-- feature_importance_random_forest.png
|   |-- feature_importance_xgboost.png
|   |-- feature_importance_lightgbm.png
|-- src/
|   |-- preprocess.py
|   |-- train.py
|   |-- evaluate.py
|   |-- predict.py
|-- requirements.txt
|-- README.md
```

## Dataset

This project uses the US Accidents dataset from Kaggle:

[US Accidents Dataset](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents)

Place the raw CSV here:

```text
data/raw/us_accidents.csv
```

The preprocessing script selects weather, road, time, and severity columns from the dataset.

## Features Used

Weather features:

- `Temperature(F)`
- `Humidity(%)`
- `Pressure(in)`
- `Visibility(mi)`
- `Wind_Speed(mph)`
- `Weather_Condition`

Road-condition features:

- `Junction`
- `Traffic_Signal`
- `Crossing`
- `Stop`
- `Railway`

Time features:

- `Hour`
- `DayOfWeek`
- `Month`
- `Is_Weekend`
- `Time_Period`

Target:

- `Severity`

## Setup

Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\activate
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## 1. Preprocess Data

Run:

```powershell
python src\preprocess.py
```

This creates:

```text
data/processed/accidents_processed.csv
data/processed/label_encoders.pkl
```

The preprocessing step:

- loads the raw CSV
- selects important columns
- extracts time features from `Start_Time`
- fills missing values
- converts boolean road features to `0/1`
- label-encodes categorical columns
- saves the processed dataset

## 2. Train Models

Run:

```powershell
python src\train.py
```

The training script uses a `1,000,000` row stratified sample from the processed dataset. Stratified sampling keeps the severity-class distribution balanced with respect to the original dataset.

The following models are trained:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM

KNN and SVM are excluded from the current full run because they are too slow for the large SMOTE-resampled dataset.

Training uses:

- train/test split
- feature scaling with `StandardScaler`
- class balancing with `SMOTE`
- weighted F1-score for best-model selection

Saved outputs:

```text
models/best_model.pkl
models/best_model_name.txt
models/scaler.pkl
models/feature_names.pkl
models/model_comparison.csv
models/all_models/
```

## Model Results

| Model | Accuracy | Weighted F1 | Training Time |
|---|---:|---:|---:|
| XGBoost | 0.7764 | 0.7447 | 180.87 sec |
| LightGBM | 0.7859 | 0.7385 | 64.25 sec |
| Random Forest | 0.6277 | 0.6772 | 274.48 sec |
| Logistic Regression | 0.2738 | 0.3403 | 7.36 sec |

Best model by weighted F1-score:

```text
XGBoost
```

## 3. Evaluate Models

Run:

```powershell
python src\evaluate.py
```

This evaluates the saved models and generates plots in the `notebooks/` folder:

```text
notebooks/model_comparison.png
notebooks/confusion_matrix_best.png
notebooks/confusion_matrices_all.png
notebooks/feature_importance_logistic_regression.png
notebooks/feature_importance_random_forest.png
notebooks/feature_importance_xgboost.png
notebooks/feature_importance_lightgbm.png
```

For Logistic Regression, the project uses coefficient importance instead of tree-based feature importance.

## 4. Run Predictions

Run:

```powershell
python src\predict.py
```

The prediction module:

- loads the best model by default
- can also use any saved model from `models/all_models`
- encodes weather conditions using the saved encoder
- recreates time-based features
- returns severity from `1` to `4`

Example model choices:

```text
Best Model
Logistic Regression
Random Forest
XGBoost
LightGBM
```

## 5. Run Streamlit App

Run from the project root:

```powershell
streamlit run app\main.py
```

or:

```powershell
.\venv\Scripts\python.exe -m streamlit run app\main.py
```

The app includes:

- a startup name dialog
- model status sidebar
- available model list
- System/Light/Dark theme selector
- model selection for prediction
- time input with AM/PM selection
- weather and road-condition inputs
- prediction result card
- model comparison table
- confusion matrix charts
- feature-importance charts

## Deployment

This repository is prepared for Streamlit Community Cloud deployment.

The deployed app uses the saved best model artifacts:

```text
models/best_model.pkl
models/best_model_name.txt
models/scaler.pkl
models/feature_names.pkl
models/model_comparison.csv
data/processed/label_encoders.pkl
```

Large files are intentionally not committed:

```text
data/raw/us_accidents.csv
data/processed/accidents_processed.csv
models/all_models/
venv/
```

To deploy:

1. Open [Streamlit Community Cloud](https://share.streamlit.io/)
2. Sign in with GitHub
3. Choose this repository
4. Set the main file path to:

```text
app/main.py
```

5. Deploy the app

The deployed app will use `models/best_model.pkl` for predictions. Locally, if additional model files exist inside `models/all_models/`, the app can also show those as selectable prediction models.

## Important Notes

Do not run the Streamlit app with:

```powershell
python app\main.py
```

Streamlit apps must be started with `streamlit run`.

The correct command is:

```powershell
streamlit run app\main.py
```

## Current Best Model

```text
XGBoost
```

Final weighted F1-score:

```text
0.7447
```

Final accuracy:

```text
0.7764
```
