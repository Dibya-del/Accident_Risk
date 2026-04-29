"""
main.py
-------
Streamlit web app for the Accident Risk project.

Run from the project root:
    streamlit run app/main.py
"""

import os
import sys

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.predict import (  # noqa: E402
    get_best_model_name,
    list_available_models,
    predict_severity,
)


MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
COMPARISON_PATH = os.path.join(MODELS_DIR, "model_comparison.csv")
ENCODERS_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "label_encoders.pkl")
NOTEBOOKS_DIR = os.path.join(PROJECT_ROOT, "notebooks")


SEVERITY_META = {
    1: {
        "label": "Low",
        "detail": "Minor predicted accident impact.",
        "color": "#2f855a",
    },
    2: {
        "label": "Moderate",
        "detail": "Common accident severity pattern in the training data.",
        "color": "#b7791f",
    },
    3: {
        "label": "High",
        "detail": "Higher-risk conditions detected.",
        "color": "#c05621",
    },
    4: {
        "label": "Severe",
        "detail": "Strongest severity class in this model setup.",
        "color": "#c53030",
    },
}


def load_weather_options() -> list[str]:
    """Read weather labels from the saved preprocessing encoder."""
    fallback = [
        "Clear",
        "Cloudy",
        "Overcast",
        "Rain",
        "Light Rain",
        "Heavy Rain",
        "Snow",
        "Fog",
        "Haze",
        "Thunderstorm",
    ]

    try:
        encoders = joblib.load(ENCODERS_PATH)
        weather_encoder = encoders.get("Weather_Condition")
        if weather_encoder is None:
            return fallback
        return sorted(str(item) for item in weather_encoder.classes_)
    except Exception:
        return fallback


def inject_theme(is_dark: bool) -> None:
    """Apply a soft responsive visual layer over Streamlit's default UI."""
    if is_dark:
        palette = {
            "bg": "#171412",
            "surface": "#211d1a",
            "surface_2": "#2b2521",
            "text": "#f7efe7",
            "muted": "#cdbfb3",
            "border": "#463c35",
            "accent": "#e8a15d",
            "accent_2": "#7fb7a3",
            "shadow": "rgba(0, 0, 0, 0.28)",
            "input": "#171412",
        }
    else:
        palette = {
            "bg": "#f4eadc",
            "surface": "#fff8ed",
            "surface_2": "#eadcc9",
            "text": "#2a221b",
            "muted": "#65574b",
            "border": "#bfae9b",
            "accent": "#a75f31",
            "accent_2": "#3f846f",
            "shadow": "rgba(74, 52, 31, 0.18)",
            "input": "#fffdf8",
        }

    st.markdown(
        f"""
        <style>
            :root {{
                --app-bg: {palette["bg"]};
                --surface: {palette["surface"]};
                --surface-2: {palette["surface_2"]};
                --text: {palette["text"]};
                --muted: {palette["muted"]};
                --border: {palette["border"]};
                --accent: {palette["accent"]};
                --accent-2: {palette["accent_2"]};
                --soft-shadow: {palette["shadow"]};
                --input-bg: {palette["input"]};
            }}

            .stApp {{
                background: var(--app-bg);
                color: var(--text);
            }}

            .block-container {{
                max-width: 1180px;
                padding-top: 2rem;
                padding-bottom: 3rem;
            }}

            h1, h2, h3, h4, h5, h6, p, label, span, div {{
                color: var(--text);
            }}

            [data-testid="stSidebar"] {{
                background: var(--surface);
                border-right: 1px solid var(--border);
            }}

            [data-testid="stSidebar"] * {{
                color: var(--text);
            }}

            .hero {{
                background: var(--surface);
                border: 1px solid var(--border);
                border-radius: 8px;
                box-shadow: 0 16px 50px var(--soft-shadow);
                padding: clamp(1.25rem, 3vw, 2rem);
                margin-bottom: 1rem;
            }}

            .hero-title {{
                font-size: clamp(2rem, 5vw, 3.65rem);
                line-height: 1.02;
                margin: 0 0 0.75rem;
                letter-spacing: 0;
            }}

            .hero-copy {{
                color: var(--muted);
                font-size: 1.05rem;
                max-width: 760px;
                margin: 0;
            }}

            .metric-strip {{
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 0.85rem;
                margin: 1rem 0 1.25rem;
            }}

            .soft-card, .result-card {{
                background: var(--surface);
                border: 1px solid var(--border);
                border-radius: 8px;
                box-shadow: 0 12px 34px var(--soft-shadow);
                padding: 1rem;
            }}

            .sidebar-name {{
                font-size: 1.15rem;
                font-weight: 800;
                margin: 0.25rem 0 1rem;
            }}

            .model-list {{
                margin: 0.35rem 0 0.2rem;
                padding-left: 1.1rem;
            }}

            .model-list li {{
                margin: 0.3rem 0;
                color: var(--text);
            }}

            .theme-dock-label {{
                border-top: 1px solid var(--border);
                margin-top: 1.25rem;
                padding-top: 1rem;
                color: var(--muted);
                font-size: 0.78rem;
                font-weight: 700;
                text-transform: uppercase;
            }}

            [data-testid="stSidebar"] [data-testid="stSegmentedControl"] {{
                background: #11161f;
                border: 1px solid #354052;
                border-radius: 8px;
                padding: 0.55rem;
                box-shadow: 0 16px 38px rgba(0, 0, 0, 0.22);
            }}

            [data-testid="stSidebar"] [data-testid="stSegmentedControl"] button {{
                min-height: 4.2rem;
                border-radius: 8px;
                color: #ffffff !important;
                font-weight: 700;
                line-height: 1.3;
                white-space: pre-line;
            }}

            [data-testid="stSidebar"] [data-testid="stSegmentedControl"] button p {{
                color: #ffffff !important;
                white-space: pre-line;
                text-align: center;
            }}

            [data-testid="stSidebar"] [data-testid="stSegmentedControl"] button[aria-pressed="true"] {{
                background: #3a4252;
                box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.08);
            }}

            .sun-choice {{
                position: relative;
                width: var(--sun-size);
                height: var(--sun-size);
                flex: 0 0 auto;
                margin: 0.1rem auto 0;
                transform: scale(1);
                transition: transform 260ms ease;
            }}

            .sun-choice.active {{
                transform: scale(1.16);
            }}

            .sun-choice-core {{
                position: absolute;
                width: 42%;
                height: 42%;
                left: 29%;
                top: 29%;
                border-radius: 999px;
                background: #8d8d8d;
                box-shadow: 0 0 0.55rem rgba(141, 141, 141, 0.55);
            }}

            .sun-choice-ray {{
                position: absolute;
                left: 48%;
                top: 4%;
                width: 4%;
                height: 22%;
                border-radius: 999px;
                background: #8d8d8d;
                transform-origin: 50% 210%;
                transition: height 320ms ease, opacity 320ms ease;
            }}

            .sun-choice-small .sun-choice-ray {{
                height: 14%;
                opacity: 0.78;
            }}

            .sun-choice-ray:nth-child(1) {{ transform: rotate(0deg); }}
            .sun-choice-ray:nth-child(2) {{ transform: rotate(45deg); }}
            .sun-choice-ray:nth-child(3) {{ transform: rotate(90deg); }}
            .sun-choice-ray:nth-child(4) {{ transform: rotate(135deg); }}
            .sun-choice-ray:nth-child(5) {{ transform: rotate(180deg); }}
            .sun-choice-ray:nth-child(6) {{ transform: rotate(225deg); }}
            .sun-choice-ray:nth-child(7) {{ transform: rotate(270deg); }}
            .sun-choice-ray:nth-child(8) {{ transform: rotate(315deg); }}

            .soft-card-title {{
                color: var(--muted);
                font-size: 0.82rem;
                text-transform: uppercase;
                margin-bottom: 0.35rem;
            }}

            .soft-card-value {{
                font-size: 1.35rem;
                font-weight: 700;
            }}

            .section-label {{
                color: var(--muted);
                font-weight: 700;
                text-transform: uppercase;
                font-size: 0.78rem;
                margin: 1.25rem 0 0.35rem;
            }}

            .result-card {{
                border-left: 6px solid var(--severity-color);
                margin-top: 1rem;
            }}

            .result-kicker {{
                color: var(--muted);
                font-weight: 700;
                text-transform: uppercase;
                font-size: 0.78rem;
            }}

            .result-main {{
                font-size: clamp(2rem, 7vw, 4rem);
                font-weight: 800;
                line-height: 1;
                margin-top: 0.3rem;
            }}

            .result-detail {{
                color: var(--muted);
                font-size: 1rem;
                margin-top: 0.55rem;
            }}

            .stButton > button {{
                border-radius: 8px;
                min-height: 3rem;
                font-weight: 700;
                background: var(--accent);
                border: 1px solid var(--accent);
                color: #fff !important;
            }}

            .stButton > button:hover {{
                background: var(--accent-2);
                border-color: var(--accent-2);
                color: #fff !important;
            }}

            .stFormSubmitButton > button {{
                border-radius: 8px;
                min-height: 3rem;
                font-weight: 800;
                background: var(--accent);
                border: 1px solid var(--accent);
                color: #fff !important;
            }}

            .stFormSubmitButton > button p,
            .stFormSubmitButton > button span {{
                color: #fff !important;
            }}

            .stFormSubmitButton > button:hover {{
                background: var(--accent-2);
                border-color: var(--accent-2);
                color: #fff !important;
            }}

            [data-baseweb="input"] input,
            [data-baseweb="select"] > div,
            [data-baseweb="textarea"] textarea {{
                background: var(--input-bg);
                border-color: var(--border);
            }}

            div[data-testid="stDataFrame"],
            div[data-testid="stImage"],
            div[data-testid="stExpander"] {{
                border-radius: 8px;
            }}

            @media (max-width: 760px) {{
                .block-container {{
                    padding-left: 1rem;
                    padding-right: 1rem;
                }}

                .metric-strip {{
                    grid-template-columns: 1fr;
                }}

                .hero {{
                    padding: 1.1rem;
                }}
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def sun_icon(size_rem: float, is_active: bool, is_small: bool = False) -> str:
    active_class = "active" if is_active else ""
    small_class = "sun-choice-small" if is_small else ""
    return f"""
    <div class="sun-choice {active_class} {small_class}" style="--sun-size: {size_rem}rem;">
        <span class="sun-choice-ray"></span>
        <span class="sun-choice-ray"></span>
        <span class="sun-choice-ray"></span>
        <span class="sun-choice-ray"></span>
        <span class="sun-choice-ray"></span>
        <span class="sun-choice-ray"></span>
        <span class="sun-choice-ray"></span>
        <span class="sun-choice-ray"></span>
        <span class="sun-choice-core"></span>
    </div>
    """


def severity_result_card(severity: int, selected_model: str) -> None:
    meta = SEVERITY_META[severity]
    st.markdown(
        f"""
        <div class="result-card" style="--severity-color: {meta["color"]};">
            <div class="result-kicker">Predicted accident severity</div>
            <div class="result-main">Severity {severity}/4</div>
            <div class="result-detail">
                {meta["label"]}: {meta["detail"]}<br>
                Prediction source: <strong>{selected_model}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(severity / 4)


def show_chart(path: str, caption: str) -> None:
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)
    else:
        st.info(f"Missing chart: {os.path.basename(path)}")


st.set_page_config(
    page_title="Accident Risk Predictor",
    page_icon="AR",
    layout="wide",
    initial_sidebar_state="expanded",
)


if "user_name" not in st.session_state:
    st.session_state.user_name = ""


@st.dialog("Welcome")
def ask_user_name() -> None:
    with st.form("name_form"):
        entered_name = st.text_input("What should we call you?", placeholder="Enter your name")
        submitted_name = st.form_submit_button("Continue", use_container_width=True)

    if submitted_name:
        clean_name = entered_name.strip()
        if clean_name:
            st.session_state.user_name = clean_name
            st.rerun()
        st.warning("Please enter your name to continue.")


if not st.session_state.user_name:
    ask_user_name()
    st.stop()


with st.sidebar:
    st.markdown(
        f'<div class="sidebar-name">Welcome, {st.session_state.user_name}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Model Status")
    try:
        best_model = get_best_model_name()
        st.success(f"Best model: {best_model}")
    except Exception as exc:
        best_model = "Unavailable"
        st.warning(f"Training artifacts unavailable: {exc}")

    available_models = list_available_models()
    if available_models:
        st.caption("Available prediction models")
        model_items = "".join(f"<li>{model}</li>" for model in available_models)
        st.markdown(f'<ul class="model-list">{model_items}</ul>', unsafe_allow_html=True)
    else:
        st.error("No saved model files were found.")

    st.divider()
    st.caption("Current setup")
    st.write("Severity scale: 1 to 4")
    st.write("Trained on US_ACCIDENTS")
    st.write("Evaluation: sampled test split")

    st.markdown('<div class="theme-dock-label">Theme</div>', unsafe_allow_html=True)
    theme_mode = st.segmented_control(
        "Theme",
        ["System", "Light", "Dark"],
        default="System",
        format_func={
            "System": "◐\nSystem",
            "Light": "☼\nLight",
            "Dark": "☾\nDark",
        }.get,
        label_visibility="collapsed",
        key="theme_mode",
    )
    is_dark = theme_mode == "Dark"

    inject_theme(is_dark)


st.markdown(
    """
    <section class="hero">
        <h1 class="hero-title">Accident Risk Predictor</h1>
        <p class="hero-copy">
            Estimate traffic accident severity from weather, time, and road-condition signals.
            Choose the best saved model or compare predictions from any available trained model.
        </p>
    </section>
    """,
    unsafe_allow_html=True,
)


comparison_df = None
if os.path.exists(COMPARISON_PATH):
    comparison_df = pd.read_csv(COMPARISON_PATH)

best_score = "Ready"
best_f1 = "N/A"
if comparison_df is not None and not comparison_df.empty:
    best_row = comparison_df.sort_values("F1_Weighted", ascending=False).iloc[0]
    best_score = f"{best_row['Accuracy']:.4f}"
    best_f1 = f"{best_row['F1_Weighted']:.4f}"

st.markdown(
    f"""
    <div class="metric-strip">
        <div class="soft-card">
            <div class="soft-card-title">Best Model</div>
            <div class="soft-card-value">{best_model}</div>
        </div>
        <div class="soft-card">
            <div class="soft-card-title">Accuracy</div>
            <div class="soft-card-value">{best_score}</div>
        </div>
        <div class="soft-card">
            <div class="soft-card-title">Weighted F1</div>
            <div class="soft-card-value">{best_f1}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


predict_tab, insights_tab = st.tabs(["Predict", "Model Insights"])

with predict_tab:
    weather_options = load_weather_options()
    default_weather_index = weather_options.index("Clear") if "Clear" in weather_options else 0

    model_options = available_models or ["Best Model"]

    st.markdown('<div class="section-label">Prediction Controls</div>', unsafe_allow_html=True)
    selected_model = st.selectbox(
        "Prediction model",
        model_options,
        index=0,
        help="Best Model uses the model saved as models/best_model.pkl.",
    )

    with st.form("prediction_form"):
        time_col, weather_col, road_col = st.columns(3)

        with time_col:
            st.markdown("#### Time")
            time_options = [
                (hour_12, minute)
                for hour_12 in range(1, 13)
                for minute in (0, 30)
            ]
            time_input_col, period_col = st.columns([2, 1])
            with time_input_col:
                selected_time = st.selectbox(
                    "Time of the day",
                    time_options,
                    index=14,
                    format_func=lambda value: f"{value[0]}:{value[1]:02d}",
                )
            with period_col:
                am_pm = st.selectbox("AM/PM", ["AM", "PM"], index=0)

            hour_12, minute = selected_time
            if am_pm == "AM":
                hour = 0 if hour_12 == 12 else hour_12
            else:
                hour = 12 if hour_12 == 12 else hour_12 + 12

            time_display = f"{hour_12}:{minute:02d} {am_pm}"
            day_of_week = st.selectbox(
                "Day of week",
                options=list(range(7)),
                format_func=lambda value: [
                    "Monday",
                    "Tuesday",
                    "Wednesday",
                    "Thursday",
                    "Friday",
                    "Saturday",
                    "Sunday",
                ][value],
                index=2,
            )
            month = st.slider("Month", min_value=1, max_value=12, value=6)

        with weather_col:
            st.markdown("#### Weather")
            temperature_f = st.number_input("Temperature (F)", value=65.0, step=1.0)
            humidity_pct = st.number_input("Humidity (%)", 0.0, 100.0, 58.0, 1.0)
            pressure_in = st.number_input("Pressure (in)", value=29.70, step=0.01)
            visibility_mi = st.number_input("Visibility (mi)", 0.0, 100.0, 10.0, 0.5)
            wind_speed_mph = st.number_input("Wind speed (mph)", 0.0, 200.0, 8.0, 1.0)
            weather_condition = st.selectbox(
                "Weather condition",
                weather_options,
                index=default_weather_index,
            )

        with road_col:
            st.markdown("#### Road")
            junction = st.toggle("Junction nearby")
            traffic_signal = st.toggle("Traffic signal nearby", value=True)
            crossing = st.toggle("Crossing nearby")
            stop = st.toggle("Stop sign nearby")
            railway = st.toggle("Railway nearby")

        submitted = st.form_submit_button("Predict Severity", use_container_width=True)

    if submitted:
        try:
            severity = predict_severity(
                temperature_f=temperature_f,
                humidity_pct=humidity_pct,
                pressure_in=pressure_in,
                visibility_mi=visibility_mi,
                wind_speed_mph=wind_speed_mph,
                weather_condition=weather_condition,
                junction=junction,
                traffic_signal=traffic_signal,
                crossing=crossing,
                stop=stop,
                railway=railway,
                hour=hour,
                day_of_week=day_of_week,
                month=month,
                model_name=selected_model,
            )
            severity_result_card(severity, selected_model)

            with st.expander("Input summary", expanded=False):
                summary_df = pd.DataFrame(
                    {
                        "Feature": [
                            "Model",
                            "Time of the day",
                            "Hour Extracted",
                            "Day of Week",
                            "Month",
                            "Temperature (F)",
                            "Humidity (%)",
                            "Pressure (in)",
                            "Visibility (mi)",
                            "Wind Speed (mph)",
                            "Weather Condition",
                            "Junction",
                            "Traffic Signal",
                            "Crossing",
                            "Stop",
                            "Railway",
                        ],
                        "Value": [
                            selected_model,
                            time_display,
                            hour,
                            day_of_week,
                            month,
                            temperature_f,
                            humidity_pct,
                            pressure_in,
                            visibility_mi,
                            wind_speed_mph,
                            weather_condition,
                            junction,
                            traffic_signal,
                            crossing,
                            stop,
                            railway,
                        ],
                    }
                )
                st.dataframe(summary_df, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


with insights_tab:
    st.markdown('<div class="section-label">Model Results</div>', unsafe_allow_html=True)

    if comparison_df is not None:
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)
    else:
        st.info("Run train.py first to create models/model_comparison.csv.")

    chart_tab, matrix_tab, importance_tab = st.tabs(
        ["Comparison", "Confusion Matrices", "Feature Importance"]
    )

    with chart_tab:
        show_chart(os.path.join(NOTEBOOKS_DIR, "model_comparison.png"), "Model comparison")

    with matrix_tab:
        matrix_col_1, matrix_col_2 = st.columns(2)
        with matrix_col_1:
            show_chart(
                os.path.join(NOTEBOOKS_DIR, "confusion_matrix_best.png"),
                "Best model confusion matrix",
            )
        with matrix_col_2:
            show_chart(
                os.path.join(NOTEBOOKS_DIR, "confusion_matrices_all.png"),
                "All model confusion matrices",
            )

    with importance_tab:
        imp_col_1, imp_col_2 = st.columns(2)
        with imp_col_1:
            show_chart(
                os.path.join(NOTEBOOKS_DIR, "feature_importance_logistic_regression.png"),
                "Logistic Regression coefficient importance",
            )
            show_chart(
                os.path.join(NOTEBOOKS_DIR, "feature_importance_lightgbm.png"),
                "LightGBM feature importance",
            )
        with imp_col_2:
            show_chart(
                os.path.join(NOTEBOOKS_DIR, "feature_importance_xgboost.png"),
                "XGBoost feature importance",
            )
            show_chart(
                os.path.join(NOTEBOOKS_DIR, "feature_importance_random_forest.png"),
                "Random Forest feature importance",
            )
