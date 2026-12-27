"""
CardioCheck: Heart Disease Risk Screening Assistant
Machine Learning - Assignment 3 / CCP Project

app.py
------
Step 6 of the brief: a simple web interface so that a non-programmer can
use the model.

Run it with:   streamlit run app.py
"""

import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from train_models import (
    FEATURES,
    MODEL_FILE,
    compute_metrics,
    predict_with_threshold,
    train_everything,
)

DISCLAIMER = "This tool is for education only and is not a medical diagnosis."

# Human-readable choices for the coded features. Each label maps to the
# number the dataset uses for it.
SEX = {"Male": 1, "Female": 0}
CHEST_PAIN = {
    "1 - Typical angina": 1,
    "2 - Atypical angina": 2,
    "3 - Non-anginal pain": 3,
    "4 - Asymptomatic": 4,
}
YES_NO = {"No": 0, "Yes": 1}
REST_ECG = {
    "0 - Normal": 0,
    "1 - ST-T wave abnormality": 1,
    "2 - Left ventricular hypertrophy": 2,
}
SLOPE = {"1 - Upsloping": 1, "2 - Flat": 2, "3 - Downsloping": 3}
THAL = {"3 - Normal": 3, "6 - Fixed defect": 6, "7 - Reversible defect": 7}

# Ready-made patients so the app can be demonstrated quickly.
# The values use the same codes as the dataset.
EXAMPLES = {
    "Typical values": {
        "age": 54, "sex": 1, "cp": 4, "trestbps": 130, "chol": 240, "fbs": 0,
        "restecg": 0, "thalach": 150, "exang": 0, "oldpeak": 1.0, "slope": 1,
        "ca": 0, "thal": 3,
    },
    "Example: lower-risk patient": {
        "age": 42, "sex": 0, "cp": 3, "trestbps": 120, "chol": 210, "fbs": 0,
        "restecg": 0, "thalach": 172, "exang": 0, "oldpeak": 0.0, "slope": 1,
        "ca": 0, "thal": 3,
    },
    "Example: higher-risk patient": {
        "age": 63, "sex": 1, "cp": 4, "trestbps": 145, "chol": 280, "fbs": 0,
        "restecg": 2, "thalach": 120, "exang": 1, "oldpeak": 2.5, "slope": 2,
        "ca": 2, "thal": 7,
    },
}

AUTHOR = "Hidayatullah (B24F0050AI099), BS AI F24 Red"


# --------------------------------------------------------------------------
# Load the trained models (train them first if the saved file is missing)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training the models, this takes a few seconds...")
def load_results():
    try:
        return joblib.load(MODEL_FILE)
    except Exception:
        # No saved model yet (or it was saved by a different library version).
        results = train_everything(make_plots=False, verbose=False, reuse_tuning=True)
        MODEL_FILE.parent.mkdir(exist_ok=True)
        joblib.dump(results, MODEL_FILE)
        return results


# --------------------------------------------------------------------------
# Look and feel: neumorphic (soft UI) styling
# --------------------------------------------------------------------------
def apply_style():
    st.markdown(
        """
        <style>
        :root {
            --bg: #e4e9f0; --light: #ffffff; --dark: #c2c9d6;
            --text: #2d3748; --muted: #6b7686;
            --blue: #4a6fa5; --green: #2f8f83; --red: #d0544c;
            --raised: 8px 8px 16px var(--dark), -8px -8px 16px var(--light);
            --raised-small: 4px 4px 9px var(--dark), -4px -4px 9px var(--light);
            --pressed: inset 4px 4px 9px var(--dark), inset -4px -4px 9px var(--light);
        }
        .stApp, [data-testid="stSidebar"], [data-testid="stHeader"] {
            background: var(--bg); color: var(--text);
        }
        [data-testid="stSidebar"] { box-shadow: 6px 0 16px var(--dark); }
        .block-container { padding-top: 3.6rem; max-width: 1200px; }

        /* Raised cards: forms, metrics and our own HTML cards */
        [data-testid="stForm"], [data-testid="stMetric"], .cc-card {
            background: var(--bg); border: none; border-radius: 22px;
            box-shadow: var(--raised); padding: 1.3rem 1.5rem;
        }
        [data-testid="stMetric"] { text-align: center; }
        [data-testid="stMetricLabel"] { justify-content: center; color: var(--muted); }
        [data-testid="stMetricValue"] { color: var(--blue); font-weight: 700; }

        /* Buttons */
        .stButton > button, .stFormSubmitButton > button {
            background: var(--bg); color: var(--blue); font-weight: 700;
            border: none; border-radius: 16px; padding: 0.65rem 1.6rem;
            box-shadow: var(--raised-small); transition: box-shadow 0.15s ease;
        }
        .stButton > button:hover, .stFormSubmitButton > button:hover {
            color: var(--blue); border: none;
        }
        .stButton > button:active, .stFormSubmitButton > button:active {
            box-shadow: var(--pressed); background: var(--bg); color: var(--blue);
        }

        /* Input boxes look pressed into the surface */
        [data-testid="stSelectbox"] [role="group"], [data-baseweb="select"] > div {
            background: var(--bg) !important; border: none !important;
            border-radius: 14px !important; box-shadow: var(--pressed);
        }
        [data-testid="stSelectbox"] input { background: transparent !important; }

        /* Tabs */
        .stTabs [role="tablist"] {
            gap: 0.9rem; padding: 0.6rem 0.5rem 1.1rem; border: none !important;
            box-shadow: none !important;
        }
        .stTabs [role="tab"] {
            background: var(--bg); border: none !important; border-radius: 14px;
            padding: 0.55rem 1.3rem; height: auto; box-shadow: var(--raised-small);
            color: var(--muted); font-weight: 600;
        }
        .stTabs [role="tab"][aria-selected="true"] {
            box-shadow: var(--pressed); color: var(--blue);
        }
        .stTabs .react-aria-SelectionIndicator, .stTabs [role="tablist"]::after,
        .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {
            display: none !important;
        }

        /* Our own HTML blocks */
        .cc-title {
            font-size: 2.6rem; font-weight: 800; line-height: 1.2; color: var(--text);
        }
        .cc-subtitle { color: var(--muted); font-size: 1.1rem; margin: 0.1rem 0 1.2rem; }
        .cc-warning {
            border-radius: 16px; box-shadow: var(--pressed); padding: 0.8rem 1.2rem;
            color: var(--red); font-weight: 700; margin-bottom: 1.1rem;
        }
        .cc-result-label { font-size: 2.1rem; font-weight: 800; margin: 0.2rem 0; }
        .cc-low { color: var(--green); } .cc-high { color: var(--red); }
        .cc-muted { color: var(--muted); font-size: 0.92rem; }
        .cc-track {
            position: relative; height: 18px; border-radius: 9px;
            box-shadow: var(--pressed); margin: 1rem 0 0.4rem;
        }
        .cc-fill { height: 100%; border-radius: 9px; }
        .cc-marker {
            position: absolute; top: -5px; width: 3px; height: 28px;
            background: var(--text); border-radius: 2px;
        }
        .cc-matrix {
            display: grid; grid-template-columns: 1.1fr 1fr 1fr; gap: 0.9rem;
            align-items: center; text-align: center;
        }
        .cc-cell { border-radius: 16px; box-shadow: var(--pressed); padding: 1rem 0.4rem; }
        .cc-cell b { font-size: 1.7rem; display: block; color: var(--text); }
        .cc-head { color: var(--muted); font-weight: 700; font-size: 0.9rem; }
        .cc-footer {
            text-align: center; color: var(--muted); font-size: 0.85rem;
            margin-top: 2.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Small helpers that draw one part of the page each
# --------------------------------------------------------------------------
def position(options, code):
    """Position of a dataset code inside a label-to-code dictionary."""
    return list(options.values()).index(code)


def clear_result():
    """Forget the last prediction when a different example is chosen."""
    st.session_state.pop("patient", None)


def patient_form():
    """Inputs for the 13 features. Returns a one-row DataFrame after 'Predict'."""
    example = st.selectbox("Start from", list(EXAMPLES), on_change=clear_result)
    start = EXAMPLES[example]

    def key(name):
        # A different key for every example makes the inputs reset to its values.
        return f"{example}-{name}"

    with st.form("patient_form"):
        st.subheader("Patient details")
        left, middle, right = st.columns(3, gap="large")

        with left:
            age = st.slider("Age (years)", 20, 90, start["age"], key=key("age"))
            sex = st.selectbox("Sex", list(SEX), position(SEX, start["sex"]), key=key("sex"))
            cp = st.selectbox("Chest pain type (cp)", list(CHEST_PAIN),
                              position(CHEST_PAIN, start["cp"]), key=key("cp"))
            trestbps = st.slider("Resting blood pressure (mm Hg)", 80, 220,
                                 start["trestbps"], key=key("trestbps"))
            chol = st.slider("Cholesterol (mg/dl)", 100, 600, start["chol"], key=key("chol"))

        with middle:
            fbs = st.selectbox("Fasting blood sugar above 120 mg/dl (fbs)", list(YES_NO),
                               position(YES_NO, start["fbs"]), key=key("fbs"))
            restecg = st.selectbox("Resting ECG result (restecg)", list(REST_ECG),
                                   position(REST_ECG, start["restecg"]), key=key("restecg"))
            thalach = st.slider("Maximum heart rate achieved (thalach)", 60, 220,
                                start["thalach"], key=key("thalach"))
            exang = st.selectbox("Chest pain during exercise (exang)", list(YES_NO),
                                 position(YES_NO, start["exang"]), key=key("exang"))

        with right:
            oldpeak = st.slider("ST depression caused by exercise (oldpeak)", 0.0, 6.5,
                                start["oldpeak"], 0.1, key=key("oldpeak"))
            slope = st.selectbox("Slope of the peak exercise ST segment", list(SLOPE),
                                 position(SLOPE, start["slope"]), key=key("slope"))
            ca = st.selectbox("Major vessels coloured by fluoroscopy (ca)", [0, 1, 2, 3],
                              start["ca"], key=key("ca"))
            thal = st.selectbox("Thalassemia (thal)", list(THAL),
                                position(THAL, start["thal"]), key=key("thal"))

        submitted = st.form_submit_button("Predict")

    if submitted:
        st.session_state["patient"] = {
            "age": age, "sex": SEX[sex], "cp": CHEST_PAIN[cp], "trestbps": trestbps,
            "chol": chol, "fbs": YES_NO[fbs], "restecg": REST_ECG[restecg],
            "thalach": thalach, "exang": YES_NO[exang], "oldpeak": oldpeak,
            "slope": SLOPE[slope], "ca": ca, "thal": THAL[thal],
        }

    if "patient" not in st.session_state:
        return None
    # The column order must match the order used in training.
    return pd.DataFrame([st.session_state["patient"]])[FEATURES]


def show_prediction(pipeline, patient, threshold, model_name):
    """The 'Low risk' / 'High risk' card with the probability."""
    label, probability = predict_with_threshold(pipeline, patient, threshold)
    probability = float(probability[0])
    high = bool(label[0])
    css = "cc-high" if high else "cc-low"
    colour = "var(--red)" if high else "var(--green)"
    st.markdown(
        f"""
        <div class="cc-card">
            <div class="cc-muted">Predicted by {model_name}</div>
            <div class="cc-result-label {css}">{"High risk" if high else "Low risk"}</div>
            <div>Probability of heart disease: <b>{probability:.1%}</b></div>
            <div class="cc-track">
                <div class="cc-fill" style="width:{probability:.1%}; background:{colour};"></div>
                <div class="cc-marker" style="left:{threshold:.0%};"></div>
            </div>
            <div class="cc-muted">The dark line is the decision threshold ({threshold:.2f}).
            A probability at or above it is shown as high risk.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_all_models(pipelines, patient, threshold):
    """A second opinion: what every trained model says about this patient."""
    rows = []
    for name, pipeline in pipelines.items():
        label, probability = predict_with_threshold(pipeline, patient, threshold)
        rows.append({
            "Model": name,
            "Probability of disease": f"{probability[0]:.1%}",
            "Result": "High risk" if label[0] else "Low risk",
        })
    st.dataframe(pd.DataFrame(rows).set_index("Model"))


def show_metrics(metrics):
    """Accuracy, precision, recall and F1 as four tiles."""
    for column, (name, value) in zip(st.columns(4), metrics.items()):
        column.metric(name, f"{value:.1%}")


def show_confusion_matrix(matrix):
    tn, fp, fn, tp = matrix.ravel()
    st.markdown(
        f"""
        <div class="cc-card"><div class="cc-matrix">
            <div></div>
            <div class="cc-head">Predicted: no disease</div>
            <div class="cc-head">Predicted: disease</div>
            <div class="cc-head">Actual: no disease</div>
            <div class="cc-cell"><b>{tn}</b>True negatives</div>
            <div class="cc-cell"><b>{fp}</b>False positives</div>
            <div class="cc-head">Actual: disease</div>
            <div class="cc-cell"><b class="cc-high">{fn}</b>False negatives</div>
            <div class="cc-cell"><b>{tp}</b>True positives</div>
        </div></div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# The page
# --------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="CardioCheck", page_icon="❤️", layout="wide")
    apply_style()
    results = load_results()

    # ---- Sidebar: model and decision threshold ---------------------------
    model_names = list(results["pipelines"])
    with st.sidebar:
        st.header("Settings")
        model_name = st.selectbox(
            "Model", model_names, index=model_names.index(results["best_name"])
        )
        st.caption(f"Recommended for screening: {results['best_name']}")
        threshold = st.slider("Decision threshold", 0.30, 0.70, 0.50, 0.05)
        st.caption(
            "Lower threshold: more patients are flagged, so fewer sick patients "
            "are missed but there are more false alarms."
        )
    pipeline = results["pipelines"][model_name]

    # Test-set results of the chosen model at the chosen threshold.
    y_test = results["y_test"]
    y_pred, _ = predict_with_threshold(pipeline, results["X_test"], threshold)
    metrics = compute_metrics(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)

    # ---- Header ----------------------------------------------------------
    st.markdown(
        '<div class="cc-title">CardioCheck</div>'
        '<div class="cc-subtitle">Heart Disease Risk Screening Assistant</div>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="cc-warning">Warning: {DISCLAIMER}</div>', unsafe_allow_html=True)

    check_tab, performance_tab, about_tab = st.tabs(
        ["Patient risk check", "Model performance", "About and limits"]
    )

    # ---- Tab 1: enter a patient and predict ------------------------------
    with check_tab:
        patient = patient_form()
        st.write("")
        if patient is None:
            st.info("Enter the patient's values and press Predict.")
        else:
            result_column, opinion_column = st.columns([3, 2], gap="large")
            with result_column:
                show_prediction(pipeline, patient, threshold, model_name)
                if model_name == "KNN":
                    st.caption(
                        "KNN probability = the share of the 5 most similar training "
                        "patients who had heart disease."
                    )
            with opinion_column:
                st.markdown("**Second opinion: what every model says**")
                show_all_models(results["pipelines"], patient, threshold)
        st.write("")
        st.subheader(f"How reliable is this model? ({model_name}, test set)")
        show_metrics(metrics)

    # ---- Tab 2: metrics, confusion matrix, comparison --------------------
    with performance_tab:
        st.subheader(f"{model_name} on the test set (threshold {threshold:.2f})")
        show_metrics(metrics)
        st.write("")
        matrix_column, text_column = st.columns([3, 2], gap="large")
        with matrix_column:
            show_confusion_matrix(matrix)
        with text_column:
            st.markdown(
                f"Out of **{len(y_test)}** test patients, the model missed "
                f"**{matrix[1, 0]}** sick patient(s) and raised "
                f"**{matrix[0, 1]}** false alarm(s).\n\n"
                "Move the decision threshold in the sidebar and watch the false "
                "negatives and false positives trade places."
            )

        st.subheader("Model comparison (test set, threshold 0.50)")
        st.dataframe(results["test_results"].style.format("{:.3f}"))

        st.subheader("5-fold cross-validation (training set)")
        st.dataframe(results["cv_results"].style.format("{:.3f}"))

        st.subheader("Random Forest feature importances")
        st.bar_chart(results["feature_importance"], horizontal=True, color="#4a6fa5")

    # ---- Tab 3: limits and ethics ----------------------------------------
    with about_tab:
        st.markdown(
            f"""
            **Data.** UCI Heart Disease dataset, Cleveland subset: 303 patients,
            13 input features. The target is converted to two classes
            (0 = no disease, 1 = disease).

            **How it works.** Missing values are filled in, the features are
            scaled, and the model is trained on 80% of the patients. The other
            20% are kept aside to test it.

            **Limits.**
            - The dataset is small and comes from one hospital, so the model may
              not work as well on other populations.
            - About two thirds of the patients are male, so the model has seen
              fewer examples of heart disease in women.
            - A false negative (a sick patient shown as low risk) is the most
              dangerous mistake. This is why recall matters more than accuracy here.

            **Use.** A doctor may use a tool like this as a second opinion only.
            {DISCLAIMER}
            """
        )

    st.markdown(
        f'<div class="cc-footer">Machine Learning, Assignment 3 / CCP Project. '
        f"Built by {AUTHOR}.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
