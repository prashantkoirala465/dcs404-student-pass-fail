"""Simple 1-page Streamlit app for Student Exam Pass/Fail Prediction."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.predict import (
    explain_student_risk,
    get_feature_importances,
    load_model,
    predict_student,
)

st.set_page_config(page_title="Student Pass/Fail Predictor", page_icon="📘", layout="wide")

STUDY_OPTIONS = {
    1: "Less than 2 hours / week",
    2: "2 to 5 hours / week",
    3: "5 to 10 hours / week",
    4: "More than 10 hours / week",
}

SUBJECT_OPTIONS = {"math": "Math", "portuguese": "Portuguese"}

PRESETS = {
    "Custom": {
        "subject": "math",
        "G1": 11,
        "failures": 0,
        "absences": 4,
        "studytime": 2,
        "goout": 3,
        "schoolsup": "no",
        "internet": "yes",
        "higher": "yes",
    },
    "At-Risk Student (Demo)": {
        "subject": "math",
        "G1": 6,
        "failures": 2,
        "absences": 16,
        "studytime": 1,
        "goout": 5,
        "schoolsup": "no",
        "internet": "no",
        "higher": "no",
    },
    "Strong Student (Demo)": {
        "subject": "portuguese",
        "G1": 15,
        "failures": 0,
        "absences": 2,
        "studytime": 3,
        "goout": 2,
        "schoolsup": "no",
        "internet": "yes",
        "higher": "yes",
    },
}


def init_input_state() -> None:
    """Initialize widget session_state keys once using the Custom defaults."""
    if "preset_name" not in st.session_state:
        st.session_state["preset_name"] = "Custom"
    for field, default_val in PRESETS["Custom"].items():
        key = f"input_{field}"
        if key not in st.session_state:
            st.session_state[key] = default_val


def apply_preset() -> None:
    """Copy the chosen demo profile into every input widget key."""
    chosen = PRESETS[st.session_state["preset_name"]]
    for field, val in chosen.items():
        st.session_state[f"input_{field}"] = val


@st.cache_resource
def get_artifacts():
    return load_model()


init_input_state()

st.title("📘 Student Exam Pass/Fail Predictor")
st.caption("DCS 404 Machine Learning Project • Prashant Koirala, Aaska Koirala, Aishmita Yonzan & Ananta Khanal")

try:
    pipeline, metrics = get_artifacts()
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

st.sidebar.selectbox(
    "Quick Demo Profile",
    options=list(PRESETS.keys()),
    key="preset_name",
    on_change=apply_preset,
)
threshold = st.sidebar.slider("At-Risk Alert Threshold", 0.20, 0.80, 0.50, 0.05)
st.sidebar.markdown(f"**Model:** `{metrics.get('selected_model', 'Saved Pipeline')}`")
if metrics.get("best_params") and metrics.get("selected_model") in metrics["best_params"]:
    params_str = ", ".join(f"{k}={v}" for k, v in metrics["best_params"][metrics["selected_model"]].items())
    st.sidebar.caption(f"Tuned params: `{params_str}`")

left, right = st.columns([1.05, 1.05], gap="large")

with left:
    st.subheader("Enter Student Details (After Term 1)")
    subject = st.radio(
        "Course Subject",
        options=list(SUBJECT_OPTIONS.keys()),
        format_func=lambda k: SUBJECT_OPTIONS[k],
        horizontal=True,
        key="input_subject",
    )
    g1 = st.slider("First-Term Grade (G1, out of 20)", min_value=0, max_value=20, key="input_G1")
    failures = st.selectbox("Past Class Failures", options=[0, 1, 2, 3], key="input_failures")
    absences = st.number_input("Number of Absences", min_value=0, max_value=40, step=1, key="input_absences")
    studytime = st.selectbox(
        "Weekly Study Time",
        options=list(STUDY_OPTIONS.keys()),
        format_func=lambda k: STUDY_OPTIONS[k],
        key="input_studytime",
    )
    goout = st.slider(
        "Going Out With Friends (1 = Rarely, 5 = Very Often)",
        min_value=1,
        max_value=5,
        key="input_goout",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        schoolsup = st.radio("Extra School Support", options=["yes", "no"], key="input_schoolsup")
    with c2:
        internet = st.radio("Internet at Home", options=["yes", "no"], key="input_internet")
    with c3:
        higher = st.radio("Plans Higher Education", options=["yes", "no"], key="input_higher")

student_input = {
    "subject": subject,
    "G1": g1,
    "failures": failures,
    "absences": absences,
    "studytime": studytime,
    "goout": goout,
    "schoolsup": schoolsup,
    "internet": internet,
    "higher": higher,
}

result = predict_student(student_input, pipeline=pipeline, threshold=threshold)
explanation = explain_student_risk(student_input)
importance_df = get_feature_importances(pipeline)

with right:
    st.subheader("Prediction Result")
    if result["is_at_risk"]:
        st.error(f"### ⚠️ {result['prediction']}")
        st.write("Recommended action: Schedule extra tutoring and teacher check-in before Term 2 exams.")
    else:
        st.success(f"### ✅ {result['prediction']}")
        st.write("Student is currently on track to pass the final exam (G3 ≥ 10/20).")

    m1, m2 = st.columns(2)
    m1.metric("Chance of Passing", f"{result['pass_probability'] * 100:.1f}%")
    m2.metric("Risk of Failing", f"{result['fail_probability'] * 100:.1f}%")
    st.progress(result["fail_probability"])

    st.markdown("#### Why This Prediction?")
    col_up, col_down = st.columns(2)
    with col_up:
        st.markdown("**Factors Increasing Risk**")
        if explanation["risk_up"]:
            for item in explanation["risk_up"]:
                st.markdown(f"- 🔺 {item}")
        else:
            st.caption("No major risk-increasing flags.")
    with col_down:
        st.markdown("**Protective Factors**")
        if explanation["risk_down"]:
            for item in explanation["risk_down"]:
                st.markdown(f"- 🟢 {item}")
        else:
            st.caption("No strong protective flags.")

    if not importance_df.empty:
        st.markdown("**Global Model Feature Importance**")
        chart_df = importance_df.set_index("Feature")[["Importance"]]
        st.bar_chart(chart_df, horizontal=True, height=260)

    with st.expander("View Model Evaluation Metrics (5-Fold CV & Held-Out Test Set)"):
        if metrics.get("cv_results"):
            st.dataframe(pd.DataFrame(metrics["cv_results"]), width="stretch", hide_index=True)
        if metrics.get("best_params"):
            st.caption(f"Tuned hyperparameters: `{metrics['best_params']}`")
        if metrics.get("test_metrics"):
            tm = metrics["test_metrics"]
            cm = tm["confusion_matrix"]
            st.write(
                f"**Held-Out Test Set ({metrics['selected_model']}):** "
                f"F1 = `{tm['f1']}` | Recall = `{tm['recall']}` | "
                f"Precision = `{tm['precision']}` | ROC-AUC = `{tm['roc_auc']}` | "
                f"PR-AUC = `{tm['pr_auc']}` | Accuracy = `{tm['accuracy']}`"
            )
            cm_df = pd.DataFrame(
                [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                index=["Actual Pass (0)", "Actual At-Risk (1)"],
                columns=["Predicted Pass (0)", "Predicted At-Risk (1)"],
            )
            st.dataframe(cm_df, width="stretch")
