
import streamlit as st
import pandas as pd
import joblib
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="🫀",
    layout="wide"
)

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

MODEL_PATH = "heart-disease-model.pkl"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None

    return joblib.load(MODEL_PATH)


model = load_model()

# ==========================================
# 3. APP HEADER
# ==========================================

st.title("🫀 Heart Disease Prediction System")

st.markdown(
    """
    This machine learning application estimates the likelihood
    of heart disease based on the health information entered below.

    Enter the patient details and click **Predict** to view the model's output.
    """
)

st.divider()

if model is None:
    st.error(
        "Model file not found! Please place "
        "'heart-disease-model.pkl' in the same folder as app.py."
    )
    st.stop()


# ==========================================
# 4. INPUT FORM
# ==========================================

st.subheader("👤 Patient Information")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Basic Information")

        age = st.number_input(
            "Age (years)",
            min_value=1,
            max_value=120,
            value=45
        )

        gender_label = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        chest_pain_options = {
            0: "Typical Angina",
            1: "Atypical Angina",
            2: "Non-Anginal Pain",
            3: "Asymptomatic"
        }

        chest_pain = st.selectbox(
            "Chest Pain Type",
            options=list(chest_pain_options.keys()),
            format_func=lambda x: chest_pain_options[x]
        )

        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=0,
            max_value=300,
            value=120
        )

        cholesterol = st.number_input(
            "Cholesterol (mg/dL)",
            min_value=0,
            max_value=700,
            value=200
        )

        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        resting_ecg_options = {
            0: "Normal",
            1: "ST-T Wave Abnormality",
            2: "Left Ventricular Hypertrophy"
        }

        resting_ecg = st.selectbox(
            "Resting ECG",
            options=list(resting_ecg_options.keys()),
            format_func=lambda x: resting_ecg_options[x]
        )

    with col2:

        st.markdown("### Heart Examination Details")

        max_hr = st.number_input(
            "Maximum Heart Rate Achieved",
            min_value=0,
            max_value=250,
            value=150
        )

        exercise_angina = st.selectbox(
            "Exercise-Induced Angina",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        st_depression = st.number_input(
            "ST Depression",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1
        )

        st_slope_options = {
            0: "Upsloping",
            1: "Flat",
            2: "Downsloping"
        }

        st_slope = st.selectbox(
            "ST Slope",
            options=list(st_slope_options.keys()),
            format_func=lambda x: st_slope_options[x]
        )

        major_vessels = st.selectbox(
            "Major Vessels (0–3)",
            [0, 1, 2, 3]
        )

        thalassemia = st.selectbox(
            "Thalassemia",
            [1, 2, 3]
        )

    st.divider()

    submitted = st.form_submit_button(
        "🩺 Predict Heart Disease Risk",
        use_container_width=True
    )


# ==========================================
# 5. PREDICTION
# ==========================================

if submitted:

    # Convert gender into dataset encoding
    gender = 1 if gender_label == "Male" else 0

    # Create input dataframe
    input_data = pd.DataFrame([{

        "Age": age,
        "Gender": gender,
        "ChestPainType": chest_pain,
        "RestingBp": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "RestingECG": resting_ecg,
        "MaxHR": max_hr,
        "ExerciseAngina": exercise_angina,
        "ST_Depression": st_depression,
        "ST_Slope": st_slope,
        "MajorVessels": major_vessels,
        "Thalassemia": thalassemia

    }])

    try:

        # Model pipeline automatically performs preprocessing
        prediction = model.predict(input_data)[0]

        # Get prediction probability
        probabilities = model.predict_proba(input_data)[0]

        no_disease_probability = probabilities[0] * 100
        disease_probability = probabilities[1] * 100

        st.divider()

        st.subheader("📊 Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Estimated Heart Disease Probability",
                f"{disease_probability:.2f}%"
            )

        with col2:

            st.metric(
                "Estimated No-Disease Probability",
                f"{no_disease_probability:.2f}%"
            )

        st.progress(
            float(disease_probability / 100)
        )

        if prediction == 1:

            st.error(
                "The model classified this input as "
                "**Heart Disease (Class 1)**."
            )

        else:

            st.success(
                "The model classified this input as "
                "**No Heart Disease (Class 0)**."
            )

        st.caption(
            "These are machine-learning estimates, not a medical diagnosis. "
            "Please consult a qualified healthcare professional for "
            "medical assessment."
        )

        with st.expander("View entered patient information"):

            st.dataframe(
                input_data,
                use_container_width=True
            )

    except Exception as e:

        st.error(f"Prediction error: {str(e)}")




