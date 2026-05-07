# -*- coding: utf-8 -*-
import pickle
import streamlit as st
from streamlit_option_menu import option_menu
import numpy as np
import requests

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Disease Prediction System",
    page_icon="🏥",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f0f4f8; }
    .stButton>button {
        background-color: #1a73e8;
        color: white;
        border-radius: 8px;
        padding: 0.5em 2em;
        font-weight: 600;
        border: none;
        width: 100%;
    }
    .stButton>button:hover { background-color: #1558b0; }
    .result-box {
        padding: 1rem 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        font-size: 1.1rem;
        font-weight: 600;
    }
    .positive { background-color: #fde8e8; border-left: 5px solid #e53e3e; color: #c53030; }
    .negative { background-color: #e6f4ea; border-left: 5px solid #38a169; color: #276749; }
    .section-header {
        font-size: 1rem;
        font-weight: 600;
        color: #2d3748;
        margin-bottom: 0.5rem;
        padding-bottom: 0.25rem;
        border-bottom: 2px solid #1a73e8;
    }
    .ai-box {
        background: white;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        border-left: 5px solid #1a73e8;
        margin-top: 1rem;
        color: #2d3748;
    }
    .footer {
        text-align: center;
        color: #718096;
        font-size: 0.8rem;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)

# ── Load models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    return {
        "diabetes":  pickle.load(open('C:/Users/LENOVO/Documents/Multiple_model/models/diabetes_model.sav', 'rb')),
        "heart":     pickle.load(open('C:/Users/LENOVO/Documents/Multiple_model/models/heart_disease_model.sav', 'rb')),
        "kidney":    pickle.load(open('C:/Users/LENOVO/Documents/Multiple_model/models/kidney_disease_model.sav', 'rb')),
    }

models = load_models()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/hospital.png", width=60)
    st.markdown("## AI Disease Prediction")
    st.markdown("Powered by ML + LLM")
    st.divider()

    selected = option_menu(
        'Select Disease',
        ['Diabetes', 'Heart Disease', 'Kidney Disease'],
        icons=['activity', 'heart', 'droplet'],
        default_index=0
    )

    st.divider()
    st.markdown("**AI Health Analysis**")
    hf_token = st.text_input(
        "HuggingFace Token",
        type="password",
        help="Free at huggingface.co — enables AI-powered health explanations"
    )
    st.caption("Get free token → [huggingface.co](https://huggingface.co/settings/tokens)")


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_confidence(model_key, data):
    model = models[model_key]
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(data)[0]
        pred = int(np.argmax(proba))
        return pred, float(proba[pred])
    else:
        pred = int(model.predict(data)[0])
        score = model.decision_function(data)[0]
        confidence = min(abs(float(score)) / 3.0, 1.0)
        return pred, confidence


def show_result(prediction, confidence, disease):
    if prediction == 1:
        st.markdown(
            f'<div class="result-box positive">⚠️ {disease} Detected &nbsp;|&nbsp; Confidence: {confidence*100:.1f}%</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="result-box negative">✅ No {disease} Detected &nbsp;|&nbsp; Confidence: {confidence*100:.1f}%</div>',
            unsafe_allow_html=True
        )
    st.progress(confidence, text=f"Model confidence: {confidence*100:.1f}%")


def ai_analysis(hf_token, disease, prediction, patient_data: dict):
    if not hf_token:
        return

    status = "POSITIVE — disease indicators found" if prediction == 1 else "NEGATIVE — no significant disease indicators"
    data_str = "\n".join([f"  • {k}: {v}" for k, v in patient_data.items()])

    prompt = f"""<s>[INST] You are a compassionate medical AI assistant. A machine learning model screened a patient for {disease}.

Prediction: {status}

Patient vitals and lab values:
{data_str}

Please provide a structured response with:
1. Result Summary (2 sentences, plain English)
2. Notable Values (which inputs are concerning or reassuring, and why)
3. Recommendations (3 specific, practical steps)
4. Reminder that this is an AI screening tool — not a medical diagnosis

Keep the tone warm, clear, and non-alarmist. [/INST]"""

    headers = {"Authorization": f"Bearer {hf_token}"}
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 450,
            "temperature": 0.6,
            "return_full_text": False
        }
    }

    with st.spinner("AI Health Advisor is analyzing results..."):
        try:
            response = requests.post(
                "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.3",
                headers=headers,
                json=payload,
                timeout=60
            )
            result = response.json()
            if isinstance(result, list) and result:
                text = result[0].get("generated_text", "").strip()
                st.markdown('<div class="ai-box">', unsafe_allow_html=True)
                st.markdown("**🤖 AI Health Analysis**")
                st.markdown(text)
                st.markdown('</div>', unsafe_allow_html=True)
            elif isinstance(result, dict) and "error" in result:
                st.warning(f"AI model loading, please retry in 20 seconds: {result['error']}")
        except Exception as e:
            st.warning(f"AI analysis unavailable: {e}")


# ── Diabetes ──────────────────────────────────────────────────────────────────
if selected == 'Diabetes':
    st.title("🩸 Diabetes Prediction")
    st.markdown("Enter the patient's clinical measurements below.")
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<p class="section-header">Patient Info</p>', unsafe_allow_html=True)
        Pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, step=1)
        Age         = st.number_input("Age", min_value=1, max_value=120, step=1)
        BMI         = st.number_input("BMI", min_value=0.0, max_value=70.0, step=0.1, format="%.1f")
        DiabetesPedigreeFunction = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, step=0.01, format="%.3f")

    with col2:
        st.markdown('<p class="section-header">Lab Results</p>', unsafe_allow_html=True)
        Glucose       = st.number_input("Glucose (mg/dL)", min_value=0, max_value=300, step=1)
        BloodPressure = st.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=200, step=1)
        SkinThickness = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, step=1)
        Insulin       = st.number_input("Insulin (mu U/ml)", min_value=0, max_value=900, step=1)

    if st.button("Run Diabetes Prediction"):
        data = np.asarray([Pregnancies, Glucose, BloodPressure, SkinThickness,
                           Insulin, BMI, DiabetesPedigreeFunction, Age]).reshape(1, -1)
        pred, conf = get_confidence("diabetes", data)
        show_result(pred, conf, "Diabetes")
        ai_analysis(hf_token, "Diabetes", pred, {
            "Pregnancies": Pregnancies, "Age": Age, "BMI": BMI,
            "Glucose": Glucose, "Blood Pressure": BloodPressure,
            "Skin Thickness": SkinThickness, "Insulin": Insulin,
            "Pedigree Function": DiabetesPedigreeFunction
        })


# ── Heart Disease ─────────────────────────────────────────────────────────────
elif selected == 'Heart Disease':
    st.title("❤️ Heart Disease Prediction")
    st.markdown("Enter the patient's cardiac assessment values below.")
    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<p class="section-header">Demographics</p>', unsafe_allow_html=True)
        age  = st.number_input("Age", min_value=1, max_value=120, step=1)
        sex  = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
        cp   = st.selectbox("Chest Pain Type", options=[0,1,2,3],
                            format_func=lambda x: {0:"Typical Angina",1:"Atypical Angina",2:"Non-Anginal",3:"Asymptomatic"}[x])
        chol = st.number_input("Cholesterol (mg/dL)", min_value=0, max_value=600, step=1)
        fbs  = st.selectbox("Fasting Blood Sugar > 120 mg/dL", options=[0,1], format_func=lambda x: "No" if x==0 else "Yes")

    with col2:
        st.markdown('<p class="section-header">ECG & Pressure</p>', unsafe_allow_html=True)
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, max_value=250, step=1)
        restecg  = st.selectbox("Rest ECG", options=[0,1,2],
                                format_func=lambda x: {0:"Normal",1:"ST-T Abnormality",2:"LV Hypertrophy"}[x])
        thalach  = st.number_input("Max Heart Rate Achieved", min_value=0, max_value=250, step=1)
        exang    = st.selectbox("Exercise Induced Angina", options=[0,1], format_func=lambda x: "No" if x==0 else "Yes")

    with col3:
        st.markdown('<p class="section-header">Advanced Metrics</p>', unsafe_allow_html=True)
        oldpeak = st.number_input("Oldpeak (ST depression)", min_value=0.0, max_value=10.0, step=0.1, format="%.1f")
        slope   = st.selectbox("Slope of Peak ST", options=[0,1,2],
                               format_func=lambda x: {0:"Upsloping",1:"Flat",2:"Downsloping"}[x])
        ca      = st.selectbox("Major Vessels (fluoroscopy)", options=[0,1,2,3,4])
        thal    = st.selectbox("Thal", options=[0,1,2,3],
                               format_func=lambda x: {0:"Normal",1:"Fixed Defect",2:"Reversible Defect",3:"Unknown"}[x])

    if st.button("Run Heart Disease Prediction"):
        data = np.asarray([age, sex, cp, trestbps, chol, fbs, restecg,
                           thalach, exang, oldpeak, slope, ca, thal]).reshape(1, -1)
        pred, conf = get_confidence("heart", data)
        show_result(pred, conf, "Heart Disease")
        ai_analysis(hf_token, "Heart Disease", pred, {
            "Age": age, "Sex": "Male" if sex==1 else "Female",
            "Chest Pain Type": cp, "Cholesterol": chol,
            "Resting BP": trestbps, "Max Heart Rate": thalach,
            "Fasting Blood Sugar >120": "Yes" if fbs else "No",
            "Exercise Angina": "Yes" if exang else "No",
            "Oldpeak": oldpeak, "Major Vessels": ca
        })


# ── Kidney Disease ────────────────────────────────────────────────────────────
elif selected == 'Kidney Disease':
    st.title("💧 Kidney Disease Prediction")
    st.markdown("Enter the patient's renal function test values below.")
    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<p class="section-header">Basic Info</p>', unsafe_allow_html=True)
        age = st.number_input("Age", min_value=1, max_value=120, step=1)
        bp  = st.number_input("Blood Pressure (mm/Hg)", min_value=0, max_value=200, step=1)
        bgr = st.number_input("Blood Glucose Random (mgs/dl)", min_value=0, max_value=500, step=1)
        bu  = st.number_input("Blood Urea (mgs/dl)", min_value=0, max_value=300, step=1)

    with col2:
        st.markdown('<p class="section-header">Blood Chemistry</p>', unsafe_allow_html=True)
        sc  = st.number_input("Serum Creatinine (mgs/dl)", min_value=0.0, max_value=20.0, step=0.1, format="%.1f")
        sod = st.number_input("Sodium (mEq/L)", min_value=0, max_value=200, step=1)
        pot = st.number_input("Potassium (mEq/L)", min_value=0.0, max_value=15.0, step=0.1, format="%.1f")
        hemo = st.number_input("Hemoglobin (gms)", min_value=0.0, max_value=20.0, step=0.1, format="%.1f")

    with col3:
        st.markdown('<p class="section-header">Cell Counts</p>', unsafe_allow_html=True)
        pcv = st.number_input("Packed Cell Volume (%)", min_value=0, max_value=60, step=1)
        wc  = st.number_input("White Blood Cell Count (cells/cumm)", min_value=0, max_value=25000, step=100)
        rc  = st.number_input("Red Blood Cell Count (millions/cmm)", min_value=0.0, max_value=8.0, step=0.1, format="%.1f")

    if st.button("Run Kidney Disease Prediction"):
        data = np.asarray([age, bp, bgr, bu, sc, sod, pot,
                           hemo, pcv, wc, rc]).reshape(1, -1)
        pred, conf = get_confidence("kidney", data)
        show_result(pred, conf, "Kidney Disease")
        ai_analysis(hf_token, "Chronic Kidney Disease", pred, {
            "Age": age, "Blood Pressure": bp, "Blood Glucose": bgr,
            "Blood Urea": bu, "Serum Creatinine": sc, "Sodium": sod,
            "Potassium": pot, "Hemoglobin": hemo,
            "Packed Cell Volume": pcv, "WBC Count": wc, "RBC Count": rc
        })


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="footer">⚕️ This tool is for educational and screening purposes only. '
    'Always consult a qualified healthcare professional for medical advice.</div>',
    unsafe_allow_html=True
)
