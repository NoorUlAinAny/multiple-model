# AI Disease Prediction System

A Streamlit web app that predicts three diseases using pre-trained ML models, with an optional AI Health Analysis feature powered by a free LLM (Mistral-7B via HuggingFace).

## Features

- **Diabetes Prediction** — SVM classifier on 8 clinical features
- **Heart Disease Prediction** — Logistic Regression on 13 cardiac features
- **Kidney Disease Prediction** — Random Forest on 11 renal function markers
- **Confidence scores** — every prediction shows model confidence as a progress bar
- **AI Health Analysis** — after each prediction, Mistral-7B generates a plain-English explanation, flags concerning values, and gives 3 actionable recommendations (requires free HuggingFace token)

## Tech Stack

- Python, Streamlit
- scikit-learn (SVM, Logistic Regression, Random Forest)
- HuggingFace Inference API — Mistral-7B-Instruct (free tier)
- requests, numpy

## How to Run

```bash
pip install -r requirements.txt
streamlit run "Models _App.py"
```

For AI Health Analysis, add your free HuggingFace token in the sidebar.
Get one at: https://huggingface.co/settings/tokens

## LLM Integration

The app uses a structured prompt with Mistral's instruction format to generate personalized health reports:

```
[INST] You are a compassionate medical AI assistant...
Prediction: POSITIVE/NEGATIVE
Patient vitals: {data}
Provide: result summary, notable values, recommendations, disclaimer [/INST]
```

This pipeline demonstrates: ML inference → structured prompt engineering → LLM response → user-facing health report.

## Disclaimer

This tool is for educational and screening purposes only. Always consult a qualified healthcare professional for medical advice.
