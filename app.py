# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

MODEL_DIR = "models"
PREP_DIR = "outputs/preprocessed"

st.set_page_config(page_title="Multiple Disease Prediction", layout="wide")
st.title("Multiple Disease Prediction")

disease = st.selectbox("Choose disease", ["Parkinsons", "Kidney Disease", "Liver Disease"])

def load_model_for(d):
    mapping = {
        "Parkinsons": "parkinsons_rf.joblib",
        "Kidney Disease": "kidney_disease_rf.joblib",
        "Liver Disease": "liver_rf.joblib"
    }
    fname = mapping[d]
    path = os.path.join(MODEL_DIR, fname)
    if not os.path.exists(path):
        st.error(f"Model {fname} not found. Train models first (run train_models.py).")
        return None
    return joblib.load(path)

model = load_model_for(disease)
st.sidebar.header("Input method")
input_mode = st.sidebar.selectbox("Mode", ["Form", "Upload CSV"])

if input_mode == "Form":
    st.sidebar.write("Enter feature values (use defaults if unsure).")
    # For a general demo we accept comma-separated numeric inputs; for production, create per-dataset form
    user_input = st.sidebar.text_area("Enter comma-separated feature values (numeric only) in the expected order", value="")
    if st.sidebar.button("Predict"):
        if model is None:
            st.stop()
        if not user_input.strip():
            st.warning("Please enter input values.")
        else:
            try:
                vals = [float(x.strip()) for x in user_input.split(",") if x.strip()!='']
                X = np.array(vals).reshape(1, -1)
                pred_proba = model.predict_proba(X)[0]
                pred_class = model.predict(X)[0]
                st.write("Predicted class:", int(pred_class))
                st.write("Class probabilities:", pred_proba)
            except Exception as e:
                st.error("Failed to parse or predict. Ensure numeric values and correct feature count. Error: " + str(e))

else:
    uploaded = st.sidebar.file_uploader("Upload CSV with feature columns", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.write("Uploaded data preview:")
        st.dataframe(df.head())
        if st.sidebar.button("Predict batch"):
            if model is None:
                st.stop()
            X = df.select_dtypes(include=[np.number]).values
            preds = model.predict(X)
            probs = model.predict_proba(X)
            out = pd.DataFrame(probs, columns=[f"prob_{c}" for c in model.classes_])
            out['pred'] = preds
            st.write("Predictions:")
            st.dataframe(out.head())

st.write("Notes:")
st.markdown("""
- Ensure the features provided match the preprocessed numeric features used during training (order and number).
- For a polished app, implement disease-specific input forms auto-filled with column names from the preprocessed CSVs.
""")
