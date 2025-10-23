# evaluate.py
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

PREP_DIR = "outputs/preprocessed"
MODEL_DIR = "models"
OUT_DIR = "outputs/eval"
os.makedirs(OUT_DIR, exist_ok=True)

def evaluate(file_prefix, model_prefix):
    path = os.path.join(PREP_DIR, file_prefix + "_clean.csv")
    if not os.path.exists(path):
        print("Missing:", path); return
    df = pd.read_csv(path)
    if 'target' not in df.columns:
        print("No target column in", path); return
    X = df.drop(columns=['target']).select_dtypes(include=[int,float])
    y = df['target']
    # prefer RF if exists
    model_file = os.path.join(MODEL_DIR, model_prefix + "_rf.joblib")
    if not os.path.exists(model_file):
        model_file = os.path.join(MODEL_DIR, model_prefix + "_lr.joblib")
    if not os.path.exists(model_file):
        print("No model for", model_prefix); return
    model = joblib.load(model_file)
    preds = model.predict(X)
    print("Report for", model_file)
    print(classification_report(y, preds))
    cm = confusion_matrix(y, preds)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title(f"Confusion Matrix - {model_prefix}")
    plt.xlabel("Pred")
    plt.ylabel("True")
    plt.savefig(os.path.join(OUT_DIR, model_prefix + "_confusion.png"), bbox_inches='tight')
    plt.close()
    print("Saved confusion for", model_prefix)

def main():
    evaluate("parkinsons", "parkinsons")
    evaluate("kidney_disease", "kidney_disease")
    evaluate("indian_liver_patient", "liver")
    print("Evaluation done.")

if __name__ == "__main__":
    main()
