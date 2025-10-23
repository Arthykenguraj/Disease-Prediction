# train_models.py
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

PREP_DIR = "outputs/preprocessed"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def train_and_save(X, y, name, use_xgb=False):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"[{name}] shape X_train: {X_train.shape}")
    # baseline: Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    print(f"[{name}] LR CV acc:", cross_val_score(lr, X_train, y_train, cv=5, scoring='accuracy').mean())
    joblib.dump(lr, os.path.join(MODEL_DIR, f"{name}_lr.joblib"))
    print(f"[{name}] saved LR model.")

    # Random Forest
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    print(f"[{name}] RF CV acc:", cross_val_score(rf, X_train, y_train, cv=5, scoring='accuracy').mean())
    joblib.dump(rf, os.path.join(MODEL_DIR, f"{name}_rf.joblib"))
    print(f"[{name}] saved RF model.")

    # Optional XGBoost
    if use_xgb and HAS_XGB:
        xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
        xgb.fit(X_train, y_train)
        joblib.dump(xgb, os.path.join(MODEL_DIR, f"{name}_xgb.joblib"))
        print(f"[{name}] saved XGB model.")
    else:
        if use_xgb:
            print("[info] xgboost not installed; skipped XGB.")

    # evaluation on test
    for model_name, m in [("LR", lr), ("RF", rf)] + ([("XGB", xgb)] if use_xgb and HAS_XGB else []):
        preds = m.predict(X_test)
        print(f"--- {name} - {model_name} report ---")
        print(classification_report(y_test, preds))

def load_and_train_file(filename, shortname, use_xgb=False):
    path = os.path.join(PREP_DIR, filename.replace('.csv','_clean.csv'))
    if not os.path.exists(path):
        print(f"[missing] {path} not found; run preprocess.py first.")
        return
    df = pd.read_csv(path)
    if 'target' not in df.columns:
        print(f"[skip] target column not found in {path}")
        return
    y = df['target']
    X = df.drop(columns=['target'])
    X = X.select_dtypes(include=[int, float])  # simple numeric-only training; adjust if you want encoded categoricals
    train_and_save(X, y, shortname, use_xgb=use_xgb)

def main():
    # adjust names to match files you have
    load_and_train_file("parkinsons.csv", "parkinsons", use_xgb=False)
    load_and_train_file("kidney_disease.csv", "kidney_disease", use_xgb=False)
    load_and_train_file("indian_liver_patient.csv", "liver", use_xgb=False)
    print("Training finished.")

if __name__ == "__main__":
    main()
