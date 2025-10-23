# preprocess.py
import pandas as pd
import numpy as np
import os
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder

DATA_DIR = "data"
OUT_DIR = "outputs/preprocessed"
os.makedirs(OUT_DIR, exist_ok=True)

def load_csv(filename):
    path = os.path.join(DATA_DIR, filename)
    if filename.endswith(".csv"):
        return pd.read_csv(path)
    else:
        return pd.read_excel(path)

def preprocess_parkinsons(df):
    # typical parkinsons datasets: drop id-like cols, fill missing, scale
    df = df.copy()
    if 'name' in df.columns: df = df.drop(columns=['name'])
    # numeric imputation
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    imputer = SimpleImputer(strategy='median')
    df[num_cols] = imputer.fit_transform(df[num_cols])
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])
    # target: depends on dataset; assume 'status' where 1 = Park, 0 = healthy
    if 'status' in df.columns:
        df['target'] = df['status']
    return df

def preprocess_kidney(df):
    df = df.copy()
    # Some kidney datasets have 'id' or 'classification' columns
    if 'id' in df.columns: df = df.drop(columns=['id'])
    # Convert '?' or strings to NaN
    df.replace('?', np.nan, inplace=True)
    # Separate features & target
    if 'class' in df.columns:
        df.rename(columns={'class':'target'}, inplace=True)
        df['target'] = df['target'].map(lambda x: 1 if str(x).lower().startswith('ckd') or str(x).lower().startswith('yes') else 0)
    # numeric imputation + encoding for categorical
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols + ['target']]
    imputer = SimpleImputer(strategy='median')
    if num_cols:
        df[num_cols] = imputer.fit_transform(df[num_cols])
    # simple encoding for categorical columns
    for c in cat_cols:
        df[c] = df[c].astype(str).fillna("missing")
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c])
    scaler = StandardScaler()
    df[num_cols + cat_cols] = scaler.fit_transform(df[num_cols + cat_cols])
    return df

def preprocess_liver(df):
    df = df.copy()
    # Indian liver patient dataset typical columns: Age, Gender, Total_Bilirubin, etc. target: Liver_disease (1/2) or 'Dataset' column. Standardize
    # Convert categorical gender to numeric
    if 'Gender' in df.columns:
        df['Gender'] = df['Gender'].map(lambda x: 1 if str(x).lower().startswith('m') else 0)
    # Some liver datasets have target named 'Dataset' with 1=patient 2=normal
    if 'Dataset' in df.columns and 'target' not in df.columns:
        df['target'] = df['Dataset'].map(lambda x: 1 if int(x) == 1 else 0)
    # Impute numeric
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    imputer = SimpleImputer(strategy='median')
    df[num_cols] = imputer.fit_transform(df[num_cols])
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])
    return df

def main():
    # files expected in data/
    mapping = {
        "parkinsons.csv": preprocess_parkinsons,
        "kidney_disease.csv": preprocess_kidney,
        "indian_liver_patient.csv": preprocess_liver
    }
    for fname, fn in mapping.items():
        fpath = os.path.join(DATA_DIR, fname)
        if not os.path.exists(fpath):
            print(f"[skip] {fname} not found in data/. Place dataset as {fname} to preprocess.")
            continue
        df = load_csv(fname)
        print(f"[load] {fname} rows:{len(df)} cols:{len(df.columns)}")
        df_clean = fn(df)
        outp = os.path.join(OUT_DIR, fname.replace('.csv','_clean.csv'))
        df_clean.to_csv(outp, index=False)
        print(f"[saved] {outp} rows:{len(df_clean)}")
    print("Preprocessing done.")

if __name__ == "__main__":
    main()
