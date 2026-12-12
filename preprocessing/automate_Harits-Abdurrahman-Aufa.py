"""
automate_Harits-Abdurrahman-Aufa.py

Otomatisasi preprocessing dataset Telco Customer Churn.
Tahapannya sama dengan notebook Eksperimen_Harits-Abdurrahman-Aufa.ipynb:
  1. Memuat data mentah
  2. Membuang kolom ID
  3. Mengubah TotalCharges ke numerik + menangani missing value
  4. Menghapus data duplikat
  5. Menangani outlier (capping IQR pada fitur numerik)
  6. Binning tenure -> tenure_group
  7. Encoding target, fitur biner, dan one-hot fitur kategorikal
  8. Split train/test (stratified) dan standarisasi fitur numerik
  9. Menyimpan hasil ke folder telco_churn_preprocessing/

Cara pakai:
    python automate_Harits-Abdurrahman-Aufa.py \
        --input ../telco_churn_raw/telco_churn_raw.csv \
        --output telco_churn_preprocessing
"""

import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET = "Churn"
ID_COL = "customerID"
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_COLS = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
MULTI_CAT_COLS = [
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaymentMethod", "tenure_group",
]
TENURE_BINS = [-1, 12, 24, 48, 60, np.inf]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49-60", "61+"]


def load_data(path: str) -> pd.DataFrame:
    """Memuat dataset mentah dari CSV."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Membuang ID, memperbaiki tipe TotalCharges, mengisi missing value, menghapus duplikat."""
    df = df.copy()
    df = df.drop(columns=[ID_COL], errors="ignore")

    # TotalCharges berisi string kosong untuk pelanggan dengan tenure 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")
    # Pelanggan baru (tenure 0) belum ditagih -> TotalCharges = 0
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    df = df.drop_duplicates().reset_index(drop=True)
    return df


def cap_outliers(df: pd.DataFrame, cols=NUMERIC_COLS) -> pd.DataFrame:
    """Capping outlier dengan batas IQR (1.5 x IQR)."""
    df = df.copy()
    for col in cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        df[col] = df[col].clip(lower, upper)
    return df


def add_tenure_group(df: pd.DataFrame) -> pd.DataFrame:
    """Binning tenure (bulan) menjadi kelompok masa berlangganan."""
    df = df.copy()
    df["tenure_group"] = pd.cut(df["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS).astype(str)
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encoding target, fitur biner, dan one-hot encoding fitur kategorikal."""
    df = df.copy()
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0}).astype(int)
    df["gender"] = df["gender"].map({"Female": 1, "Male": 0}).astype(int)
    for col in BINARY_COLS:
        if col == "gender":
            continue
        df[col] = df[col].map({"Yes": 1, "No": 0}).astype(int)
    df = pd.get_dummies(df, columns=MULTI_CAT_COLS, drop_first=False, dtype=int)
    # nama kolom aman (tanpa spasi / tanda kurung)
    df.columns = (
        df.columns.str.replace(r"[ ()]", "_", regex=True)
        .str.replace("-", "_")
        .str.replace("+", "plus")
        .str.replace(r"_+", "_", regex=True)
        .str.strip("_")
    )
    return df


def split_and_scale(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split train/test stratified lalu standarisasi fitur numerik (fit hanya di train)."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[NUMERIC_COLS] = scaler.fit_transform(X_train[NUMERIC_COLS])
    X_test[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])
    train = pd.concat([X_train, y_train], axis=1).reset_index(drop=True)
    test = pd.concat([X_test, y_test], axis=1).reset_index(drop=True)
    return train, test, scaler


def preprocess(input_path: str, output_dir: str):
    """Pipeline lengkap: dari data mentah sampai data siap latih."""
    df = load_data(input_path)
    df = clean_data(df)
    df = cap_outliers(df)
    df = add_tenure_group(df)
    df = encode_features(df)
    train, test, scaler = split_and_scale(df)

    os.makedirs(output_dir, exist_ok=True)
    train.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    test.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    joblib.dump(scaler, os.path.join(output_dir, "scaler.joblib"))
    return train, test


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Preprocessing otomatis Telco Customer Churn")
    parser.add_argument("--input", default=os.path.join(base, "..", "telco_churn_raw", "telco_churn_raw.csv"))
    parser.add_argument("--output", default=os.path.join(base, "telco_churn_preprocessing"))
    args = parser.parse_args()

    train, test = preprocess(args.input, args.output)
    print(f"Preprocessing selesai. train: {train.shape}, test: {test.shape}")
    print(f"Disimpan di: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
