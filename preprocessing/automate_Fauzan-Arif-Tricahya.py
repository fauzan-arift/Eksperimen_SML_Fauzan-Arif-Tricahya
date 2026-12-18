import argparse
import os

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET = "CLASS"
ID_COLS = ["ID", "No_Pation"]
GENDER_MAP = {"F": 0, "M": 1}
CLASS_MAP = {"N": 0, "P": 1, "Y": 2}
CAP_COLS = ["Urea", "Cr", "HbA1c", "Chol", "TG", "HDL", "LDL", "VLDL", "BMI"]
SCALE_COLS = ["AGE"] + CAP_COLS
RANDOM_STATE = 42


def load_data(path):
    return pd.read_csv(path)


def clean_data(df):
    df = df.copy()
    df["CLASS"] = df["CLASS"].str.strip().str.upper()
    df["Gender"] = df["Gender"].str.strip().str.upper()
    df = df.drop(columns=ID_COLS)
    df = df.dropna()
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def encode(df):
    df = df.copy()
    df["Gender"] = df["Gender"].map(GENDER_MAP)
    df[TARGET] = df[TARGET].map(CLASS_MAP)
    return df


def split_data(df, test_size=0.2):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)


def cap_outliers(X_train, X_test):
    # bounds come from train only
    X_train, X_test = X_train.copy(), X_test.copy()
    for col in CAP_COLS:
        q1, q3 = X_train[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        X_train[col] = X_train[col].clip(low, high)
        X_test[col] = X_test[col].clip(low, high)
    return X_train, X_test


def scale(X_train, X_test):
    scaler = StandardScaler()
    X_train[SCALE_COLS] = scaler.fit_transform(X_train[SCALE_COLS])
    X_test[SCALE_COLS] = scaler.transform(X_test[SCALE_COLS])
    return X_train, X_test


def preprocess(raw_path, output_dir=None):
    """Run the full preprocessing pipeline and return (train_df, test_df)."""
    df = encode(clean_data(load_data(raw_path)))
    X_train, X_test, y_train, y_test = split_data(df)
    X_train, X_test = cap_outliers(X_train, X_test)
    X_train, X_test = scale(X_train, X_test)

    train_df = X_train.assign(**{TARGET: y_train.values})
    test_df = X_test.assign(**{TARGET: y_test.values})

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        train_df.to_csv(os.path.join(output_dir, "train_preprocessed.csv"), index=False)
        test_df.to_csv(os.path.join(output_dir, "test_preprocessed.csv"), index=False)

    return train_df, test_df


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=os.path.join(base, "..", "diabetes_raw", "diabetes.csv"))
    parser.add_argument("--output", default=os.path.join(base, "diabetes_preprocessing"))
    args = parser.parse_args()

    train_df, test_df = preprocess(args.input, args.output)
    print(f"Train: {train_df.shape} | Test: {test_df.shape}")
    print(f"Saved to {args.output}")
