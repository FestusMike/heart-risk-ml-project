import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

COLUMNS = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach",
        "exang","oldpeak","slope","ca","thal","num"]
NUMERIC = ["age","trestbps","chol","thalach","oldpeak"]
CATEGORIES = ["sex","cp","fbs","restecg","exang","slope","ca","thal"]

def load_uci_cleveland(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=COLUMNS, na_values=["?"])
    df["num"] = (df["num"] > 0).astype(int)
    for c in NUMERIC: df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CATEGORIES: df[c] = df[c].astype("category")
    return df

def train_test(df: pd.DataFrame, test_size=0.2, seed=42):
    X = df.drop(columns=["num"]); y = df["num"]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
