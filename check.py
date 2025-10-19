import pandas as pd
cols = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach",
        "exang","oldpeak","slope","ca","thal","num"]
df = pd.read_csv("data/cleveland.data", header=None, names=cols, na_values=["?"])
print("Shape:", df.shape)            
print("Head:\n", df.head(3))
print("NaNs per col:\n", df.isna().sum())
print("Raw target counts:\n", df["num"].value_counts())
df["num"] = (df["num"] > 0).astype(int)
print("Binarized target counts:\n", df["num"].value_counts())
