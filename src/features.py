from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline

def make_preprocessor(numeric, categoricals):
    num_pipe = [("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler())]
    cat_pipe = [("impute", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False) )]
    return ColumnTransformer([
        ("num",   make_pipeline(*[s for _, s in num_pipe]), numeric),
        ("cat",   make_pipeline(*[s for _, s in cat_pipe]), categoricals),
    ])
