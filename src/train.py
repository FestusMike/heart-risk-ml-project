from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

def evaluate_models(models: dict, X_train, y_train, X_test, y_test, save_dir="models"):
    Path(save_dir).mkdir(exist_ok=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows, fitted = [], {}
    for name, pipe in models.items():
        auc_cv = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        y_pred = pipe.predict(X_test)
        if hasattr(pipe, "predict_proba"):
            y_score = pipe.predict_proba(X_test)[:, 1]
        elif hasattr(pipe, "decision_function"):
            y_score = pipe.decision_function(X_test)
        else:
            y_score = None
        auc = roc_auc_score(y_test, y_score) if y_score is not None else float("nan")
        rows.append({"model": name, "roc_auc_cv_mean": auc_cv.mean(), "roc_auc_cv_std": auc_cv.std(),
                     "roc_auc_test": auc, "f1_macro_test": f1_score(y_test, y_pred, average="macro"),
                     "acc_test": accuracy_score(y_test, y_pred)})
        joblib.dump(pipe, f"{save_dir}/{name}.joblib")
    return pd.DataFrame(rows).sort_values("roc_auc_test", ascending=False), fitted
