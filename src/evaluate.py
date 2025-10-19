import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import RocCurveDisplay, ConfusionMatrixDisplay, precision_recall_curve

def plot_roc(models, X_test, y_test, out="figures/roc_test.png"):
    plt.figure()
    for name, pipe in models.items():
        if hasattr(pipe, "predict_proba"):
            RocCurveDisplay.from_estimator(pipe, X_test, y_test, name=name)
        elif hasattr(pipe, "decision_function"):
            RocCurveDisplay.from_estimator(pipe, X_test, y_test, name=name)
    plt.title("ROC (test)")
    plt.savefig(out, bbox_inches="tight"); plt.close()

def plot_calibration(model, X_test, y_test, out="figures/calibration_lr.png"):
    plt.figure()
    CalibrationDisplay.from_estimator(model, X_test, y_test, n_bins=10)
    plt.title("Calibration (test)")
    plt.savefig(out, bbox_inches="tight"); plt.close()

def choose_threshold_for_sensitivity(y_true, y_score, target_sens=0.90):
    precisions, recalls, thresh = precision_recall_curve(y_true, y_score)
    mask = recalls >= target_sens
    if not np.any(mask): 
        idx = np.argmax(recalls)
    else:
        idx = np.argmax(precisions[mask])
        idx = np.arange(len(precisions))[mask][idx]
    th = 0.5 if idx==len(thresh) else thresh[idx]
    return float(th)

def plot_confmat_at_threshold(model, X_test, y_test, threshold, out="figures/confusion_matrix.png"):
    import numpy as np
    y_prob = model.predict_proba(X_test)[:,1]
    y_pred = (y_prob >= threshold).astype(int)
    plt.figure()
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title(f"Confusion Matrix @ threshold={threshold:.2f}")
    plt.savefig(out, bbox_inches="tight"); plt.close()
