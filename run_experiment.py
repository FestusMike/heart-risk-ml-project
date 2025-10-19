from pathlib import Path
from src.data import load_uci_cleveland, train_test, NUMERIC, CATEGORIES
from src.features import make_preprocessor
from src.models import make_pipelines
from src.train import evaluate_models
from src.evaluate import plot_roc, plot_calibration, choose_threshold_for_sensitivity, plot_confmat_at_threshold

if __name__ == "__main__":
    Path("figures").mkdir(parents=True, exist_ok=True)
    Path("models").mkdir(parents=True, exist_ok=True)
    df = load_uci_cleveland(Path("data/cleveland.data"))
    X_train, X_test, y_train, y_test = train_test(df)
    print(f"Train: {X_train.shape}, Test: {X_test.shape}, PosRate(train)={y_train.mean():.3f}")
    prep = make_preprocessor(NUMERIC, CATEGORIES)
    models = make_pipelines(prep)
    df_res, fitted = evaluate_models(models, X_train, y_train, X_test, y_test)
    print(df_res.to_string(index=False))
    df_res.to_csv("figures/results_baseline.csv", index=False)
    plot_roc(fitted, X_test, y_test)              
    plot_calibration(fitted["lr"], X_test, y_test)
    th = choose_threshold_for_sensitivity(y_test, fitted["lr"].predict_proba(X_test)[:,1], target_sens=0.90)
    plot_confmat_at_threshold(fitted["lr"], X_test, y_test, th) 
    print(f"Chosen LR threshold for ~90% sensitivity: {th:.3f}")
