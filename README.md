# Heart-Risk ML (UCI Cleveland)

Tiny, reproducible baseline for heart-disease screening on **UCI Cleveland**.

**Models:** Logistic Regression (L2, balanced), LDA, KNN (distance)  
**Split:** 80/20 stratified (train n=242, test n=61) — PosRate(train)=0.459  
**Primary metric:** ROC-AUC (test)  
**Baseline (test):** LR **0.966**, KNN **0.959**, LDA **0.958**  
**Threshold (screening):** 0.537 ≈ 90% sensitivity

**Run it**
```bash
pip install -r requirements.txt
python run_experiment.py
