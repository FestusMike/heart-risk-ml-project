from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.neighbors import KNeighborsClassifier

def make_pipelines(prep):
    return {
        "lr":  Pipeline([("prep", prep), ("clf", LogisticRegression(
            C=1.0, penalty="l2", solver="liblinear", class_weight="balanced", random_state=42))]),
        "lda": Pipeline([("prep", prep), ("clf", LDA(solver="svd"))]),
        "knn": Pipeline([("prep", prep), ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance"))]),
    }
