"""Model zoo. Every entry is a *factory* returning a fresh, unfitted sklearn
estimator (wrapped in a Pipeline with a StandardScaler where appropriate, so the
scaler is re-fit on the training fold only -- no preprocessing leakage)."""

from __future__ import annotations

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier


def _scaled(est):
    return Pipeline([("scaler", StandardScaler()), ("clf", est)])


def logreg():
    return _scaled(LogisticRegression(max_iter=2000, C=1.0))


def linsvm():
    # linear SVM with calibrated decision_function (probability via Platt off
    # for speed; AUC uses decision_function instead of predict_proba)
    return _scaled(SVC(kernel="linear", C=1.0))


def rbfsvm():
    return _scaled(SVC(kernel="rbf", C=4.0, gamma="scale", probability=False))


def rf():
    return RandomForestClassifier(
        n_estimators=200, max_features="sqrt", n_jobs=-1, random_state=0)


def hgb():
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, max_depth=None,
        l2_regularization=1.0, random_state=0)


def mlp():
    return _scaled(MLPClassifier(
        hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=300,
        early_stopping=True, random_state=0))


def knn():
    # Only used as an alternative *identity* classifier in the re-ID ablation
    # (exp8/leakaudit), to show rho and the ILI are not RF-specific. NOT part of
    # REGISTRY, so it never enters the disease-classification sweep.
    return _scaled(KNeighborsClassifier(n_neighbors=5))


# Registry: name -> factory. Spans linear, kernel, ensemble and neural families
# so we are not accused of only stress-testing weak models; the literature's
# inflated numbers come from exactly these high-capacity families. (Histogram
# gradient boosting was evaluated during development and shows the same leakage
# gap, but is omitted from the released sweep because it is prohibitively slow on
# the target commodity CPU; the hgb() factory is retained for completeness.)
REGISTRY = {
    "logreg": logreg,
    "linsvm": linsvm,
    "rbfsvm": rbfsvm,
    "rf": rf,
    "mlp": mlp,
}

# A lighter subset for expensive protocols (LOSO) on the larger gaitpdb dataset.
LIGHT = ["logreg", "rf"]
