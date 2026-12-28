"""Which bank customers are likely to leave?"""

from pathlib import Path

import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, fbeta_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from .data import read

FILE = "bank.csv"
FEATURES = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]
# Left out of the model, and only used to measure what leaving them out costs.
PERSONAL = ["Geography", "Gender"]
TARGET = "Exited"
FOLDS = StratifiedKFold(5, shuffle=True, random_state=42)


def build(personal: list[str]):
    return make_pipeline(
        make_column_transformer((OneHotEncoder(handle_unknown="ignore", sparse_output=False), personal), remainder="passthrough"),
        HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, max_iter=150, random_state=42),
    )


def choose_threshold(y, chance) -> float:
    """F2 counts a missed leaver more than a needless call."""
    steps = np.linspace(0.05, 0.95, 91)
    return round(float(max(steps, key=lambda t: fbeta_score(y, chance >= t, beta=2, zero_division=0))), 2)


def run(data: Path) -> dict:
    df = read(data / FILE, {*FEATURES, *PERSONAL, TARGET})
    train, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=42)
    # Both choices are made on the training rows. The test rows are scored once.
    out_of_fold = {
        name: cross_val_predict(build(extra), train[FEATURES + extra], train[TARGET], cv=FOLDS, method="predict_proba")[:, 1]
        for name, extra in (("without", []), ("with", PERSONAL))
    }
    threshold = choose_threshold(train[TARGET], out_of_fold["without"])
    chance = build([]).fit(train[FEATURES], train[TARGET]).predict_proba(test[FEATURES])[:, 1]
    (_, false_alarms), (missed, found) = confusion_matrix(test[TARGET], chance >= threshold).tolist()
    return {
        "test_rows": len(test),
        "left_in_test": missed + found,
        "found": found,
        "false_alarms": false_alarms,
        "threshold": threshold,
        "roc_auc": round(float(roc_auc_score(test[TARGET], chance)), 3),
        "training_roc_auc_without_country_and_gender": round(float(roc_auc_score(train[TARGET], out_of_fold["without"])), 3),
        "training_roc_auc_with_country_and_gender": round(float(roc_auc_score(train[TARGET], out_of_fold["with"])), 3),
    }
