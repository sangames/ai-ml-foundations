"""Which work visa applications are likely to be denied?"""

from pathlib import Path

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from .data import read

FILE = "EasyVisa.csv"
CATEGORIES = ["continent", "education_of_employee", "has_job_experience", "requires_job_training", "region_of_employment", "unit_of_wage", "full_time_position"]
NUMBERS = ["no_of_employees", "yr_of_estab", "prevailing_wage"]
TARGET = "case_status"
PER_YEAR = {"Hour": 2080, "Week": 52, "Month": 12, "Year": 1}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    x = df[CATEGORIES + NUMBERS].copy()
    x["no_of_employees"] = x["no_of_employees"].where(x["no_of_employees"] > 0)  # A few companies have fewer than no staff.
    x["yearly_wage"] = x["prevailing_wage"] * x["unit_of_wage"].map(PER_YEAR)
    return x


def run(data: Path) -> dict:
    df = read(data / FILE, {*CATEGORIES, *NUMBERS, TARGET})
    denied = (df[TARGET] == "Denied").astype(int)
    x_train, x_test, y_train, y_test = train_test_split(prepare(df), denied, test_size=0.2, stratify=denied, random_state=42)
    model = make_pipeline(
        make_column_transformer((OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES), remainder="passthrough"),
        HistGradientBoostingClassifier(class_weight="balanced", learning_rate=0.05, max_leaf_nodes=15, random_state=42),
    ).fit(x_train, y_train)
    chance = model.predict_proba(x_test)[:, 1]
    (cleared, false_alarm), (missed, found) = confusion_matrix(y_test, chance >= 0.5).tolist()
    return {
        "test_rows": len(y_test),
        "denied_in_test": missed + found,
        "found": found,
        "false_alarms": false_alarm,
        "accuracy": round((cleared + found) / len(y_test), 3),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, chance >= 0.5)), 3),
        "roc_auc": round(float(roc_auc_score(y_test, chance)), 3),
        "accuracy_if_all_certified": round(float((y_test == 0).mean()), 3),
    }
