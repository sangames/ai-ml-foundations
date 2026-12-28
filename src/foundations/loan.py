"""Which bank customers are likely to accept a personal loan?"""

from pathlib import Path

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

from .data import read

FILE = "Loan_Modelling.csv"
# ID and post code say nothing general about a customer. Experience is almost the same as age, and has impossible negative values.
FEATURES = ["Age", "Income", "Family", "CCAvg", "Education", "Mortgage", "Securities_Account", "CD_Account", "Online", "CreditCard"]
TARGET = "Personal_Loan"


def run(data: Path) -> dict:
    df = read(data / FILE, {*FEATURES, TARGET})
    x_train, x_test, y_train, y_test = train_test_split(df[FEATURES], df[TARGET], test_size=0.3, stratify=df[TARGET], random_state=42)
    # The size of the tree is chosen inside the training rows, so the test rows are used once.
    search = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        {"max_depth": [3, 4, 5, 6], "min_samples_leaf": [5, 10, 20]},
        scoring="f1",
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
    ).fit(x_train, y_train)
    tree = search.best_estimator_
    (_, false_alarm), (missed, found) = confusion_matrix(y_test, tree.predict(x_test)).tolist()
    weight = dict(zip(FEATURES, tree.feature_importances_.round(3).tolist()))
    return {
        "test_rows": len(y_test),
        "accepted_in_test": missed + found,
        "found": found,
        "false_alarms": false_alarm,
        "settings": search.best_params_,
        "importance": dict(sorted(weight.items(), key=lambda item: -item[1])),
        "rules": export_text(tree, feature_names=FEATURES).splitlines(),
    }
