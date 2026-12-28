"""Can word counts tell whether a stock news item is good or bad news?"""

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from .data import read

FILE = "stock_news.csv"
LABELS = [-1, 0, 1]


def run(data: Path) -> dict:
    df = read(data / FILE, {"Date", "News", "Label"})
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(class_weight="balanced", max_iter=2000),
    )
    # Items from one day often tell the same story, so a day is never split between training and test.
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    guess = cross_val_predict(model, df["News"], df["Label"], cv=folds, groups=df["Date"])
    most_common = df["Label"].mode()[0]
    return {
        "rows": len(df),
        "days": int(df["Date"].nunique()),
        "accuracy": round(float(accuracy_score(df["Label"], guess)), 3),
        "accuracy_if_always_neutral": round(float((df["Label"] == most_common).mean()), 3),
        "macro_f1": round(float(f1_score(df["Label"], guess, average="macro")), 3),
        "macro_f1_if_always_neutral": round(float(f1_score(df["Label"], [most_common] * len(df), average="macro")), 3),
        "rows_true_columns_guessed": {str(label): row for label, row in zip(LABELS, confusion_matrix(df["Label"], guess, labels=LABELS).tolist())},
    }
