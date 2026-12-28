"""Do smokers cost a health insurer more, and does BMI differ between women and men?"""

from pathlib import Path

import pandas as pd
from scipy import stats

from .data import read

FILE = "AxisInsurance.csv"
COLUMNS = {"sex", "bmi", "smoker", "region", "charges"}


def compare_means(a: pd.Series, b: pd.Series, alternative: str = "two-sided") -> dict:
    """Welch's t-test, with the size of the difference and its 95% interval."""
    test = stats.ttest_ind(a, b, equal_var=False, alternative=alternative)
    # The interval is always two-sided, also where the test is one-sided.
    interval = stats.ttest_ind(a, b, equal_var=False).confidence_interval(0.95)
    rank = stats.mannwhitneyu(a, b, alternative=alternative)
    return {
        "difference": float(a.mean() - b.mean()),
        "interval_95": [float(interval.low), float(interval.high)],
        "p_value": float(test.pvalue),
        "rank_test_p_value": float(rank.pvalue),
    }


def run(data: Path) -> dict:
    df = read(data / FILE, COLUMNS).drop_duplicates()
    smoker = df["smoker"] == "yes"
    return {
        "rows": len(df),
        "charges_smokers_minus_others": compare_means(df.loc[smoker, "charges"], df.loc[~smoker, "charges"], "greater"),
        "bmi_women_minus_men": compare_means(df.loc[df["sex"] == "female", "bmi"], df.loc[df["sex"] == "male", "bmi"]),
        "smoking_by_region_p_value": float(stats.chi2_contingency(pd.crosstab(df["region"], df["smoker"])).pvalue),
    }
