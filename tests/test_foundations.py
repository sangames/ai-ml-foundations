"""The datasets aren't in the repository, so these tests use small made-up ones where the right answer is known."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from foundations import churn, insurance, loan, news, visa
from foundations.__main__ import ANALYSES, main

RNG = np.random.default_rng(0)
REPORTS = Path(__file__).parents[1] / "reports"


def loan_rows(n=600):
    df = pd.DataFrame({name: RNG.integers(0, 5, n) for name in loan.FEATURES})
    df["Income"] = RNG.integers(10, 200, n)
    df[loan.TARGET] = (df["Income"] > 150).astype(int)
    return df


def visa_rows(n=400):
    df = pd.DataFrame({name: RNG.choice(["a", "b"], n) for name in visa.CATEGORIES})
    df["unit_of_wage"] = RNG.choice(list(visa.PER_YEAR), n)
    yearly = RNG.integers(20_000, 150_000, n)
    df["prevailing_wage"] = yearly / df["unit_of_wage"].map(visa.PER_YEAR)
    df["no_of_employees"], df["yr_of_estab"] = 100, 2000
    df[visa.TARGET] = np.where(yearly < 60_000, "Denied", "Certified")
    return df


def test_insurance_finds_a_known_difference(tmp_path):
    n = 200
    df = pd.DataFrame({"sex": ["female", "male"] * (n // 2), "bmi": RNG.normal(30, 5, n), "smoker": ["yes"] * 50 + ["no"] * 150, "region": RNG.choice(["n", "s"], n)})
    df["charges"] = RNG.normal(1000, 100, n) + 500 * (df["smoker"] == "yes")
    df.to_csv(tmp_path / insurance.FILE, index=False)
    result = insurance.run(tmp_path)["charges_smokers_minus_others"]
    low, high = result["interval_95"]
    assert low < 500 < high and result["p_value"] < 0.001


def test_insurance_counts_a_repeated_row_once(tmp_path):
    df = pd.DataFrame({"sex": ["female", "male"] * 4, "bmi": range(20, 28), "smoker": ["yes", "yes", "no", "no"] * 2, "region": ["n", "s", "s", "n"] * 2, "charges": range(8)})
    pd.concat([df, df.head(1)]).to_csv(tmp_path / insurance.FILE, index=False)
    assert insurance.run(tmp_path)["rows"] == 8


def test_loan_tree_finds_the_real_rule(tmp_path):
    loan_rows().to_csv(tmp_path / loan.FILE, index=False)
    result = loan.run(tmp_path)
    assert next(iter(result["importance"])) == "Income"
    assert result["found"] >= 0.9 * result["accepted_in_test"]


def test_visa_wages_are_compared_per_year(tmp_path):
    df = visa_rows()
    prepared = visa.prepare(pd.DataFrame([dict(df.iloc[0], unit_of_wage=u, prevailing_wage=w) for u, w in (("Hour", 50), ("Year", 104_000))]))
    assert prepared["yearly_wage"].tolist() == [104_000, 104_000]
    df.to_csv(tmp_path / visa.FILE, index=False)
    assert visa.run(tmp_path)["roc_auc"] > 0.95


def test_visa_treats_a_negative_staff_count_as_unknown():
    df = visa_rows(4)
    df.loc[0, "no_of_employees"] = -5
    assert visa.prepare(df)["no_of_employees"].isna().tolist() == [True, False, False, False]


def test_churn_finds_the_real_rule_without_country_or_gender(tmp_path):
    n = 600
    df = pd.DataFrame({name: RNG.integers(0, 5, n) for name in churn.FEATURES})
    df["Age"] = RNG.integers(18, 80, n)
    df["Geography"], df["Gender"] = RNG.choice(["F", "S"], n), RNG.choice(["Female", "Male"], n)
    df[churn.TARGET] = (df["Age"] > 60).astype(int)
    df.to_csv(tmp_path / churn.FILE, index=False)
    result = churn.run(tmp_path)
    assert result["roc_auc"] > 0.95
    assert not set(churn.PERSONAL) & set(churn.FEATURES)


def test_news_scores_every_item_once(tmp_path):
    words = {-1: "shares fell on weak sales", 0: "the company held a meeting", 1: "shares rose on strong sales"}
    rows = [{"Date": f"2019-01-{day:02}", "News": text, "Label": label} for day in range(1, 21) for label, text in words.items()]
    pd.DataFrame(rows).to_csv(tmp_path / news.FILE, index=False)
    result = news.run(tmp_path)
    assert (result["rows"], result["days"], result["accuracy"]) == (60, 20, 1.0)


def test_wrong_or_missing_files_stop_with_a_message(tmp_path, capsys):
    (tmp_path / insurance.FILE).write_text("sex\nmale\n")
    for name in ("insurance", "loan"):
        with pytest.raises(SystemExit) as stop:
            main([name, "--data", str(tmp_path), "--reports", str(tmp_path / "out")])
        assert stop.value.code == 1
    assert "has no column" in capsys.readouterr().err


@pytest.mark.parametrize("name", ANALYSES)
def test_each_analysis_has_its_report(name):
    assert json.loads((REPORTS / f"{name}.json").read_text())
    assert (REPORTS / f"{name}.md").read_text().startswith("**")
