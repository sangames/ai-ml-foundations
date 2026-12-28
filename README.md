# AI and ML foundations

Five small analyses. Each starts from one question, runs from the command line and ends in a short report.

These began as coursework notebooks in the Post Graduate Program in AI and Machine Learning (Great Learning, University of Texas at Austin). I rebuilt them as one tested package.

| Question | Method | Answer |
|---|---|---|
| Do smokers cost a health insurer more? | Welch's t-test, rank test | [Yes, by about $23,600 on average](reports/insurance.md) |
| Who accepts a personal loan? | Decision tree | [High income with higher education or a larger family](reports/loan.md) |
| Which work visas get denied? | Gradient boosting | [The model finds about two in three denials](reports/visa.md) |
| Which bank customers will leave? | Gradient boosting | [The model finds about 85%, with many false alarms](reports/churn.md) |
| Can word counts sort good stock news from bad? | TF-IDF, logistic regression | [Barely](reports/news.md) |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[demo,test]"
pytest                          # needs no data files
streamlit run app.py            # the findings, on a page
python -m foundations loan      # run one analysis again
python -m foundations           # run them all
```

To run an analysis you need its data file, listed in [data/README.md](data/README.md). The numbers go to `reports/`.

## Deploy it

The page shows the saved reports, so it needs no data.

- **Container:** `docker build -t foundations . && docker run -p 8501:8501 foundations`
- **Streamlit Community Cloud:** choose this repository and `app.py`.

## Limits

- These are teaching datasets. The findings describe the files, not the wider world.
- The models are worked examples. None should decide a loan or a visa, or guide an investment.
