# Malligai Fibernet — Customer Churn Prediction and Support Ticket Classification

This project analyses broadband customer data, predicts potential customer churn and classifies customer support tickets using machine learning. It also evaluates data leakage, model fairness and prediction reliability.

## Setup

Requires Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

| Command | Purpose |
|---|---|
| `python prep.py` | Clean customer data and generate exploratory analysis charts. |
| `python train.py` | Train and evaluate churn prediction models, including leakage and fairness checks. |
| `python tickets.py "Net not working since morning"` | Classify a support ticket and display its prediction confidence. |

## Running tests

```bash
python -m pytest -v
```

The test suite covers data cleaning, model evaluation, ticket classification and the corrected machine learning utility functions.

## Results

- Cleaned customer dataset: 600 records.
- Balanced logistic regression recall: 0.600.
- Balanced logistic regression F1 score: 0.500.
- Ticket classification accuracy: 96.7%.
- Ticket classification macro F1 score: 0.963.
- Automated tests: 25 passing.

## Documentation

- `MODEL_CARD.md` — Model results, fairness, limitations and safe use.
- `BUGS.md` — Summary of the six identified bugs and their fixes.

Generated charts, cleaned datasets and evaluation metrics are saved in the `out/` directory when the programs are executed.