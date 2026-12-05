# Machine Learning Model Comparison

Two independent Python experiments comparing supervised machine learning algorithms using datasets included in scikit-learn.

## Experiments

| Script | Dataset | Models | Evaluation metrics |
| --- | --- | --- | --- |
| `diabetes_regression.py` | Diabetes | SVR, Decision Tree Regressor, Linear Regression | R², MSE, MAE |
| `wine_classification.py` | Wine | SVC, KNN, Logistic Regression | Accuracy, weighted precision, recall and F1 |

Both experiments use an 80/20 train/test split with random state 42. Scaling is fitted only on the training set and applied to the test set.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python diabetes_regression.py
python wine_classification.py
```

Each script prints a comparison table of its evaluation metrics. No external dataset download is required. These experiments are educational, not clinical prediction tools.
