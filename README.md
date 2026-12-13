# Logistic Regression Practice — Customer Churn Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Data%20Simulation-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-DataFrames-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Logistic%20Regression-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

Hands-on machine learning practice script structured as interactive VS Code cells (`# %%`) to learn **Binary Classification** using **Logistic Regression**, feature scaling (`StandardScaler`), probability estimation (`predict_proba`), and classification evaluation metrics.

---

## Project Structure

```text
logistic-regression-practice/
├── 03_logistic_regression.py    # Predicting customer churn from usage & support features
└── README.md
```

---

## Script Overview

### `03_logistic_regression.py` — Customer Churn Prediction
- **Task:** Predicts whether a customer will churn (`1`) or stay (`0`) based on `MonthlyCharges`, `TenureMonths`, and `SupportTickets`.
- **Key Steps:**
  - Generates customer churn data using a sigmoid-based probability function.
  - Splits data with `stratify=y` to preserve class balance across train and test sets.
  - Applies `StandardScaler` (`fit_transform` on train, `transform` only on test to avoid data leakage).
  - Trains `LogisticRegression` and outputs both hard class predictions (`.predict()`) and churn probabilities (`.predict_proba()`).
  - Evaluates performance with **Accuracy**, **Confusion Matrix**, and **Classification Report**, then tests a new customer profile.

---

## How to Run

1. Install required libraries:

```bash
pip install numpy pandas scikit-learn
```

2. Run the script or execute cells interactively inside **VS Code** (`# %%`):

```bash
python 03_logistic_regression.py
```

---

## Key Concepts Practiced
- Binary classification and sigmoid probability mapping
- Stratified train/test splitting (`stratify=y`)
- Feature scaling with `StandardScaler` and preventing data leakage
- `.predict()` vs. `.predict_proba()`
- Accuracy, Confusion Matrix, and Precision / Recall / F1-Score