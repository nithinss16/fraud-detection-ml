# Credit Card Fraud Detection

A machine learning system to detect fraudulent credit card transactions using 
Python, scikit-learn, XGBoost, and SHAP explainability.

## Problem Statement

Credit card fraud is rare but costly. This dataset contains 284,807 transactions
with only 492 fraudulent cases (0.17%) — a severe class imbalance problem.
A naive model predicting "not fraud" for everything would be 99.83% accurate
but completely useless. This project addresses that challenge properly.

## Approach

1. **Exploratory Data Analysis** — understand the data distribution and imbalance
2. **Feature Scaling** — standardise the Amount column to match PCA features
3. **SMOTE** — synthetic oversampling to balance the training data
4. **Model Comparison** — train Logistic Regression, Random Forest, and XGBoost
5. **Evaluation** — use AUC-ROC, Precision, Recall, and F1 (not just accuracy)
6. **SHAP Analysis** — explain which features drive fraud predictions

## Results

| Model | AUC-ROC | Precision (Fraud) | Recall (Fraud) |
|---|---|---|---|
| Logistic Regression | 0.9700 | 0.06 | 0.92 |
| Random Forest | 0.9731 | 0.87 | 0.83 |
| XGBoost | **0.9753** | 0.69 | **0.87** |

**XGBoost** achieved the best AUC-ROC of 0.9753, catching 87% of real frauds.

## Key Insight

Accuracy is misleading for imbalanced datasets. A model predicting everything 
as normal would score 99.83% accuracy but catch zero frauds. AUC-ROC and 
Recall are the correct metrics here.

## SHAP Feature Importance

SHAP analysis identified V14 and V4 as the most influential features.
Low values of V14 strongly indicate fraudulent transactions.

![SHAP Bar Chart](shap_bar.png)
![SHAP Summary Plot](shap_summary.png)

## Tech Stack

- Python 3
- pandas, numpy
- scikit-learn
- XGBoost
- imbalanced-learn (SMOTE)
- SHAP
- matplotlib, seaborn

## How to Run

```bash
# Clone the repo
git clone https://github.com/nithinss16/fraud-detection-ml.git
cd fraud-detection-ml

# Install dependencies
pip install -r requirements.txt

# Download dataset from Kaggle
# https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# Place creditcard.csv in the project folder

# Run exploration
python3 explore.py

# Train models
python3 train.py

# SHAP analysis
python3 shap_analysis.py
```

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
by ULB Machine Learning Group — 284,807 transactions, 492 fraudulent cases.
