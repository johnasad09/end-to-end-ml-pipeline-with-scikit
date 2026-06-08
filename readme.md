# Telco Customer Churn Prediction

## Objective
Predict which telecom customers are likely to cancel their subscription so the business can intervene with targeted retention offers.

## Approach
Built a scikit-learn Pipeline (preprocessing, feature selection, classification) for two models — Logistic Regression and Random Forest. Used GridSearchCV with StratifiedKFold for tuning and F1 scoring to handle class imbalance.

## Key Results
- Random Forest outperformed Logistic Regression on F1 score for churners
- `predict_proba()` allows ranking customers by churn risk for smarter resource allocation
- Best pipeline saved via joblib for direct use on new raw data
