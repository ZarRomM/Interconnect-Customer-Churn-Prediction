# Interconnect: Customer Churn Prediction

> **Work in progress:** hyperparameter tuning with CV, threshold analysis and model interpretation are still pending.

## Problem
Predict which customers of a telecom operator are about to cancel their contract, so they can receive retention offers.

## Data
Four tables joined by customer ID (7,043 customers): contract, personal data, internet and phone services.

## Approach
1. Table merging and feature engineering (contract tenure, services).
2. Comparison of logistic regression, decision tree, Random Forest, XGBoost, LightGBM and CatBoost inside scikit-learn pipelines.
3. Evaluation with ROC-AUC as primary metric.

## Results

| Metric | Value |
|---|---|
| Model | CatBoost (default parameters) |
| Test ROC-AUC | 0.868 |
| Logistic regression ROC-AUC | 0.854 |

## Notebook
[`interconnect_churn_prediction.ipynb`](interconnect_churn_prediction.ipynb)

## How to run
The dataset is not redistributed in this repository. The notebook keeps the outputs of the original run so results can be reviewed without executing it.

## Tech stack
Python · pandas · scikit-learn · CatBoost · XGBoost · LightGBM

---
Author: **Mauricio Zárate Romero** · [LinkedIn](https://www.linkedin.com/in/mzarom) · [GitHub](https://github.com/ZarRomM)
