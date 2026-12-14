# Interconnect: Customer Churn Prediction

## Problem
Interconnect, a telecom operator, wants to predict which customers are about to cancel their contract so it can offer them retention promotions. Primary metric: ROC-AUC.

## Data
Four tables joined by customer ID (7,043 customers): contract and billing, personal data, internet services and phone services. The target is 1 when the contract has an end date.

## Approach
1. Data cleaning, integration of the four tables and validation (missing values, leakage, identifiers, future information).
2. Feature engineering (contract tenure, services) and a train/test split.
3. A single scikit-learn preprocessing pipeline (ColumnTransformer) shared by every model, so the comparison is fair and there is no train/inference mismatch.
4. Six models compared under the same protocol: logistic regression (baseline), decision tree, Random Forest, XGBoost, LightGBM and CatBoost.
5. Hyperparameter search with cross-validation on the best model, final validation (confusion matrix, ROC curve) and feature importance.

## Results (test set)

| Model | ROC-AUC |
|---|---|
| **CatBoost (tuned)** | **0.869** |
| CatBoost | 0.868 |
| LightGBM | 0.862 |
| XGBoost | 0.857 |
| Logistic regression (baseline) | 0.854 |
| Random Forest | 0.839 |
| Decision tree | 0.665 |

Final model: tuned CatBoost (depth 4, 200 iterations, learning rate 0.1), accuracy 0.816, precision 0.70, recall 0.53, F1 0.61. The most important features are tenure, contract type and monthly charges: new customers on month-to-month contracts with higher charges are the highest-risk segment, so retention should focus on tenure milestones and contract-migration incentives.

## Notebooks
- [`interconnect_work_plan.ipynb`](interconnect_work_plan.ipynb): exploratory analysis and work plan
- [`interconnect_churn_prediction.ipynb`](interconnect_churn_prediction.ipynb): full ML solution (preprocessing, training, tuning, evaluation, feature importance, conclusions)
- [`interconnect_solution_report.ipynb`](interconnect_solution_report.ipynb): executive report of the solution

## How to run
The dataset is not redistributed in this repository. The notebooks keep the outputs of the original run so the results can be reviewed without executing them.

## Tech stack
Python · pandas · scikit-learn (Pipeline, ColumnTransformer) · CatBoost · LightGBM · XGBoost · matplotlib · seaborn

---
Author: **Mauricio Zárate Romero** · [LinkedIn](https://www.linkedin.com/in/mzarom) · [GitHub](https://github.com/ZarRomM)
