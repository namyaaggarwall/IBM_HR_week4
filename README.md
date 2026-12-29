# Week 4 HR Attrition Prediction

A beginner-friendly, reproducible binary classification example using the IBM HR Analytics Employee Attrition and Performance benchmark. The model demonstrates logistic regression; it is for coursework only and must not be used to make employment decisions about individuals.

## Files
- `data/WA_Fn-UseC_-HR-Employee-Attrition.csv`: input data copied from the Week 1 source.
- `src/train_model.py`: complete preprocessing, train/test split, model fitting, evaluation, and chart generation. Python standard library only.
- `results/`: model coefficients, preprocessing values, evaluation metrics, and held-out predictions.
- `figures/`: ROC curve and confusion matrix as SVG files.

## Run
From this folder, run `python src/train_model.py`. Python 3.9 or newer is recommended. The script uses seed 42 and a stratified 80/20 split. It overwrites generated files in `results/` and `figures/`.

## Method summary
Target: `Attrition` (Yes=1, No=0). Predictors: Age, MonthlyIncome, YearsAtCompany, YearsInCurrentRole, OverTime, BusinessTravel, Department, JobRole, and MaritalStatus. Numeric scaling parameters are fit using training rows only. Categorical predictors use one-hot indicators. The logistic model uses L2 regularization. Evaluation reports accuracy, precision, recall, specificity, F1, ROC AUC, and confusion counts at threshold 0.50.

## Limits
This is a single fictional benchmark snapshot. Results measure a random holdout from the same dataset, not external or future performance. Associations are not causal. No fairness audit, calibration assessment, or external validation is included. Do not use predictions to rank, hire, retain, or terminate employees.
