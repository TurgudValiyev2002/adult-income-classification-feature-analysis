# Adult Income Classification Feature Analysis

## 1. Motivation

This lab uses a synthetic Adult-style income dataset because downloading UCI Adult may require internet. The goal is to practice tabular classification and feature interpretation without falsely claiming external data access.

## 2. Project Goal

Build a small, reproducible AI research lab with clear outputs and honest limitations.

## 3. Dataset, Paper, Or Problem Description

Dataset: synthetic Adult-style rows with age, education number, work hours, capital gain, and workclass.

## 4. Tools

Tools: Python, NumPy, pandas, scikit-learn, matplotlib.

## 5. Models Or Methods

Methods: logistic regression and random forest.

## 6. Hyperparameters When Relevant

Hyperparameters: 25 percent test split, random forest n_estimators=200, max_depth=5.

## 7. Results

Results include model metrics, synthetic data, feature importance, and a figure.

## 8. Interpretation Of Results

Interpretation: education, hours, and capital gain should dominate because the generator makes them predictive.

## 9. Conclusion

Conclusion: feature analysis is useful, but conclusions about real society require the real dataset and fairness analysis.

## 10. How To Run

```bash
pip install -r requirements.txt
python 1_*.py
```
