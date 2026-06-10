# Adult Income Classification Feature Analysis

![Project overview](assets/readme_project_overview.png)

Figure: tabular classification workflow for Adult-style income prediction.


## Motivation

Income classification is a common tabular machine learning problem. It is useful for practicing preprocessing, model comparison, and feature interpretation. It also reminds us that social datasets require careful thinking about bias and fairness.

## Project Goal

We built a small Adult-style income classification experiment and compared logistic regression with random forest. The goal was to see which features drive the prediction and how the two models perform.

## Dataset

We used a controlled Adult-style tabular dataset with age, education number, weekly work hours, capital gain, workclass, and a binary income label. The dataset is not the official UCI Adult dataset; it is a local proxy so the project can run without external downloads.

## Tools

Python, NumPy, pandas, scikit-learn, and matplotlib.

## Method

Numeric features were standardized, and the categorical workclass feature was one-hot encoded. We trained logistic regression and random forest using a 75/25 train-test split.

## Hyperparameters

Random forest used `n_estimators=200`, `max_depth=5`, and `random_state=42`. Logistic regression used `max_iter=1000`.

## Results

| Model | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.7800 | 0.6333 | 0.8409 |
| Random Forest | 0.7967 | 0.6433 | 0.8388 |

Result files include the data table, model metrics, feature importance table, and feature importance figure.

## Interpretation

Random forest had slightly higher accuracy and F1, while logistic regression had slightly higher ROC-AUC. The difference is small, so the result should not be overinterpreted. Feature importance shows that education, work hours, age, and capital gain are useful predictors in this controlled dataset.

## Conclusion

This project gives a clean tabular classification workflow. A future version should use the official Adult dataset and include fairness analysis across sensitive groups.

## How To Run

```bash
pip install -r requirements.txt
python 1_income_feature_analysis.py
```
