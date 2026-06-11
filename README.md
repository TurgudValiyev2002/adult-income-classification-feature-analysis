# Adult Income Classification and Fairness Analysis

![Project overview](assets/readme_project_overview.png)

Figure: real Adult census records are cleaned, modeled, evaluated, and checked for group-level fairness differences.

## Motivation

Income classification is not only a predictive modeling task. Because the dataset contains demographic variables, we also need to inspect fairness-related behavior such as selection rates and error rates across groups.

## Project Goal

We trained income classifiers on the real Adult dataset and evaluated both predictive performance and group-level fairness metrics.

## Dataset

We used the real Adult dataset from OpenML. After removing missing values, the cleaned dataset contains 45,222 rows.

The target is whether income is greater than 50K.

## Tools

Python, pandas, NumPy, scikit-learn, and matplotlib.

## Methods

We trained:

- Logistic regression with balanced class weights
- Random forest with balanced class weights

Categorical variables were one-hot encoded. Numeric variables were standardized for logistic regression.

## Hyperparameters

| Model | Settings |
|---|---|
| Logistic regression | `max_iter=1200`, `class_weight="balanced"` |
| Random forest | 250 trees, max depth 14, min leaf size 4 |
| Test split | 25% stratified |
| Random seed | 42 |

## Results

| Model | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|
| Logistic regression | 0.8113 | 0.6900 | 0.9058 |
| Random forest | 0.8005 | 0.6855 | 0.9103 |

![ROC-AUC comparison](results/roc_auc_comparison.png)

![Feature importance](results/feature_importance.png)

## Fairness Check

The random forest had the highest ROC-AUC, so we used it for group analysis.

| Group Column | Group | Samples | TPR | FPR | Positive Prediction Rate |
|---|---|---:|---:|---:|---:|
| sex | Male | 7,625 | 0.9063 | 0.3290 | 0.5069 |
| sex | Female | 3,681 | 0.7285 | 0.0548 | 0.1377 |
| race | White | 9,735 | 0.8807 | 0.2425 | 0.4101 |
| race | Black | 1,044 | 0.8248 | 0.1047 | 0.1992 |
| race | Asian-Pac-Islander | 320 | 0.8824 | 0.2128 | 0.3906 |

![Selection rate by sex](results/selection_rate_by_sex.png)

## Interpretation

The models perform reasonably well, with ROC-AUC around 0.91. Logistic regression has slightly better accuracy and F1, while random forest has slightly better ROC-AUC.

The fairness analysis shows a large selection-rate gap by sex. The model predicts income greater than 50K much more often for Male than Female. Some of this reflects different observed label rates in the dataset, but the gap is still important and should not be ignored.

## Conclusion

This project now uses the real Adult dataset and includes fairness analysis. The main result is not only model accuracy; it is that predictive performance must be discussed together with group-level behavior.

## How To Run

```bash
pip install -r requirements.txt
python 1_real_adult_income_fairness.py
```
