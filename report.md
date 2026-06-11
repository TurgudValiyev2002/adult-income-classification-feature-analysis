# One-Page Report: Adult Income Classification and Fairness

## Motivation

The previous version used a synthetic Adult-style dataset. We replaced it with the real Adult dataset and added fairness metrics because demographic variables make this more than a simple accuracy task.

## Dataset

We used the Adult dataset from OpenML. After removing rows with missing values, 45,222 rows remained. The target is income greater than 50K.

## Method

We trained logistic regression and random forest models with balanced class weights. We one-hot encoded categorical features and standardized numeric features for logistic regression. We also measured group-level true positive rate, false positive rate, and positive prediction rate for sex and race.

## Results

Logistic regression achieved 0.8113 accuracy, 0.6900 F1, and 0.9058 ROC-AUC. Random forest achieved 0.8005 accuracy, 0.6855 F1, and 0.9103 ROC-AUC.

## Fairness Interpretation

For the random forest, the positive prediction rate was 0.5069 for Male and 0.1377 for Female. This is a large group difference. The actual positive label rate also differs by group, but the model behavior still needs careful interpretation.

## Conclusion

The project now uses real data and reports both predictive and fairness metrics. The main lesson is that a model can have good ROC-AUC while still showing strong group-level disparities.
