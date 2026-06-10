# Report: Adult Income Classification Feature Analysis

## Motivation

We studied income classification to practice tabular preprocessing, model comparison, and feature interpretation.

## Dataset

The dataset is a controlled Adult-style table with age, education number, hours per week, capital gain, workclass, and income label. It is not the official UCI Adult dataset.

## Method

We used standardized numeric features, one-hot encoded workclass, logistic regression, and random forest.

## Hyperparameters

The test split was 25 percent. Random forest used 200 trees and maximum depth 5. Logistic regression used `max_iter=1000`.

## Results

Logistic regression achieved 0.7800 accuracy, 0.6333 F1, and 0.8409 ROC-AUC. Random forest achieved 0.7967 accuracy, 0.6433 F1, and 0.8388 ROC-AUC.

## Interpretation

Random forest was slightly better on accuracy and F1, but logistic regression was slightly better on ROC-AUC. The models are close, so the main value is the feature analysis rather than declaring one model clearly superior.

## Conclusion

The project is a useful first tabular classification workflow. The next step is to use the official dataset and evaluate fairness.
