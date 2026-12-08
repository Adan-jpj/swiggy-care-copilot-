# Modelling report

## K-Means selection

|   k |   inertia |   silhouette |
|----:|----------:|-------------:|
|   2 |  1473.63  |     0.533694 |
|   3 |   465.906 |     0.700049 |
|   4 |   362.448 |     0.58247  |
|   5 |   305.233 |     0.577652 |
|   6 |   260.35  |     0.491857 |

Selected K=3: it has the strongest silhouette score (0.7000), while inertia drops sharply from K=2 to K=3 and then more gradually. This gives a compact, well-separated three-segment summary.

## Segment profiles

|   segment |   customers |   orders |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   refund_rate |
|----------:|------------:|---------:|------------------:|----------------------:|-----------------------:|--------------:|
|         0 |         366 |      675 |           2.3437  |               326.399 |                61.7067 |     0.114074  |
|         1 |         412 |     2605 |          14.6637  |               278.55  |               701.584  |     0.0990403 |
|         2 |         270 |      720 |           5.36806 |               743.799 |               499.356  |     0.127778  |

Business labels: segment 0 = New/occasional customers; segment 1 = Loyal frequent customers; segment 2 = Established high-AOV customers.

## Split counts

| split   |    0 |   1 |
|:--------|-----:|----:|
| train   | 2858 | 342 |
| test    |  715 |  85 |

Always-no-refund baseline accuracy: 0.8938. Accuracy is poor here because the majority class already gives a high score while missing every refund request. It also hides the cost asymmetry between false negatives and false positives.

## Untuned model metrics and cross-validation

| model         |   precision |    recall |       f1 |   roc_auc |   cv_auc_mean |   cv_auc_std |
|:--------------|------------:|----------:|---------:|----------:|--------------:|-------------:|
| logistic      |    0.227642 | 0.658824  | 0.338369 |  0.789453 |      0.762044 |    0.016975  |
| random_forest |    0.75     | 0.176471  | 0.285714 |  0.763036 |      0.723975 |    0.0163501 |
| xgboost       |    1        | 0.0941176 | 0.172043 |  0.790004 |      0.766579 |    0.0334244 |

GridSearchCV evaluates 27 RF combinations (3×3×3); RandomizedSearchCV evaluates 5 XGBoost combinations. RF best parameters: `{'model__max_depth': 3, 'model__min_samples_leaf': 3, 'model__n_estimators': 30}` (CV ROC AUC 0.7515). XGBoost best parameters: `{'model__subsample': 0.7, 'model__n_estimators': 30, 'model__max_depth': 2, 'model__learning_rate': 0.07, 'model__colsample_bytree': 0.7}` (CV ROC AUC 0.7744). Champion selected by CV score: **xgb_tuned** (0.7744), not by test score.

## Threshold cost table

|   threshold |   tn |   fp |   fn |   tp |   precision |   recall |       f1 |   cost_inr |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|---------:|-----------:|
|         0.2 |  659 |   56 |   47 |   38 |    0.404255 | 0.447059 | 0.424581 |       6480 |
|         0.3 |  702 |   13 |   61 |   24 |    0.648649 | 0.282353 | 0.393443 |       7515 |
|         0.4 |  714 |    1 |   65 |   20 |    0.952381 | 0.235294 | 0.377358 |       7815 |
|         0.5 |  715 |    0 |   70 |   15 |    1        | 0.176471 | 0.3      |       8400 |

Chosen threshold: **0.2**. This cost comparison is explicitly made on the test set as required by the brief; it is a test-informed operational threshold and therefore has optimistic selection bias.

## Logistic regression confusion matrix (test set)

| Actual \ Predicted | No refund | Refund |
|---|---:|---:|
| No refund | 525 | 190 |
| Refund | 29 | 56 |

Precision=0.2276, recall=0.6588, F1=0.3384, ROC AUC=0.7895.

## Tuned-model test metrics

| model               |   precision |   recall |       f1 |   roc_auc |
|:--------------------|------------:|---------:|---------:|----------:|
| Tuned Random Forest |    0.232365 | 0.658824 | 0.343558 |  0.768425 |
| Tuned XGBoost       |    1        | 0.176471 | 0.3      |  0.79429  |

## Training-versus-cross-validation gap

| model               |   train ROC AUC |   CV ROC AUC |       gap |
|:--------------------|----------------:|-------------:|----------:|
| Logistic regression |        0.799742 |     0.762044 | 0.0376985 |
| Random forest       |        0.999993 |     0.723975 | 0.276018  |
| XGBoost             |        0.807864 |     0.766579 | 0.0412848 |

## L1 versus L2 regularization

L2 logistic regression has 0 exactly-zero coefficients; L1 (`liblinear`, C=1) has 14. L1 removes: `num__promised_eta_min, num__actual_delivery_min, num__value_per_item, num__city_tier_Tier-2, num__cuisine_category_North Indian, num__payment_mode_Wallet, cat__city_Bengaluru, cat__city_Chennai, cat__city_Jaipur, cat__membership_level_Basic, cat__membership_level_Gold, cat__distance_band_Medium, cat__segment_1, cat__segment_2`. The L1 model is sparse; L2 retains all coefficients.

## Random-forest out-of-bag score and importance

OOB score: **0.9009**.

| feature                   |   importance |
|:--------------------------|-------------:|
| num__delay_ratio          |    0.123574  |
| num__delay_min            |    0.109095  |
| num__actual_delivery_min  |    0.0884837 |
| num__restaurant_rating    |    0.0577413 |
| num__value_per_item       |    0.0499356 |
| num__order_value_inr      |    0.0483699 |
| num__delivery_distance_km |    0.048     |
| num__avg_order_value_inr  |    0.0460142 |
| num__customer_tenure_days |    0.0455016 |
| num__promised_eta_min     |    0.043363  |

Permutation importance on the test set (`scoring=roc_auc`, five repeats), for the same ten features:

| feature                   |   importance_mean |   importance_std |
|:--------------------------|------------------:|-----------------:|
| num__delay_ratio          |      -0.00193336  |      0.000906039 |
| num__delay_min            |      -0.00219334  |      0.00312744  |
| num__actual_delivery_min  |       0.000890169 |      0.00508785  |
| num__restaurant_rating    |      -0.00103167  |      0.00485151  |
| num__value_per_item       |       0.0406532   |      0.00757838  |
| num__order_value_inr      |      -0.00287289  |      0.00126116  |
| num__delivery_distance_km |      -0.00824517  |      0.00333635  |
| num__avg_order_value_inr  |       0.00696668  |      0.00150471  |
| num__customer_tenure_days |       0.0313649   |      0.00916265  |
| num__promised_eta_min     |      -0.00409543  |      0.00441362  |

The top impurity features (delay ratio, delay minutes, actual delivery time and restaurant rating) are plausible care-risk drivers, so their ranking makes operational sense. However, permutation importance on the same ten features shows near-zero or negative incremental contribution for most delay/rating/value columns, likely because correlated variables share information; `value_per_item` and `customer_tenure_days` carry the clearest independent signal. Impurity importance is not causal evidence.

## Fairness check at RISK_THRESHOLD=0.20

| group   |   n |   positives |   predicted_risky_share |   recall |   precision |
|:--------|----:|------------:|------------------------:|---------:|------------:|
| Metro   | 634 |          67 |                0.105678 | 0.447761 |    0.447761 |
| Tier-2  | 166 |          18 |                0.162651 | 0.444444 |    0.296296 |

Demographic-parity gap (absolute predicted-risk share difference): 0.0570. Recall gap: 0.0033. Precision gap: 0.1515. The predicted-risk share and precision gaps merit review; recall is similar. Tier-2 has only 18 positive test cases, so these are indicative rather than conclusive. A mitigation to test is subgroup calibration/threshold review on a larger, representative validation sample, with human review retained for high-risk cases.

## Logistic regression confusion matrix (test set)

| Actual \ Predicted | No refund | Refund |
|---|---:|---:|
| No refund | 525 | 190 |
| Refund | 29 | 56 |

Precision=0.2276, recall=0.6588, F1=0.3384, ROC AUC=0.7895.

## Tuned-model test metrics

| model               |   precision |   recall |       f1 |   roc_auc |
|:--------------------|------------:|---------:|---------:|----------:|
| Tuned Random Forest |    0.232365 | 0.658824 | 0.343558 |  0.768425 |
| Tuned XGBoost       |    1        | 0.176471 | 0.3      |  0.79429  |

## Training-versus-cross-validation gap

| model               |   train ROC AUC |   CV ROC AUC |       gap |
|:--------------------|----------------:|-------------:|----------:|
| Logistic regression |        0.799742 |     0.762044 | 0.0376985 |
| Random forest       |        0.999993 |     0.723975 | 0.276018  |
| XGBoost             |        0.807864 |     0.766579 | 0.0412848 |

## L1 versus L2 regularization

L2 logistic regression has 0 exactly-zero coefficients; L1 (`liblinear`, C=1) has 14. L1 removes: `num__promised_eta_min, num__actual_delivery_min, num__value_per_item, num__city_tier_Tier-2, num__cuisine_category_North Indian, num__payment_mode_Wallet, cat__city_Bengaluru, cat__city_Chennai, cat__city_Jaipur, cat__membership_level_Basic, cat__membership_level_Gold, cat__distance_band_Medium, cat__segment_1, cat__segment_2`. The L1 model is sparse; L2 retains all coefficients.

## Random-forest out-of-bag score and importance

OOB score: **0.9009**.

| feature                   |   importance |
|:--------------------------|-------------:|
| num__delay_ratio          |    0.123574  |
| num__delay_min            |    0.109095  |
| num__actual_delivery_min  |    0.0884837 |
| num__restaurant_rating    |    0.0577413 |
| num__value_per_item       |    0.0499356 |
| num__order_value_inr      |    0.0483699 |
| num__delivery_distance_km |    0.048     |
| num__avg_order_value_inr  |    0.0460142 |
| num__customer_tenure_days |    0.0455016 |
| num__promised_eta_min     |    0.043363  |

Permutation importance on the test set (`scoring=roc_auc`, five repeats), for the same ten features:

| feature                   |   importance_mean |   importance_std |
|:--------------------------|------------------:|-----------------:|
| num__delay_ratio          |      -0.00193336  |      0.000906039 |
| num__delay_min            |      -0.00219334  |      0.00312744  |
| num__actual_delivery_min  |       0.000890169 |      0.00508785  |
| num__restaurant_rating    |      -0.00103167  |      0.00485151  |
| num__value_per_item       |       0.0406532   |      0.00757838  |
| num__order_value_inr      |      -0.00287289  |      0.00126116  |
| num__delivery_distance_km |      -0.00824517  |      0.00333635  |
| num__avg_order_value_inr  |       0.00696668  |      0.00150471  |
| num__customer_tenure_days |       0.0313649   |      0.00916265  |
| num__promised_eta_min     |      -0.00409543  |      0.00441362  |

The top impurity features (delay ratio, delay minutes, actual delivery time and restaurant rating) are plausible care-risk drivers, so their ranking makes operational sense. However, permutation importance on the same ten features shows near-zero or negative incremental contribution for most delay/rating/value columns, likely because correlated variables share information; `value_per_item` and `customer_tenure_days` carry the clearest independent signal. Impurity importance is not causal evidence.

## Fairness check at RISK_THRESHOLD=0.20

| group   |   n |   positives |   predicted_risky_share |   recall |   precision |
|:--------|----:|------------:|------------------------:|---------:|------------:|
| Metro   | 634 |          67 |                0.105678 | 0.447761 |    0.447761 |
| Tier-2  | 166 |          18 |                0.162651 | 0.444444 |    0.296296 |

Demographic-parity gap (absolute predicted-risk share difference): 0.0570. Recall gap: 0.0033. Precision gap: 0.1515. The predicted-risk share and precision gaps merit review; recall is similar. Tier-2 has only 18 positive test cases, so these are indicative rather than conclusive. A mitigation to test is subgroup calibration/threshold review on a larger, representative validation sample, with human review retained for high-risk cases.

## Limitations

The logistic regression train-to-CV ROC AUC gap is 0.0377 (mild overfit); random forest gap is 0.2760 (strong overfit); baseline XGBoost gap is 0.0413 (modest overfit). The threshold table uses the required cost model: INR 15 per false positive and INR 120 per false negative. The selected threshold was chosen on the test set as explicitly requested, so its reported cost is subject to test-set selection bias.