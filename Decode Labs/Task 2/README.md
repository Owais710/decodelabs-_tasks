# Project 2: Data Classification Using AI (KNN)

A K-Nearest Neighbors classifier that predicts whether a user purchases a
product based on their age and estimated salary — DecodeLabs' introduction
to supervised learning: load data, split it, scale it, train a model,
evaluate it properly (not just with raw accuracy).

## Dataset

**Social Network Ads** (bundled here as `Social_Network_Ads.csv`, 400 rows).
Original source: https://www.kaggle.com/datasets/rakeshrau/social-network-ads

Chosen deliberately over the more common Iris dataset because its two
features (`Age`: ~18–60, `EstimatedSalary`: ~15,000–150,000) sit on wildly
different numeric scales — which makes the case for feature scaling
concrete instead of theoretical, and because its class split (64%/36%) is
realistically imbalanced, which makes raw accuracy an unreliable metric on
its own.

## How It Works (IPO Pipeline)

1. **Input** — load the CSV, select `Age` and `EstimatedSalary` as features,
   `Purchased` as the target. Print class balance first (your real
   baseline to beat).
2. **Process** — `train_test_split` (stratified, so both sets keep the same
   class ratio), then `StandardScaler` (fit on train only, applied to both)
   so no single feature dominates KNN's distance calculation. Then
   `KNeighborsClassifier` is instantiated, fitted, and used to predict.
3. **Output** — accuracy, confusion matrix, and a full precision/recall/F1
   report, plus a bonus sweep across K values to find the best one.

## Actual Results

```
Class balance: 64.2% No / 35.8% Yes   <- baseline to beat

K=5:  Accuracy = 0.90
Confusion Matrix: [[47 4] [4 25]]
Precision/Recall/F1 balanced across both classes (~0.86-0.92)

Best K found via sweep: K=7 (accuracy = 0.912)
```
