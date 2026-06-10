# Tree-Based Models and Ensemble Learning

## Highlights

- Implemented Decision Trees from scratch using Gini impurity.
- Built Bagging ensembles with bootstrap sampling and Out-of-Bag (OOB) error estimation.
- Implemented a simplified Random Forest with feature subsampling.
- Implemented Decision Stump Regression using Sum of Squared Residuals (SSR).
- Applied Bagging to regression stumps for variance reduction.

---

## Overview

This project explores classical tree-based learning methods and ensemble techniques.

Two independent experiments are included:

1. Classification using Decision Trees, Bagging, and Random Forests on MNIST digits.
2. Regression using Decision Stumps and Bagging on Fashion-MNIST.

---

# Part 1: Decision Trees and Ensemble Classification

## Dataset

- MNIST handwritten digits
- Classes used: **0, 1, and 2**
- PCA applied with **10 principal components**

---

## Decision Tree

A shallow decision tree with three terminal nodes was implemented from scratch.

Features:

- Gini impurity
- Weighted Gini criterion
- Median threshold splitting
- Majority-vote leaf prediction

---

## Bagging

Bagging was implemented using:

- Bootstrap sampling
- Five trees
- Majority voting
- Out-of-Bag (OOB) error estimation

Bagging slightly improved performance by reducing variance.

---

## Random Forest

Random Forest introduces randomness by:

- Bootstrap sampling
- Random feature selection at each split
- Using approximately √p candidate features

Random Forest performed worse than Bagging in this experiment because the trees were intentionally restricted to depth two and only a small subset of features was available at each split.

---

# Part 2: Decision Stump Regression

## Dataset

Fashion-MNIST classes:

- Class 0 → T-shirt/top
- Class 1 → Trouser
- Class 2 → Pullover

After preprocessing:

- Training samples: 18,000
- Test samples: 3,000

PCA was applied with:

- p = 10 components

Only the first principal component was used for regression.

---

## Decision Stump

A regression stump was implemented using:

- Candidate thresholds between consecutive samples
- Sum of Squared Residuals (SSR)
- Mean prediction in each region

Because only one split is used, prediction error remains relatively high.

---

## Bagging for Regression

Five bootstrap datasets were generated.

Predictions from all stumps were averaged:

- Reduces variance
- Slightly improves MSE
- Improvement is limited because decision stumps already have low variance

---

## Key Insights

### Classification

- Decision Trees provide interpretable rules.
- Bagging improves stability.
- Random Forest may underperform when trees are extremely shallow.

### Regression

- Single decision stumps are simple but limited.
- Bagging reduces prediction variance.
- Larger gains are usually obtained with deeper trees.

---

## Visualizations

The project generates:

- Decision stump prediction plots
- Bagging comparisons
- OOB error statistics

---

## How to Run

### Classification

```bash
cd src/tree_based_methods
python decision_tree_bagging_random_forest.py
```

### Regression

```bash
cd src/tree_based_methods
python decision_stump_bagging_regression.py
```

---

## Detailed Report

See:

```
reports/tree_ensemble_report.pdf
```

for formulas, plots, derivations, and analysis.

---

## Note

All Decision Tree, Bagging, and Random Forest logic was implemented from scratch without using built-in tree models from scikit-learn.

