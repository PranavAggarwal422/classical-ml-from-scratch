# Boosting Algorithms

## Highlights

- Implemented AdaBoost from scratch using decision stumps.
- Implemented Gradient Boosting with squared loss.
- Used PCA for dimensionality reduction.
- Evaluated the effect of ensemble size and learning rate.

---

## Overview

This module contains two boosting algorithms implemented from scratch:

1. AdaBoost Classification
2. Gradient Boosting Regression

Both models use simple decision stumps as weak learners.

The experiments are performed on a binary MNIST classification problem involving digits **4** and **9**.

---

## Dataset Preparation

- MNIST dataset
- Digits 4 and 9 only
- Labels converted to:

  - 4 → -1
  - 9 → +1

Data split:

- Training set
- Validation set
- Test set

A total of **1000 samples from each class** were reserved for validation.

---

## PCA Dimensionality Reduction

Before training:

- Images are flattened from 28×28 to 784 dimensions.
- Features are normalized.
- PCA is computed using only the training set.
- Top 5 principal components are retained.

---

# AdaBoost Classification

### Weak Learner

Decision stump defined by:

- Feature index
- Threshold
- Polarity

### Training

- 300 boosting rounds
- Weighted classification error
- Sample weights updated after every iteration

### Results

- Best iteration: 109
- Validation Accuracy: 81.55%
- Test Accuracy: 80.11%

### Observations

- Validation accuracy rises rapidly during early iterations.
- Best model occurs around 109 trees.
- Later trees contribute very little because stump errors approach 0.5.
- Excessive boosting causes slight overfitting.

---

# Gradient Boosting Regression

Gradient Boosting was implemented using:

- Squared error loss
- Residual fitting
- Decision stumps as weak learners

Multiple learning rates were studied:

- 0.001
- 0.01
- 0.1
- 0.2
- 0.5
- 1

## Effect of Learning Rate

### η = 0.001

- Learns very slowly.
- Requires many trees.

### η = 0.01

- Provides the best generalization.
- Produces the lowest test error.

### η = 0.1

- Learns quickly.
- Converges early.

### η = 0.2

- Starts overfitting.

### η = 0.5 and η = 1

- Updates become unstable.
- Performance deteriorates.

### Best Result

- Learning Rate: **0.01**
- Best Iteration: **242**
- Validation MSE ≈ **0.5438**
- Test MSE ≈ **0.5806**

---

## Generated Visualizations

### AdaBoost

- Validation Accuracy vs Number of Trees

### Gradient Boosting

- Validation MSE vs Number of Trees for multiple learning rates

---

## How to Run

### AdaBoost

```bash
cd src/boosting
python adaboost_classifier.py
```

### Gradient Boosting

```bash
cd src/boosting
python gradient_boosting_regressor.py
```

---

## Detailed Report

For complete mathematical derivations, experimental setup, plots, and analysis, see:

`boosting_report.pdf`

The report includes:

- AdaBoost formulation and weight updates
- Decision stump construction
- Gradient Boosting with squared loss
- Learning-rate analysis
- Validation curves
- Experimental observations

---

## Note

All boosting algorithms were implemented entirely from scratch without using machine learning libraries such as scikit-learn.
