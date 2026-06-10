# Ridge and Lasso Regression on MNIST

## Highlights

- Implemented Ridge Regression from scratch using the closed-form solution.
- Applied PCA for dimensionality reduction before training.
- Compared L1 and L2 regularization for multi-class classification.
- Visualized regularization paths and coefficient sparsity.
- Achieved **95% test accuracy** on MNIST digits 0, 1, and 2.

---

## Overview

This project studies the effect of regularization on handwritten digit classification.

PCA is first applied to reduce the dimensionality of the MNIST feature space. The reduced features are then used to train Ridge and Lasso regression models and analyze their behavior under different regularization strengths.

---

## Dataset

- MNIST handwritten digit dataset
- Classes used: **0, 1, and 2**
- Images flattened into 784-dimensional vectors
- Pixel values normalized to the range [0,1]

---

## Methodology

### Principal Component Analysis (PCA)

PCA is implemented from scratch using covariance matrix eigendecomposition.

Experiments use:

- p = 10 components
- p = 2, 5, 10, 20, and 30 components for model complexity analysis

### Ridge Regression

Implemented from scratch using:

\[
W=(X^TX+\lambda I)^{-1}X^TY
\]

Different values of λ are tested to study the effect of regularization.

### Lasso Regression

Lasso models are trained independently for each class.

Experiments analyze:

- coefficient sparsity,
- regularization paths,
- number of non-zero weights,
- prediction performance.

---

## Experiments Performed

- Ridge MSE vs λ
- Lasso MSE vs λ
- Lasso non-zero coefficients vs λ
- Ridge regularization paths
- Lasso regularization paths
- Model complexity vs number of PCA components
- Final accuracy comparison

---

## Results

| Model | Test Accuracy |
|---------|---------------|
| Ridge Regression | 95% |
| Lasso Regression | 95% |

---

## Key Insights

- Large values of λ lead to underfitting.
- Ridge shrinks coefficients smoothly without eliminating them.
- Lasso performs feature selection by driving some coefficients to zero.
- Increasing the number of PCA components improves performance up to a point.
- Both methods achieve similar generalization performance.

---

## Visualizations

The project generates:

- Ridge MSE curves
- Lasso MSE curves
- Lasso sparsity plots
- Ridge regularization paths
- Lasso regularization paths
- Model complexity plots

---

## How to Run

```bash
cd src/regularization
python ridge_lasso_mnist.py
```

---

## Detailed Report

See:

```
reports/regularization_report.pdf
```

for mathematical derivations, plots, and analysis.

---

## Note

Ridge Regression was implemented entirely from scratch.

Scikit-learn was used only for Lasso Regression, as permitted in the assignment.
