# Gaussian Generative Models for MNIST Classification

## Highlights

- Implemented Maximum Likelihood Estimation (MLE) from scratch
- Built Linear Discriminant Analysis (LDA) and Quadratic Discriminant Analysis (QDA) without using sklearn classifiers
- Modeled handwritten digits using multivariate Gaussian distributions
- Visualized class separability using t-SNE

---

## Overview

This project implements probabilistic generative models for handwritten digit classification on the MNIST dataset.

Only digits **0, 1, and 2** are used.

For each class:

- 100 training samples were randomly selected
- 100 testing samples were randomly selected

The parameters of each class distribution are estimated using **Maximum Likelihood Estimation (MLE)**.

---

## Methodology

### 1. Maximum Likelihood Estimation (MLE)

For every class:

- Mean vector
- Covariance matrix

were computed manually from the training samples.

---

### 2. Linear Discriminant Analysis (LDA)

- Assumes a shared covariance matrix across classes
- Produces linear decision boundaries

---

### 3. Quadratic Discriminant Analysis (QDA)

- Uses class-specific covariance matrices
- Produces quadratic decision boundaries

---

### 4. Visualization

t-SNE was used to project the 784-dimensional image vectors into two dimensions for visualization.

---

## Results and Insights

The two discriminant models showed noticeably different performance.

- **LDA Accuracy:** 86.33%
- **QDA Accuracy:** 98.67%

QDA significantly outperformed LDA because each digit class possesses its own covariance structure. While LDA assumes a shared covariance matrix and produces linear decision boundaries, QDA learns class-specific covariance matrices and can model more complex distributions.

The t-SNE visualizations show that digits **0, 1, and 2** form largely separable clusters in feature space, explaining the strong classification performance obtained by QDA.

Overall, the experiment demonstrates that probabilistic generative models can achieve high accuracy on handwritten digit classification when class-specific distributions are properly modeled.

---

## Visualizations

- t-SNE visualization of training samples
- t-SNE visualization of testing samples
- Discriminant values for a sample image

---

## How to Run

```bash
cd src/gaussian_models
python mle_lda_qda_mnist.py
```

---

## Detailed Report

For derivations, formulas, plots, and analysis, see:

```
reports/gaussian_models_mnist_report.pdf
```

---

## Note

This implementation was developed for educational purposes and emphasizes understanding of probabilistic classifiers and parameter estimation from scratch.

