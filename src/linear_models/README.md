# Perceptron Learning Algorithm

## Highlights

- Implemented the Perceptron algorithm from scratch.
- Generated synthetic Gaussian datasets using multivariate normal distributions.
- Studied perceptron convergence for linearly separable and non-linearly separable data.
- Visualized decision boundaries and misclassification trends across epochs.

---

## Overview

This project investigates the behavior of the Perceptron Learning Algorithm under different data distributions.

Two synthetic binary classification datasets were generated and compared:

- Dataset A: linearly separable
- Dataset B: overlapping classes with larger covariance

The objective is to study how data separability affects perceptron convergence.

---

## Dataset Generation

Each class contains:

- 200 samples per class
- Two-dimensional feature vectors

Labels:

- Class -1
- Class +1

A 70-30 train-validation split was used.

---

## Dataset A

Class distributions:

- Class -1 ~ N((-3,-3), I)
- Class +1 ~ N((3,3), I)

Characteristics:

- Small covariance
- Well-separated clusters
- Linearly separable

---

## Dataset B

Class distributions:

- Same means as Dataset A
- Covariance matrix = 3I

Characteristics:

- Larger spread
- Overlapping classes
- Not perfectly linearly separable

---

## Perceptron Implementation

The model was implemented from scratch using:

- Zero weight initialization
- Learning rate updates
- Bias updates
- Epoch-wise misclassification tracking

Training stops when:

- No misclassified samples remain, or
- Maximum number of epochs is reached.

---

## Results and Insights

### Dataset A

- Rapid convergence
- Perfect training accuracy
- Perfect validation accuracy
- Misclassification count reaches zero

Because the data is linearly separable, the perceptron converges in finite steps.

### Dataset B

- Misclassification count fluctuates across epochs
- Does not converge within 300 epochs
- Achieves high but imperfect accuracy (~97%)

Since the classes overlap, no perfect linear separator exists.

---

## Key Takeaways

- Perceptron guarantees convergence only for linearly separable datasets.
- Increasing covariance creates overlap between classes.
- Non-linearly separable data causes continuous weight updates without eliminating all errors.

---

## Visualizations

The project generates:

- Misclassification vs Epoch plots
- Training decision boundaries
- Validation decision boundaries

for both datasets.

---

## How to Run

```bash
cd src/linear_models
python perceptron_classifier.py
```

---

## Detailed Report

For mathematical derivations, plots, and analysis, see:

```
reports/perceptron_report.pdf
```

---

## Note

The Perceptron algorithm was implemented entirely from scratch without using machine learning libraries such as scikit-learn.

