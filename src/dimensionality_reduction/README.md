# MNIST Classification using PCA, FDA, LDA, and QDA

## Highlights

* Implemented PCA and Fisher Discriminant Analysis (FDA) from scratch
* Built complete ML pipeline with LDA and QDA classifiers
* Achieved ~97–98% accuracy on MNIST (digits 0, 1, 2)
* Compared multiple dimensionality reduction strategies

---

## Overview

This project implements a machine learning pipeline for classifying handwritten digits (0, 1, 2) from the MNIST dataset.

The goal is to study the effect of dimensionality reduction and feature extraction on classification performance.

---

## Methodology

### 1. Data Preparation

* MNIST dataset used
* Selected digits: **0, 1, 2**
* Sampled:

  * 100 training samples per class
  * 100 testing samples per class

---

### 2. PCA (Principal Component Analysis)

* Reduces dimensionality from 784 → lower dimensions
* Retains maximum variance
* Tested with:

  * 75% variance
  * 90% variance
  * Fixed components (2 PCs)

---

### 3. FDA (Fisher Discriminant Analysis)

* Maximizes class separability
* Projects data into **(C − 1)** dimensions (2D here)
* Improves clustering of classes

---

### 4. Classification

* **LDA (Linear Discriminant Analysis)**

  * Assumes shared covariance across classes

* **QDA (Quadratic Discriminant Analysis)**

  * Uses class-specific covariance

* Parameters estimated using **Maximum Likelihood Estimation (MLE)**

---

## Experiments Performed

* PCA (75%) + FDA
* PCA (75%) only
* PCA (90%) + FDA
* PCA (2 components)
* PCA (90%) only
* No PCA / No FDA

---

## Results and Insights

Several dimensionality reduction strategies were evaluated on MNIST digits 0, 1, and 2.

- Retaining approximately 75% variance through PCA achieved strong classification performance while reducing dimensionality significantly.
- Increasing the retained variance to 90% increased the number of components but provided little improvement in accuracy.
- Using only two principal components resulted in noticeable performance degradation due to information loss.
- FDA produced much clearer class separation in the projected feature space and improved interpretability.
- Operating directly in the original 784-dimensional space caused LDA performance to deteriorate because of covariance estimation challenges.

Overall, PCA provided an effective balance between dimensionality reduction and predictive performance, while FDA proved particularly valuable for visualization and class separability analysis.

---

## Visualizations

* PCA projection (2D)
* FDA projection (2D)
* Reconstructed images after PCA

---

## How to Run

```bash
cd src/dimensionality_reduction
python pca_fda_mnist.py
```

---

## Detailed Report

For full explanation, derivations, and analysis, see:
`dimensionality_reduction_report.pdf`

---

---
