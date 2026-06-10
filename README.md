# Classical Machine Learning From Scratch

Implementation of classical machine learning algorithms using NumPy with minimal reliance on external libraries.

---

## Implemented Algorithms

### Linear Models
- Perceptron

### Gaussian Models
- Maximum Likelihood Estimation (MLE)
- Linear Discriminant Analysis (LDA)
- Quadratic Discriminant Analysis (QDA)

### Dimensionality Reduction
- Principal Component Analysis (PCA)
- Fisher Discriminant Analysis (FDA)

### Regularization
- Ridge Regression
- Lasso Regression

### Tree-Based Methods
- Decision Trees
- Bagging
- Random Forest
- Decision Stumps

### Boosting
- AdaBoost
- Gradient Boosting

---

## Project Structure

```text
classical-ml-from-scratch/
│
├── datasets/
│   └── mnist.npz
│
├── reports/
│   ├── boosting_report.pdf
│   ├── dimensionality_reduction_report.pdf
│   ├── gaussian_models_mnist_report.pdf
│   ├── perceptron_report.pdf
│   ├── regularization_report.pdf
│   └── tree_ensemble_report.pdf
│
└── src/
    ├── boosting/
    ├── dimensionality_reduction/
    ├── gaussian_models/
    ├── linear_models/
    ├── regularization/
    └── tree_based_models/
````

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Running Experiments

### Linear Models

```bash
python src/linear_models/perceptron_classifier.py
```

### Gaussian Models

```bash
python src/gaussian_models/mle_lda_qda_mnist.py
```

### Dimensionality Reduction

```bash
python src/dimensionality_reduction/pca_fda_mnist.py
```

### Regularization

```bash
python src/regularization/ridge_lasso_mnist.py
```

### Tree-Based Models

```bash
python src/tree_based_models/decision_tree_bagging_random_forest.py

python src/tree_based_models/decision_stump_bagging_regression.py
```

### Boosting

```bash
python src/boosting/adaboost_classifier.py

python src/boosting/gradient_boosting_regressor.py
```

---

## Libraries Used

* NumPy
* Matplotlib
* scikit-learn

scikit-learn is used only for:

* Loading MNIST using `fetch_openml`
* t-SNE visualization
* Lasso regression

All major machine learning algorithms themselves were implemented from scratch.

---

## Reports

Detailed derivations, experiments, plots, and analysis are available in:

* `reports/boosting_report.pdf`
* `reports/dimensionality_reduction_report.pdf`
* `reports/gaussian_models_mnist_report.pdf`
* `reports/perceptron_report.pdf`
* `reports/regularization_report.pdf`
* `reports/tree_ensemble_report.pdf`
