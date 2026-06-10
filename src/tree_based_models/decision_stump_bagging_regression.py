import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0" 

import numpy as np
import matplotlib.pyplot as plt
from keras.datasets import fashion_mnist

np.random.seed(24)
classes = [0,1,2]

def load_and_prepare_data():
    (X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

    # flatten images
    X_train = X_train.reshape(X_train.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)
    # normaliz
    X_train = X_train/ 255.0
    X_test = X_test / 255.0

    # keep only classes 0,1,2
    mask_train = np.isin(y_train, classes)
    mask_test = np.isin(y_test, classes)
    X_train = X_train[mask_train]
    y_train = y_train[mask_train]
    X_test = X_test[mask_test]
    y_test = y_test[mask_test]

    return X_train, y_train, X_test, y_test

def compute_pca(X_train, p) : 
    X = X_train.T # (784 x 300)

    # compute average image of all training samples
    mu = np.mean(X, axis = 1, keepdims = True)
    X_centered = X - mu # data is centered at origin 

    # compute covariance matrix 
    N = X_centered.shape[1]
    S = (X_centered @ X_centered.T) / (N - 1) 

    eigenvalues, eigenvectors = np.linalg.eigh(S)
    # print(eigenvalues.shape) # (784, )
    # print(eigenvectors.shape) # (784, 784)

    # sort eigenvalues in descending order 
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[: , idx]

    # select top p components 
    U_p = eigenvectors[:, :p] #(784 , p)
    return U_p, mu

def apply_pca(X, U_p, mu):
    X = X.T # (784, N)
    X_centered = X - mu
    Y = U_p.T @ X_centered #(p, N)
    return Y.T


def compute_ssr(x, y, threshold):
    left_mask = x <= threshold
    right_mask = x > threshold
    y_left = y[left_mask]
    y_right = y[right_mask]

    if len(y_left)==0 or len(y_right)==0:
        return np.inf

    mean_left = np.mean(y_left)
    mean_right = np.mean(y_right)
    ssr_left = np.sum((y_left - mean_left)**2)
    ssr_right = np.sum((y_right - mean_right)**2)

    return ssr_left + ssr_right

def predict_stump(x, threshold, mean_left, mean_right):
    preds = np.zeros(len(x))
    
    for i in range(len(x)):
        if x[i] <= threshold:
            preds[i] = mean_left
        else:
            preds[i] = mean_right

    return preds

def train_stump(x, y):
    sorted_idx = np.argsort(x)
    x_sorted = x[sorted_idx]
    y_sorted = y[sorted_idx]
    thresholds = np.unique((x_sorted[:-1] + x_sorted[1:]) / 2)

    best_threshold = None
    best_ssr = np.inf
    for t in thresholds:
        ssr = compute_ssr(x, y, t)
        if ssr < best_ssr:
            best_ssr = ssr
            best_threshold = t

    left_mask = x <= best_threshold
    right_mask = x > best_threshold
    mean_left = np.mean(y[left_mask])
    mean_right = np.mean(y[right_mask])

    return best_threshold, mean_left, mean_right


X_train, y_train, X_test, y_test = load_and_prepare_data()
# print("Train:", X_train.shape) # (18000, 784)
# print("Test:", X_test.shape) # (3000, 784)

# Apply PCA (p = 10)
p = 10
U_p, mu = compute_pca(X_train, p)
X_train_pca = apply_pca(X_train, U_p, mu)
X_test_pca = apply_pca(X_test, U_p, mu)

# choose a single feature 
x_train = X_train_pca[:,0]
x_test = X_test_pca[:, 0]

# sort the values of x in ascending order 
sorted_idx = np.argsort(x_train)
x_sorted = x_train[sorted_idx]
y_sorted = y_train[sorted_idx]

# candidate thresholds = midpoints between consecutive values
thresholds = (x_sorted[:-1] + x_sorted[1:]) / 2

best_threshold = None
best_ssr = np.inf

# find best threshoold that minimizes SSR
for t in thresholds:
    ssr = compute_ssr(x_train, y_train, t)
    if ssr < best_ssr:
        best_ssr = ssr
        best_threshold = t

left_mask = x_train <= best_threshold
right_mask = x_train > best_threshold
mean_left = np.mean(y_train[left_mask])
mean_right = np.mean(y_train[right_mask])

y_pred = predict_stump(x_test, best_threshold, mean_left, mean_right)
mse = np.mean((y_test - y_pred)**2)


# bagging implementation 
n = len(x_train)
models = []
oob_errors = []

for i in range(5):
    # bootstrap sampling
    indices = np.random.choice(n, n, replace=True)
    x_boot = x_train[indices]
    y_boot = y_train[indices]

    # train stump
    threshold, mean_left, mean_right = train_stump(x_boot, y_boot)
    models.append((threshold, mean_left, mean_right))

    # OOB samples
    oob_mask = np.ones(n, dtype=bool)
    oob_mask[indices] = False
    x_oob = x_train[oob_mask]
    y_oob = y_train[oob_mask]

    if len(x_oob) > 0:
        preds = predict_stump(x_oob, threshold, mean_left, mean_right)
        stump_mse = np.mean((y_oob - preds)**2)
        oob_errors.append(stump_mse)

avg_oob = np.mean(oob_errors)

# Bagging Predictions
all_preds = []
for threshold, mean_left, mean_right in models:
    preds = predict_stump(x_test, threshold, mean_left, mean_right)
    all_preds.append(preds)

all_preds = np.array(all_preds)
bagging_pred = np.mean(all_preds, axis=0)
bagging_mse = np.mean((y_test - bagging_pred)**2)

plt.figure(figsize=(8,5))
plt.scatter(x_test, y_test, s=8, alpha=0.4, label="True values")
plt.scatter(x_test, y_pred, s=8, label="Single Stump")
plt.scatter(x_test, bagging_pred, s=8, label="Bagging")

plt.xlabel("Feature value")
plt.ylabel("Prediction")
plt.legend()
plt.title("Decision Stump vs Bagging")
plt.show()


print("\n================ DECISION STUMP RESULTS ================")
print(f"Best Threshold: {best_threshold:.4f}")
print(f"Mean Prediction (Left): {mean_left:.4f}")
print(f"Mean Prediction (Right): {mean_right:.4f}")
print(f"Single Stump Test MSE: {mse:.4f}")

print("\n================ BAGGING RESULTS ================")
for i, err in enumerate(oob_errors):
    print(f"Model {i+1} OOB MSE: {err:.4f}")

print(f"Average OOB Error: {avg_oob:.4f}")
print(f"Bagging Test MSE: {bagging_mse:.4f}")