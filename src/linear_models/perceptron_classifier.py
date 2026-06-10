import numpy as np
import matplotlib.pyplot as plt
np.random.seed(42)

def generate_dataset(mean1, mean2, cov, n=200):
    X1 = np.random.multivariate_normal(mean1, cov, n)
    X2 = np.random.multivariate_normal(mean2, cov, n)
    y1 = -1 * np.ones(n)
    y2 = 1 * np.ones(n)
    X = np.vstack((X1, X2))
    y = np.hstack((y1, y2))
    return X, y

def train_val_split(X, y, ratio=0.7):
    idx = np.random.permutation(len(X))
    split = int(ratio * len(X))
    train_idx = idx[:split]
    val_idx = idx[split:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]

def train_perceptron(X, y, eta=0.01, max_epochs=300):
    n, d = X.shape
    w = np.zeros(d)
    b = 0
    misclassified_per_epoch = []
    for epoch in range(max_epochs):
        misclassified = 0
        for i in range(n):
            if y[i] * (np.dot(w, X[i]) + b) <= 0:
                w += eta * y[i] * X[i]
                b += eta * y[i]
                misclassified += 1

        misclassified_per_epoch.append(misclassified)
        print(f"Epoch {epoch}: Misclassified = {misclassified}")
        if misclassified == 0:
            return w, b, misclassified_per_epoch, epoch, True
            
    return w, b, misclassified_per_epoch, epoch, False

def predict(X, w, b):
    return np.sign(X @ w + b)

def compute_accuracy(X, y, w, b):
    preds = predict(X, w, b)
    return np.mean(preds == y)

def plot_misclassification(mis_list):
    plt.plot(mis_list)
    plt.xlabel("Epoch")
    plt.ylabel("Misclassified Samples")
    plt.title("Misclassification vs Epoch")
    plt.show()

def plot_decision_boundary(X, y, w, b, title):
    plt.scatter(X[y==-1][:,0], X[y==-1][:,1], color='red', label='Class -1')
    plt.scatter(X[y==1][:,0], X[y==1][:,1], color='blue', label='Class +1')
    x_vals = np.linspace(np.min(X[:,0]), np.max(X[:,0]), 100)
    if w[1] != 0:
        y_vals = -(w[0]*x_vals + b)/w[1]
        plt.plot(x_vals, y_vals, 'k-', label='Decision Boundary')

    plt.title(title)
    plt.legend()
    plt.show()

# Dataset A
print("\n===== DATASET A =====")
mean1 = [-3, -3]
mean2 = [3, 3]
cov_A = np.eye(2)

X_A, y_A = generate_dataset(mean1, mean2, cov_A)
X_train, y_train, X_val, y_val = train_val_split(X_A, y_A)
w, b, mis_list, conv_epoch, converged = train_perceptron(X_train, y_train)
train_acc = compute_accuracy(X_train, y_train, w, b)
val_acc = compute_accuracy(X_val, y_val, w, b)

print("Train Accuracy:", train_acc)
print("Test Accuracy:", val_acc)
if converged:
    print("Convergence Epoch:", conv_epoch)
else:
    print("Did not converge within 300 epochs")

plot_misclassification(mis_list)
plot_decision_boundary(X_train, y_train, w, b, "Dataset A - Train")
plot_decision_boundary(X_val, y_val, w, b, "Dataset A - Validation")


# Dataset B
print("\n===== DATASET B =====")
cov_B = 3 * np.eye(2)
X_B, y_B = generate_dataset(mean1, mean2, cov_B)
X_train, y_train, X_val, y_val = train_val_split(X_B, y_B)
w, b, mis_list, conv_epoch, converged = train_perceptron(X_train, y_train)
train_acc = compute_accuracy(X_train, y_train, w, b)
val_acc = compute_accuracy(X_val, y_val, w, b)

print("Train Accuracy:", train_acc)
print("Test Accuracy:", val_acc)
if converged:
    print("Convergence Epoch:", conv_epoch)
else:
    print("Did not converge within 300 epochs")

plot_misclassification(mis_list)
plot_decision_boundary(X_train, y_train, w, b, "Dataset B - Train")
plot_decision_boundary(X_val, y_val, w, b, "Dataset B - Validation")