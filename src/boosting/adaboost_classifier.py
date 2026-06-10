import numpy as np
import matplotlib.pyplot as plt
from utils import load_and_prepare_data, reduce_with_pca

def find_best_stump(X, y, w):
    n, d = X.shape
    best_err = float('inf')
    best_stump = None
    best_preds = None

    for j in range(d):
        values = np.sort(np.unique(X[:, j]))
        mids = (values[:-1] + values[1:]) /2

        # sample at most 1000 thresholds
        if len(mids) > 1000:
            mids = np.random.choice(mids, 1000, replace=False)

        for thresh in mids:
            for polarity in [1, -1]:
                preds = np.ones(n)
                preds[polarity * X[:, j] >= polarity * thresh] = -1

                err = np.sum(w[preds != y]) / np.sum(w)

                if err < best_err:
                    best_err = err
                    best_stump = (j, thresh, polarity)
                    best_preds = preds.copy()

    return best_stump, best_err, best_preds

def compute_alpha(err):
    err = max(err, 1e-10)  # to avoid division by 0
    return 0.5*np.log((1 - err)/ err)

def update_weights(w, alpha, y, preds):
    mis = (preds != y)
    w[mis] = w[mis] * np.exp(2 * alpha)
    return w / np.sum(w)

def train_adaboost(X, y, T=300):
    n = X.shape[0]
    w = np.ones(n) / n
    stumps = []
    alphas = []

    for t in range(T):
        stump, err, preds = find_best_stump(X, y, w)
        alpha = compute_alpha(err)
        w = update_weights(w, alpha, y, preds)
        stumps.append(stump)
        alphas.append(alpha)

        if t % 20 == 0:
            print(f"Iteration {t}, error={err:.4f}, alpha={alpha:.4f}")

    return stumps, alphas

def predict(X, stumps, alphas, T=None):
    if T is None:
        T = len(stumps)
    agg = np.zeros(X.shape[0])

    for i in range(T):
        j, thresh, polarity = stumps[i]
        preds = np.ones(X.shape[0])
        preds[polarity * X[:, j] >= polarity * thresh] = -1
        agg += alphas[i] * preds

    return np.sign(agg)

def compute_validation_curve(X_val, y_val, stumps, alphas):
    acc_list = []
    for t in range(1, len(stumps) + 1):
        preds = predict(X_val, stumps, alphas, T=t)
        acc = np.mean(preds == y_val)
        acc_list.append(acc)

    return acc_list

def plot_validation_curve(acc_list):
    plt.plot(range(1, len(acc_list)+1), acc_list)
    plt.xlabel("Number of Trees")
    plt.ylabel("Validation Accuracy")
    plt.title("Validation Accuracy vs Trees")
    plt.show()

def evaluate_best(val_acc, X_test, y_test, stumps, alphas):
    best_t = np.argmax(val_acc) + 1
    test_preds = predict(X_test, stumps, alphas, T=best_t)
    test_acc = np.mean(test_preds == y_test)

    print("Best iteration:", best_t)
    print("Validation Accuracy:", val_acc[best_t-1])
    print("Test Accuracy:", test_acc)

def main() : 
    np.random.seed(42) 
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_prepare_data()
    # Apply PCA ONLY using training set
    X_train, X_val, X_test = reduce_with_pca(X_train, X_val, X_test, p=5)

    # print(X_train.shape) # (9791, 5)
    # print(X_val.shape)   # (2000, 5)
    # print(X_test.shape)  # (1991, 5)

    stumps, alphas = train_adaboost(X_train, y_train, T=300)
    val_acc = compute_validation_curve(X_val, y_val, stumps, alphas)

    evaluate_best(val_acc, X_test, y_test, stumps, alphas)
    plot_validation_curve(val_acc)

if __name__ == "__main__":
    main()
