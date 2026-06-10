import numpy as np
import matplotlib.pyplot as plt
from utils import load_and_prepare_data, reduce_with_pca


def find_best_stump_ssr(X, y):
    n, d = X.shape
    best_err = float('inf')
    best_stump = None
    best_preds = None

    for j in range(d):
        values = np.sort(np.unique(X[:, j]))
        mids = (values[:-1] + values[1:]) / 2

        if len(mids) > 1000:
            mids = np.random.choice(mids, 1000, replace=False)

        for thresh in mids:
            for polarity in [1, -1]:
                preds = np.ones(n)
                preds[polarity * X[:, j] >= polarity * thresh] = -1
                # ssr 
                err = np.sum((y - preds) ** 2)
                if err < best_err:
                    best_err = err
                    best_stump = (j, thresh, polarity)
                    best_preds = preds.copy()

    return best_stump, best_preds

def stump_predict(X, stump):
    j, thresh, polarity = stump
    preds = np.ones(X.shape[0])
    preds[polarity * X[:, j] >= polarity * thresh] = -1
    return preds

def train_gradient_boosting(X, y, X_val, y_val, T=300, eta=0.01):
    n = X.shape[0]
    F_train = np.zeros(n)
    F_val = np.zeros(X_val.shape[0])
    stumps = []
    val_mse_list = []

    for t in range(T):
        # residual (negative gradient for squared loss)
        residual = y - F_train
        stump, preds_train = find_best_stump_ssr(X, residual)

        # update predictions
        F_train += eta * preds_train
        preds_val = stump_predict(X_val, stump)
        F_val += eta * preds_val

        # compute validation MSE
        mse = np.mean((y_val - F_val) ** 2)
        val_mse_list.append(mse)
        stumps.append(stump)
        if t % 20 == 0:
            print(f"Iteration {t}, Val MSE = {mse:.4f}")

    return stumps, val_mse_list

def evaluate_test_mse(X_test, y_test, stumps, val_mse_list, eta):
    best_t = np.argmin(val_mse_list) + 1
    F_test = np.zeros(X_test.shape[0])
    for i in range(best_t):
        preds = stump_predict(X_test, stumps[i])
        F_test += eta * preds

    test_mse = np.mean((y_test - F_test) ** 2)
    print("Best iteration:", best_t)
    print("Best Validation MSE:", val_mse_list[best_t - 1])
    print("Test MSE:", test_mse)
    return best_t, test_mse

def plot_mse_curve(val_mse_list):
    plt.plot(range(1, len(val_mse_list) + 1), val_mse_list)
    plt.xlabel("Number of Trees")
    plt.ylabel("Validation MSE")
    plt.title("Validation MSE vs Trees")
    plt.show()


def main() : 
    np.random.seed(42) 
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_prepare_data()
    X_train, X_val, X_test = reduce_with_pca(X_train, X_val, X_test, p=5)
    etas = [0.001, 0.01, 0.1, 0.2, 0.5, 1]
    results = {}

    for eta in etas:
        print("\n========== ETA =", eta, "==========")
        stumps, val_mse_list = train_gradient_boosting(X_train, y_train, X_val, y_val, T=300, eta=eta)
        best_t, test_mse = evaluate_test_mse(X_test, y_test, stumps, val_mse_list, eta)
        results[eta] = (best_t, test_mse)
        plot_mse_curve(val_mse_list)


    print("\nFinal Summary:")
    for eta in results:
        print(f"eta={eta} : best_t={results[eta][0]}, test_mse={results[eta][1]:.4f}")

if __name__ == "__main__":
    main()

