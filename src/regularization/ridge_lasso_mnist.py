import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso

np.random.seed(42) 
classes = [0,1,2]

def load_and_prepare_data():
    data = np.load("../../datasets/mnist.npz")
    X_train = data['x_train'] # (60000, 28, 28)
    y_train = data['y_train']
    X_test = data['x_test'] # (10000, 28, 28)
    y_test = data['y_test']
    # flatten images
    X_train = X_train.reshape(X_train.shape[0], -1) # (60000, 784)
    X_test = X_test.reshape(X_test.shape[0], -1) # (10000, 784)

    # normalize
    X_train = X_train / 255.0
    X_test = X_test / 255.0

    # filter classes 0,1,2
    mask_train = np.isin(y_train, classes)
    mask_test = np.isin(y_test, classes)
    X_train = X_train[mask_train] # (18623, 784)
    y_train = y_train[mask_train]
    X_test = X_test[mask_test] # (3147, 784)
    y_test = y_test[mask_test]

    # shuffle training data
    indices = np.random.permutation(len(X_train))
    X_train = X_train[indices]
    y_train = y_train[indices]

    # split 80/20
    split = int(0.8* len(X_train))
    X_val = X_train[split:]
    y_val = y_train[split:]
    X_train = X_train[:split]
    y_train = y_train[:split]
    return X_train, y_train, X_val, y_val, X_test, y_test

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

def find_target_vector(y):
    n = len(y)
    K = len(classes)
    Y = np.zeros((n, K))
    for i in range(n):
        Y[i, y[i]] = 1

    return Y

def ridge_regression(X, Y, lam):
    p = X.shape[1]
    I = np.eye(p)
    A = X.T @ X + lam * I
    B = X.T @ Y
    W = np.linalg.inv(A) @ B
    return W

def mse(Y_true, Y_pred):
    return np.mean((Y_true - Y_pred) ** 2)

def ridge_experiment(X_train_pca, X_test_pca, Y_train, Y_test, lambdas):
    train_mse = []
    test_mse = []
    for lam in lambdas:
        W = ridge_regression(X_train_pca, Y_train, lam) #(10, 3)
        train_pred = X_train_pca @ W # (14898, 3)
        test_pred = X_test_pca @ W
        test_mse.append(mse(Y_test, test_pred))
        train_mse.append(mse(Y_train, train_pred))

    return train_mse, test_mse

def lasso_experiment(X_train_pca, X_test_pca, Y_train, Y_test, lambdas):    
    lasso_train_mse = []
    lasso_test_mse = []
    non_zero_counts = []
    lasso_weights = []  # store coefficients for regularization path

    for lam in lambdas:
        W_lasso = np.zeros((X_train_pca.shape[1], len(classes))) # (10, 3)
        
        # train a seperate lasso model for each class 
        for k in range(len(classes)):
            model = Lasso(alpha=lam, max_iter=10000)
            model.fit(X_train_pca, Y_train[:, k]) # col for class k 
            W_lasso[:, k] = model.coef_ #return the learned weights for class k(10, )

        lasso_weights.append(W_lasso)
        train_pred = X_train_pca @ W_lasso # (14898,3)
        test_pred = X_test_pca @ W_lasso
        lasso_train_mse.append(mse(Y_train, train_pred))
        lasso_test_mse.append(mse(Y_test, test_pred))

        # count non-zero coefficients
        non_zero_counts.append(np.sum(W_lasso != 0))

    return lasso_train_mse, lasso_test_mse, non_zero_counts, lasso_weights

def compute_accuracy(X, W, y):
    scores = X @ W
    y_pred = np.argmax(scores, axis=1)
    return np.mean(y_pred == y)

def plot_ridge_results(lambdas, train_mse, test_mse):
    plt.figure()
    plt.plot(lambdas, train_mse, marker='o', label="Train MSE")
    plt.plot(lambdas, test_mse, marker='o', label="Test MSE")
    plt.xscale('log')
    plt.xlabel("Lambda")
    plt.ylabel("MSE")
    plt.title("Ridge Regression: MSE vs Lambda")
    plt.legend()

    plt.show()

def plot_lasso_results(lambdas, lasso_train_mse, lasso_test_mse, non_zero_counts, lasso_weights):
    # plot lasso MSE vs lambda
    plt.figure()
    plt.plot(lambdas, lasso_train_mse, marker='o', label="Train MSE")
    plt.plot(lambdas, lasso_test_mse, marker='o', label="Test MSE")
    plt.xscale('log')
    plt.xlabel("Lambda")
    plt.ylabel("MSE")
    plt.title("Lasso Regression: MSE vs Lambda")
    plt.legend()
    plt.show()

    # plot number of non-zero coefficients vs lambda 
    plt.figure()
    plt.plot(lambdas, non_zero_counts, marker='o')

    plt.xscale('log')
    plt.xlabel("Lambda")
    plt.ylabel("Number of Non-Zero Coefficients")
    plt.title("Lasso: Non-Zero Coefficients vs Lambda")
    plt.show()

    # regularization paths
    # plot coefficient values vs λ for class 1
    coeff_paths = []
    for W in lasso_weights:
        coeff_paths.append(W[:,1]) # class 1 weights
    coeff_paths = np.array(coeff_paths)

    plt.figure()
    for i in range(coeff_paths.shape[1]):
        plt.plot(lambdas, coeff_paths[:, i])
    plt.xscale('log')
    plt.xlabel("Lambda")
    plt.ylabel("Coefficient Value")
    plt.title("Lasso Regularization Paths (Class 1)")
    plt.show()

def plot_ridge_paths(lambdas, X_train_pca, Y_train):
    ridge_weights = []
    for lam in lambdas:
        W = ridge_regression(X_train_pca, Y_train, lam)
        ridge_weights.append(W)
    coeff_paths = []
    for W in ridge_weights:
        coeff_paths.append(W[:,1])  # class 1 coefficients
    coeff_paths = np.array(coeff_paths)

    plt.figure()
    for i in range(coeff_paths.shape[1]):
        plt.plot(lambdas, coeff_paths[:, i])

    plt.xscale('log')
    plt.xlabel("Lambda")
    plt.ylabel("Coefficient Value")
    plt.title("Ridge Regularization Paths (Class 1)")
    plt.show()

def model_complexity_experiment(X_train, X_test, Y_train,Y_test, lambdas, test_mse):
    best_lambda = lambdas[np.argmin(test_mse)]
    p_values = [2,5,10,20,30]
    train_err_complexity = []
    test_err_complexity = []

    for p in p_values:
        # recompute PCA
        U_p, mu = compute_pca(X_train, p)
        X_train_pca = apply_pca(X_train, U_p, mu)
        X_test_pca = apply_pca(X_test, U_p, mu)

        # train ridge using best lambda
        W = ridge_regression(X_train_pca, Y_train, best_lambda)
        train_pred = X_train_pca @ W
        test_pred = X_test_pca @ W
        train_err_complexity.append(mse(Y_train, train_pred))
        test_err_complexity.append(mse(Y_test, test_pred))

    # plot model complexity vs mse
    plt.figure()
    plt.plot(p_values, train_err_complexity, marker='o', label="Train Error")
    plt.plot(p_values, test_err_complexity, marker='o', label="Test Error")
    plt.xlabel("Number of PCA Components (p)")
    plt.ylabel("MSE")
    plt.title("Model Complexity vs Error")
    plt.legend()
    plt.show()

    return best_lambda

def evaluate_models(X_train_pca,X_test_pca,Y_train,y_test,lambdas,test_mse,lasso_test_mse):
    # best ridge model
    best_lambda = lambdas[np.argmin(test_mse)]
    W_best = ridge_regression(X_train_pca, Y_train, best_lambda)
    ridge_acc = compute_accuracy(X_test_pca, W_best, y_test)
    print("Ridge Test Accuracy:", ridge_acc)

    # best Lasso model 
    best_lasso_lambda = lambdas[np.argmin(lasso_test_mse)]
    W_lasso_best = np.zeros((X_train_pca.shape[1], len(classes)))
    for k in range(len(classes)):
        model = Lasso(alpha=best_lasso_lambda, max_iter=10000)
        model.fit(X_train_pca, Y_train[:,k])
        W_lasso_best[:,k] = model.coef_

    lasso_acc = compute_accuracy(X_test_pca, W_lasso_best, y_test)
    print("Lasso Test Accuracy:", lasso_acc)


def main() : 
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_prepare_data()

    p = 10
    U_p, mu = compute_pca(X_train, p)
    X_train_pca = apply_pca(X_train, U_p, mu)
    X_test_pca = apply_pca(X_test, U_p, mu)


    Y_train = find_target_vector(y_train) 
    Y_test = find_target_vector(y_test) 


    lambdas = [1e-4,1e-3,1e-2,1e-1,1,10,100,1000,10000]

    # train ridge regression for different lambda
    train_mse, test_mse = ridge_experiment(X_train_pca, X_test_pca, Y_train, Y_test, lambdas)
    plot_ridge_results(lambdas, train_mse, test_mse)

    # train lasso regression for different lambda
    lasso_train_mse, lasso_test_mse, non_zero_counts, lasso_weights = lasso_experiment(X_train_pca, X_test_pca, Y_train, Y_test, lambdas)
    plot_lasso_results(lambdas, lasso_train_mse, lasso_test_mse, non_zero_counts, lasso_weights)
    plot_ridge_paths(lambdas, X_train_pca, Y_train)

    # plot model complexity vs mse
    best_lambda = model_complexity_experiment(X_train, X_test, Y_train, Y_test, lambdas, test_mse)

    # evaluate models on test set 
    evaluate_models(X_train_pca, X_test_pca, Y_train, y_test, lambdas, test_mse,lasso_test_mse)


if __name__ == "__main__":
    main()