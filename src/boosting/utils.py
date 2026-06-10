import numpy as np
classes = [4, 9]

def shuffle_data(X, y):
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]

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

    # filter classes 4, 9
    mask_train = np.isin(y_train, classes)
    mask_test = np.isin(y_test, classes)
    X_train = X_train[mask_train] 
    y_train = y_train[mask_train]
    X_test = X_test[mask_test] 
    y_test = y_test[mask_test]

    # Convert labels
    y_train = np.where(y_train == 4, -1, 1)
    y_test = np.where(y_test == 4, -1, 1)

    # Separate classes
    X_4 = X_train[y_train == -1]
    X_9 = X_train[y_train == 1]

    # Validation
    X_val = np.vstack((X_4[:1000], X_9[:1000]))
    y_val = np.hstack((-1*np.ones(1000), 1*np.ones(1000)))

    # Training
    X_train = np.vstack((X_4[1000:], X_9[1000:]))
    y_train = np.hstack((-1*np.ones(len(X_4)-1000), 1*np.ones(len(X_9)-1000)))

    X_train, y_train = shuffle_data(X_train, y_train)
    X_val, y_val = shuffle_data(X_val, y_val)
    X_test, y_test = shuffle_data(X_test, y_test)

    return X_train, y_train, X_val, y_val, X_test, y_test

def compute_pca(X_train, p) : 
    X = X_train.T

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

def reduce_with_pca(X_train, X_val, X_test, p):
    U_p, mu = compute_pca(X_train, p)

    X_train_p = apply_pca(X_train, U_p, mu)
    X_val_p = apply_pca(X_val, U_p, mu)
    X_test_p = apply_pca(X_test, U_p, mu)

    return X_train_p, X_val_p, X_test_p
