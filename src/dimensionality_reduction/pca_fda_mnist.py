from sklearn.datasets import fetch_openml
import numpy as np
import matplotlib.pyplot as plt
np.random.seed(42)

classes = [0,1,2]
def load_and_prepare_data() : 
    # load the MNIST dataset
    mnist = fetch_openml('mnist_784', version=1, as_frame=False)
    X = mnist.data / 255 # stores all images and normalize pixel values to [0,1]
    y = mnist.target.astype(int) # store labels 

    # split into training pool and test pool
    X_train_all = X[:60000]
    y_train_all = y[:60000]

    X_test_all = X[60000:]
    y_test_all = y[60000:]


    # filter digits 0,1,2 in training pool
    # mask_train = (y_train_all == 0) | (y_train_all == 1) | (y_train_all == 2)
    mask_train = np.isin(y_train_all, classes)
    X_train_all = X_train_all[mask_train]
    y_train_all = y_train_all[mask_train]

    # filter digits 0,1,2 in test pool
    # mask_test = (y_test_all == 0) | (y_test_all == 1) | (y_test_all == 2)
    mask_test = np.isin(y_test_all, classes)
    X_test_all = X_test_all[mask_test]
    y_test_all = y_test_all[mask_test]


    # Randomly select 100 samples for training 
    X_train_list = []
    y_train_list = []

    for c in classes:
        idx = np.where(y_train_all == c)[0] # indexes where class = c 
        np.random.shuffle(idx) # shuffle indexes 
        idx = idx[:100] 
        
        X_train_list.append(X_train_all[idx])
        y_train_list.append(y_train_all[idx])

    X_train = np.vstack(X_train_list)
    y_train = np.hstack(y_train_list)


    # Randomly select 100 samples for testing
    X_test_list = []
    y_test_list = []

    for c in classes:
        idx = np.where(y_test_all == c)[0]
        np.random.shuffle(idx)
        idx = idx[:100]
        
        X_test_list.append(X_test_all[idx])
        y_test_list.append(y_test_all[idx])

    X_test = np.vstack(X_test_list)
    y_test = np.hstack(y_test_list)

    return X_train, y_train, X_test, y_test

def apply_pca(X_train, variance_retained=0.75) : 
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

    # find number of components required to retain variance
    cumulative_variance = np.cumsum(eigenvalues) / np.sum(eigenvalues)
    p = np.argmax(cumulative_variance >= variance_retained) + 1 
    # print("Componenets required : ", p)

    U_p = eigenvectors[:, :p] #(784 , p)
    Y = U_p.T @ X_centered  # (784, 300) -> (p, 300)
    return U_p, Y, mu, p 

def apply_fda(Y, y_train) : 
    p = Y.shape[0]
    mu_global = np.mean(Y, axis= 1, keepdims = True) # global mean vector (p, 1)
    SW = np.zeros((p, p))
    SB = np.zeros((p, p))

    for c in classes : 
        Yc = Y[:,y_train == c] #(p, Nc)
        Nc = Yc.shape[1]
        mu_c = np.mean(Yc, axis = 1, keepdims = True) # (p, 1)

        diff = Yc - mu_c 
        Sc = diff @ diff.T  # (p, p)
        SW = SW + Sc 

        diff = mu_c - mu_global 
        SB = SB + Nc*(diff @ diff.T)

    matrix = np.linalg.pinv(SW) @ SB
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    idx = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Select Top len(classes) - 1 eigenvectors 
    W = eigenvectors[: , :(len(classes) - 1)]  # (p , 2)
    W = np.real(W)
    Z = np.real(W.T @ Y) # (2, 300)
    return W, Z

def show_reconstruction_results(X_train, X_reconstructed) : 
    for i in range(60, 300, 59):
        plt.figure(figsize=(4,2))

        plt.subplot(1,2,1)
        plt.imshow(X_train[i].reshape(28,28), cmap='gray')
        plt.title("Original")

        plt.subplot(1,2,2)
        plt.imshow(X_reconstructed[i].reshape(28,28), cmap='gray')
        plt.title("Reconstructed")

        plt.show()

def visualize_fda(Z_train, y_train) : 
    plt.figure(figsize=(6,6))
    for c in classes:
        plt.scatter(
            Z_train[y_train == c,0],
            Z_train[y_train == c,1],
            label=f"Digit {c}"
        )
    plt.xlabel("FDA1")
    plt.ylabel("FDA2")
    plt.title("FDA Projection")
    plt.legend()
    plt.show()

def visualize_pca(Y_train, y_train):
    plt.figure(figsize=(6,6))
    for c in classes:
        plt.scatter(
            Y_train[y_train==c,0],
            Y_train[y_train==c,1],
            label=f"Digit {c}"
        )
    plt.legend()
    plt.title("PCA Projection")
    plt.show()

def compute_mle_parameters(X_train, y_train) :
    # Compute average images of each class
    means = {}
    for c in classes :
        Xc = X_train[y_train == c]   # all images of class c
        # mu = np.mean(Xc, axis=0)    
        mu = np.sum(Xc, axis=0) / Xc.shape[0]  # mean vector
        means[c] = mu

    # Compute covariance matrices for each class
    covariances = {}
    for c in classes:
        Xc = X_train[y_train == c]
        mu = means[c]
        Nc = Xc.shape[0]
        diff = Xc - mu          # (xi - mu)
        cov = (diff.T @ diff) / Nc   # covariance formula
        
        # Add a tiny value to the diagonal so the covariance matrix can be safely inverted later
        cov += 1e-6 * np.eye(cov.shape[0])
        covariances[c] = cov
    
    return means, covariances

# Compute shared covariance for LDA as LDA assumes all classes share the same covariance
def compute_shared_covariance(covariances) : 
    Sigma = sum(covariances[c] for c in classes) / len(classes)
    Sigma_inv = np.linalg.inv(Sigma)
    return Sigma_inv 

def lda_predict(X, means, Sigma_inv): # X = test images
    preds = [] # predicted labels for each image

    for x in X:
        scores = {}
        for c in classes:
            mu = means[c]
            term1 = x @ Sigma_inv @ mu
            term2 = -0.5 * mu @ Sigma_inv @ mu
            term3 = np.log(1/len(classes))   # equal priors
            scores[c] = term1 + term2 + term3
        
        preds.append(max(scores, key=scores.get)) # Pick class with highest score
    
    return np.array(preds)

# Compute inverse and logdet for each class
def compute_qda_parameters(covariances) : 
    qda_params = {}
    for c in classes:
        cov = covariances[c]
        cov_inv = np.linalg.inv(cov)
        # det = np.linalg.det(cov)
        # term1 = -0.5 * np.log(det)
        sign, logdet = np.linalg.slogdet(cov)
        # term1 = -0.5 * logdet 
        qda_params[c] = (cov_inv, logdet)

    return qda_params

def qda_predict(X, means, qda_params):# X = test images
    preds = [] # predicted labels for each image   
    
    for x in X:
        scores = {}
        for c in classes:
            mu = means[c]
            cov_inv, logdet = qda_params[c]
            diff = x - mu
            
            term1 = -0.5 * logdet
            term2 = -0.5 * (diff @ cov_inv @ diff)
            term3 = np.log(1/len(classes))
            scores[c] = term1 + term2 + term3
        
        preds.append(max(scores, key=scores.get))
    return np.array(preds)

def accuracy(y_true, y_pred):
    # y_true = The actual labels of the test images
    # y_pred = The predicted labels
    return np.mean(y_true == y_pred)

def run_pipeline(X_train, y_train, X_test, y_test, variance= 0.75, use_fda=True, fixed_p=None, use_pca = True) :
    if(use_pca) :
        # compress data by applying pca
        U_p, Y, mu, p = apply_pca(X_train, variance)

        if fixed_p is not None:
            U_p = U_p[:, :fixed_p]
            Y = U_p.T @ (X_train.T - mu)
            p = fixed_p

        Y_train = Y.T

        # Project test data
        X_test_centered = X_test.T - mu #(784, 300)
        Y_test = (U_p.T @ X_test_centered).T

    else : 
        Y_train = X_train
        Y_test = X_test
        p = Y_train.shape[1]

    # find discriminative directions by applying fda
    if use_fda:
        W, Z = apply_fda(Y_train.T, y_train)
        Z_train = Z.T
        Z_test = (W.T @ Y_test.T).T #(300, 2)
    else:
        Z_train = Y_train
        Z_test = Y_test
        
        

    # classify using lda/qda

    # Train Classifiers  
    means, covariances = compute_mle_parameters(Z_train, y_train)
    Sigma_inv = compute_shared_covariance(covariances)
    qda_params = compute_qda_parameters(covariances)

    # Predictions
    lda_train_preds = lda_predict(Z_train, means, Sigma_inv)
    lda_test_preds = lda_predict(Z_test, means, Sigma_inv)

    qda_train_preds = qda_predict(Z_train, means, qda_params)
    qda_test_preds = qda_predict(Z_test, means, qda_params)

    # Accuracy
    results = {
        "LDA_train": accuracy(y_train, lda_train_preds),
        "LDA_test": accuracy(y_test, lda_test_preds),
        "QDA_train": accuracy(y_train, qda_train_preds),
        "QDA_test": accuracy(y_test, qda_test_preds),
        "p": p
    }

    return results

def display_results(name, res):
    print("{:<20} {:<10.3f} {:<10.3f} {:<10.3f} {:<10.3f} {:<5}".format(
        name,
        float(res["LDA_train"]),
        float(res["LDA_test"]),
        float(res["QDA_train"]),
        float(res["QDA_test"]),
        int(res["p"])
    ))

def main():
    X_train, y_train, X_test, y_test = load_and_prepare_data()

    exp1 = run_pipeline(X_train, y_train, X_test, y_test, variance=0.75, use_fda=True)
    exp2 = run_pipeline(X_train, y_train, X_test, y_test, variance=0.75, use_fda=False)
    exp3 = run_pipeline(X_train, y_train, X_test, y_test, variance=0.90, use_fda=True)

    exp4 = run_pipeline(X_train, y_train, X_test, y_test, variance=0.75, use_fda=False, fixed_p=2)
    exp5 = run_pipeline(X_train, y_train, X_test, y_test, variance=0.90, use_fda=False)
    exp6 = run_pipeline(X_train, y_train, X_test, y_test, use_pca=False, use_fda=False)

    # PCA reconstruction
    U_p, Y, mu, p = apply_pca(X_train, 0.75)
    Y_train = Y.T

    X_reconstructed = (U_p @ Y + mu).T
    mse = np.mean((X_train - X_reconstructed) ** 2)

    # Visualizations
    show_reconstruction_results(X_train, X_reconstructed)
    visualize_pca(Y_train[:, :2], y_train)

    W, Z = apply_fda(Y, y_train)
    visualize_fda(Z.T, y_train)

    # Print results
    print("{:<20} {:<10} {:<10} {:<10} {:<10} {:<5}".format(
        "Method", "LDA_train", "LDA_test", "QDA_train", "QDA_test", "p"
    ))
    print("-"*70)

    display_results("PCA(75%) + FDA", exp1)
    display_results("PCA(75%) only", exp2)
    display_results("PCA(90%) + FDA", exp3)
    display_results("PCA(2 PCs)", exp4)
    display_results("PCA(90%) only", exp5)
    display_results("No PCA No FDA", exp6)

    print("\nNumber of PCA components (75% variance):", p)
    print("Reconstruction MSE:", round(mse, 6))

if __name__ == "__main__":
    main()