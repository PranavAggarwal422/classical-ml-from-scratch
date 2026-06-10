import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.manifold import TSNE

np.random.seed(42)

classes = [0,1,2]

def load_and_prepare_data() : 
    # load the MNIST dataset
    mnist = fetch_openml('mnist_784', version=1, as_frame=False) 
    X = mnist.data / 255  # stores all images and normalize pixel values to [0,1]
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
            term3 = np.log(1/3)   # equal priors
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
            term3 = np.log(1/3)
            scores[c] = term1 + term2 + term3
        
        preds.append(max(scores, key=scores.get))
    return np.array(preds)


def accuracy(y_true, y_pred):
    # y_true = The actual labels of the test images
    # y_pred = The predicted labels
    return np.mean(y_true == y_pred)

def plot_tsne(X, y, title) : 
    # t-SNE for training set
    tsne = TSNE(n_components=2, random_state=0) # convert the data into two dimensions
    X_train_2d = tsne.fit_transform(X) # convert images into 2d points 

    plt.figure()
    for c in classes:
        # Take x and y coordinates of points belonging to class c
        plt.scatter(X_train_2d[y == c, 0], X_train_2d[y == c,1], label=str(c))
    plt.legend()
    plt.title(title)
    plt.show()


def display_discriminant_values(sample, means, Sigma_inv, qda_params) : 
    print("\nLDA discriminant values:")
    for c in classes:
        mu = means[c]
        term1 = sample @ Sigma_inv @ mu
        term2 = -0.5 * mu @ Sigma_inv @ mu
        term3 = np.log(1/3)
        print(f"class {c}:", term1 + term2 + term3)


    print("\nQDA discriminant values:")
    for c in classes:
        mu = means[c]
        cov_inv, logdet = qda_params[c]
        diff = sample - mu
        term1 = -0.5 * logdet
        term2 = -0.5 * (diff @ cov_inv @ diff)
        term3 = np.log(1/3) 
        
        print(f"class {c}:", term1 + term2 + term3)


def main() : 
    X_train, y_train, X_test, y_test = load_and_prepare_data()

    means, covariances = compute_mle_parameters(X_train, y_train)

    Sigma_inv = compute_shared_covariance(covariances)
    qda_params = compute_qda_parameters(covariances)

    lda_preds = lda_predict(X_test, means, Sigma_inv)
    qda_preds = qda_predict(X_test, means, qda_params)

    print("LDA Accuracy:", accuracy(y_test, lda_preds))
    print("QDA Accuracy:", accuracy(y_test, qda_preds))

    plot_tsne(X_train, y_train, "t-SNE Train Set")
    plot_tsne(X_test, y_test, "t-SNE Test Set")

    sample = X_test[0]
    display_discriminant_values(sample, means, Sigma_inv, qda_params)


if __name__ == "__main__":
    main()

    