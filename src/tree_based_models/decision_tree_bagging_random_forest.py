import numpy as np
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

def gini(y):
    classes = np.unique(y)
    g = 1
    for c in classes:
        p = np.sum(y == c) / len(y) # proportion of class c in y
        g -= p**2 

    return g

def weighted_gini(y_left, y_right):
    n = len(y_left) + len(y_right)
    g_left = gini(y_left)
    g_right = gini(y_right)

    return (len(y_left)/n)* g_left + (len(y_right)/n)* g_right

# evaluate all splits and return the best split that minimizes the weighted gini impurity
def find_best_split(X, y):
    best_feature = None
    best_threshold = None
    best_gini = float("inf")

    p = X.shape[1]

    # test all p pca dimensions
    for j in range(p):
        # use median as threshold to split the data
        threshold = np.median(X[:, j])
        left_mask = X[:, j] <= threshold
        right_mask = X[:, j] > threshold
        y_left = y[left_mask]
        y_right = y[right_mask]

        g = weighted_gini(y_left, y_right)
        if g < best_gini:
            best_gini = g
            best_feature = j
            best_threshold = threshold

    return best_feature, best_threshold

def majority_class(y):
    values, counts = np.unique(y, return_counts=True)
    return values[np.argmax(counts)]

def train_tree(X, y):
    # root split
    feature, threshold = find_best_split(X, y)
    left_mask = X[:, feature] <= threshold
    right_mask = X[:, feature] > threshold
    X_left = X[left_mask]
    y_left = y[left_mask]
    X_right = X[right_mask]
    y_right = y[right_mask]

    # decide which node to split based on gini impurity
    g_left = gini(y_left)
    g_right = gini(y_right)

    if g_left > g_right:
        split_X, split_y = X_left, y_left
        other_X, other_y = X_right, y_right
        split_side = "left"
    else:
        split_X, split_y = X_right, y_right
        other_X, other_y = X_left, y_left
        split_side = "right"

    # second split
    feature2, threshold2 = find_best_split(split_X, split_y)
    mask_left = split_X[:, feature2] <= threshold2
    mask_right = split_X[:, feature2] > threshold2

    y_child1 = split_y[mask_left]
    y_child2 = split_y[mask_right]

    leaf1_class = majority_class(y_child1)
    leaf2_class = majority_class(y_child2)
    leaf3_class = majority_class(other_y)

    # store tree parameters
    tree = {
        "feature": feature,
        "threshold": threshold,
        "feature2": feature2,
        "threshold2": threshold2,
        "leaf1": leaf1_class,
        "leaf2": leaf2_class,
        "leaf3": leaf3_class,
        "split_side": split_side
    }

    return tree

def predict_tree(tree, x):
    if x[tree["feature"]] <= tree["threshold"]:
        if tree["split_side"] == "left":
            if x[tree["feature2"]] <= tree["threshold2"]:
                return tree["leaf1"]
            else:
                return tree["leaf2"]
        else:
            return tree["leaf3"]

    else:
        if tree["split_side"] == "right":
            if x[tree["feature2"]] <= tree["threshold2"]:
                return tree["leaf1"]
            else:
                return tree["leaf2"]
        else:
            return tree["leaf3"]
        
def find_best_split_rf(X, y, k):
    best_feature = None
    best_threshold = None
    best_gini = float("inf")

    p = X.shape[1]

    # randomly choose k features
    features = np.random.choice(p, k, replace=False)

    for j in features:
        threshold = np.median(X[:, j])
        left_mask = X[:, j] <= threshold
        right_mask = X[:, j] > threshold
        y_left = y[left_mask]
        y_right = y[right_mask]

        g = weighted_gini(y_left, y_right)

        if g < best_gini:
            best_gini = g
            best_feature = j
            best_threshold = threshold

    return best_feature, best_threshold

def train_tree_rf(X, y, k):
    feature, threshold = find_best_split_rf(X, y, k)
    left_mask = X[:, feature] <= threshold
    right_mask = X[:, feature] > threshold

    X_left = X[left_mask]
    y_left = y[left_mask]

    X_right = X[right_mask]
    y_right = y[right_mask]

    g_left = gini(y_left)
    g_right = gini(y_right)

    if g_left > g_right:
        split_X, split_y = X_left, y_left
        other_y = y_right
        split_side = "left"
    else:
        split_X, split_y = X_right, y_right
        other_y = y_left
        split_side = "right"

    feature2, threshold2 = find_best_split_rf(split_X, split_y, k)
    mask_left = split_X[:, feature2] <= threshold2
    mask_right = split_X[:, feature2] > threshold2
    y_child1 = split_y[mask_left]
    y_child2 = split_y[mask_right]

    leaf1 = majority_class(y_child1)
    leaf2 = majority_class(y_child2)
    leaf3 = majority_class(other_y)

    tree = {
        "feature": feature,
        "threshold": threshold,
        "feature2": feature2,
        "threshold2": threshold2,
        "leaf1": leaf1,
        "leaf2": leaf2,
        "leaf3": leaf3,
        "split_side": split_side
    }

    return tree


X_train, y_train, X_val, y_val, X_test, y_test = load_and_prepare_data()

p = 10
U_p, mu = compute_pca(X_train, p)
X_train_pca = apply_pca(X_train, U_p, mu)
X_val_pca = apply_pca(X_val, U_p, mu)
X_test_pca = apply_pca(X_test, U_p, mu)

# train single decision tree
tree = train_tree(X_train_pca, y_train)
# predictions
y_pred = np.array([predict_tree(tree, x) for x in X_test_pca])


print("\nDecision Tree Root Split Feature:", tree["feature"])
print("Decision Tree Root Threshold:", tree["threshold"])

print("Second Split Feature:", tree["feature2"])
print("Second Split Threshold:", tree["threshold2"])


print("\nLeaf Classes:")
print("Leaf 1:", tree["leaf1"])
print("Leaf 2:", tree["leaf2"])
print("Leaf 3:", tree["leaf3"])


print("\n================ DECISION TREE RESULTS ================")
overall_acc = np.mean(y_pred == y_test)
print(f"Overall Test Accuracy: {overall_acc:.4f}")
for c in classes:
    mask = y_test == c
    acc = np.mean(y_pred[mask] == y_test[mask])
    print(f"Class {c} Accuracy: {acc:.4f}")

n = len(X_train_pca)
trees = []
oob_errors = []
print("\n================ BAGGING RESULTS ================")
for i in range(5):
    # bootstrap sample
    indices = np.random.choice(n, n, replace=True)
    X_boot = X_train_pca[indices]
    y_boot = y_train[indices]

    # train tree
    tree = train_tree(X_boot, y_boot)
    trees.append(tree)

    # find OOB samples
    oob_mask = np.ones(n, dtype=bool)
    oob_mask[indices] = False

    X_oob = X_train_pca[oob_mask]
    y_oob = y_train[oob_mask]

    # compute OOB predictions
    if len(y_oob) > 0:
        preds = np.array([predict_tree(tree, x) for x in X_oob])
        oob_error = 1 - np.mean(preds == y_oob)
        oob_errors.append(oob_error)
        print(f"Tree {i+1} OOB Error: {oob_error:.4f}")

avg_oob = np.mean(oob_errors)
print(f"Average OOB Error: {avg_oob:.4f}")

all_preds = []
for tree in trees:
    preds = np.array([predict_tree(tree, x) for x in X_test_pca])
    all_preds.append(preds)

all_preds = np.array(all_preds)  # (5, N)

final_preds = []
for i in range(all_preds.shape[1]):
    values, counts = np.unique(all_preds[:, i], return_counts=True)
    final_preds.append(values[np.argmax(counts)])
final_preds = np.array(final_preds)


bagging_acc = np.mean(final_preds == y_test)
print(f"Bagging Test Accuracy: {bagging_acc:.4f}")
for c in classes:
    mask = y_test == c
    acc = np.mean(final_preds[mask] == y_test[mask])
    print(f"Class {c} Accuracy: {acc:.4f}")





k = 3 # k = root(10) approx 
rf_trees = []
oob_errors_rf = []
print("\n================ RANDOM FOREST RESULTS ================")
for i in range(5):
    indices = np.random.choice(n, n, replace=True)
    X_boot = X_train_pca[indices]
    y_boot = y_train[indices]

    tree = train_tree_rf(X_boot, y_boot, k)
    rf_trees.append(tree)

    # OOB samples
    oob_mask = np.ones(n, dtype=bool)
    oob_mask[indices] = False
    X_oob = X_train_pca[oob_mask]
    y_oob = y_train[oob_mask]

    if len(y_oob) > 0:
        preds = np.array([predict_tree(tree, x) for x in X_oob])
        oob_error = 1 - np.mean(preds == y_oob)
        oob_errors_rf.append(oob_error)
        print(f"RF Tree {i+1} OOB Error: {oob_error:.4f}")

avg_oob_rf = np.mean(oob_errors_rf)
print(f"Average OOB Error: {avg_oob_rf:.4f}")


rf_preds = []
for tree in rf_trees:
    preds = np.array([predict_tree(tree, x) for x in X_test_pca])
    rf_preds.append(preds)

rf_preds = np.array(rf_preds)

final_preds_rf = []
for i in range(rf_preds.shape[1]):
    values, counts = np.unique(rf_preds[:, i], return_counts=True)
    final_preds_rf.append(values[np.argmax(counts)])
final_preds_rf = np.array(final_preds_rf)

rf_acc = np.mean(final_preds_rf == y_test)
print(f"Random Forest Test Accuracy: {rf_acc:.4f}")

for c in classes:
    mask = y_test == c
    acc = np.mean(final_preds_rf[mask] == y_test[mask])
    print(f"Class {c} Accuracy: {acc:.4f}")