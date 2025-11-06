import numpy as np

def compute_pca(X, n_components=2):
    # Covariance matrix
    C = np.cov(X.T)
    # Eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eig(C)
    # Top n_components
    idx = np.argsort(eigenvalues)[::-1]
    top_vectors = eigenvectors[:, idx[:n_components]]
    # Project
    X_pca = X.dot(top_vectors)
    return X_pca, eigenvalues[idx[:n_components]], top_vectors
