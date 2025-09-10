from kmeans import k_means_clustering
from numpy import linalg as LA
import numpy as np

def laplacian(A):
    m = A.shape[0]

    D = np.diag(np.sum(A, axis=1))

    D_inv_sqrt = np.linalg.inv(np.sqrt(D))

    L = np.identity(m) - D_inv_sqrt @ A @ D_inv_sqrt

    return L

    pass

def spectral_clustering(affinity, k):
    L = laplacian(affinity)

    _, eigenvectors = LA.eigh(L)
    selected_eigenvectors = eigenvectors[:, :k]

    labels, _ = k_means_clustering(selected_eigenvectors, k)

    return labels

    # TODO: Compute Laplacian matrix

    # TODO: Compute the first k eigenvectors of the Laplacian matrix

    # TODO: Apply K-means clustering on the selected eigenvectors

    # TODO: Return cluster labels

    pass
