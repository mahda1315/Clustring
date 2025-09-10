import numpy as np
import matplotlib.pyplot as plt

from kmeans import k_means_clustering
from spectral import spectral_clustering
#from metrics import clustering_score


def compute_knn(data, k):
    m = data.shape[0]
    distances = np.zeros((m, m))
    indices = np.zeros((m, k), dtype=int)

    for i in range(m):
        current_point = data[i, :]
        distances[i, :] = np.sqrt(np.sum((data - current_point) ** 2, axis=1))

        indices[i, :] = np.argsort(distances[i, :])[1:k + 1]
    return distances, indices

def construct_affinity_matrix(data, affinity_type, *, k=3, sigma=1.0):
    """
    Construct the affinity matrix for spectral clustering based on the given data.

    Parameters:
    - data: numpy array, mxn representing m points in an n-dimensional dataset.
    - affinity_type: str, type of affinity matrix to construct. Options: 'knn' or 'rbf'.
    - k: int, the number of nearest neighbors for the KNN affinity matrix (default: 3).
    - sigma: float, bandwidth parameter for the RBF kernel (default: 1.0).

    Returns:
    - affinity_matrix: numpy array, the constructed affinity matrix based on the specified type.
    """

    m, n = data.shape

    distances, indices = compute_knn(data, k)

    if affinity_type == 'knn':
        affinity_matrix = np.zeros((m, m))
        for i in range(m):
            affinity_matrix[i, indices[i, :]] = 1
            affinity_matrix[indices[i, :], i] = 1

    elif affinity_type == 'rbf':
        affinity_matrix = np.exp(-distances ** 2 / (2 * sigma ** 2))

    else:
        raise Exception("Invalid affinity matrix type")

    return affinity_matrix

def plot_scatter(ax, X, y, title):
    for i in range(len(np.unique(y))):
        ax.scatter(X[y == i, 0], X[y == i, 1], label=f'Cluster {i}', alpha=0.7)

    ax.set_title(title)
    ax.legend()

if __name__ == "__main__":
    datasets = ['blobs', 'circles', 'moons']

    # TODO: Create and configure plot
    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    i = 0
    for ds_name in datasets:
        dataset = np.load("datasets/%s.npz" % ds_name)
        X = dataset['data']     # feature points
        y = dataset['target']   # ground truth labels
        n = len(np.unique(y))   # number of clusters

        k = 10
        sigma = 0.1

        y_km, _ = k_means_clustering(X, n)
        Arbf = construct_affinity_matrix(X, 'rbf', sigma=sigma)
        y_rbf = spectral_clustering(Arbf, n)
        Aknn = construct_affinity_matrix(X, 'knn', k=k)
        y_knn = spectral_clustering(Aknn, n)
        #
        # print("K-means on %s:" % ds_name, clustering_score(y, y_km))
        # print("RBF affinity on %s:" % ds_name, clustering_score(y, y_rbf))
        # print("KNN affinity on %s:" % ds_name, clustering_score(y, y_knn))
        plot_scatter(axes[i, 0], X, y, 'Ground Truth')
        plot_scatter(axes[i, 1], X, y_km, 'K-means Clustering')
        plot_scatter(axes[i, 2], X, y_rbf, 'RBF Affinity')
        plot_scatter(axes[i, 3], X, y_knn, 'KNN Affinity')
        i+=1
    plt.tight_layout()
    plt.show()
        # TODO: Create subplots

    # TODO: Show subplots
