import numpy as np
import matplotlib.pyplot as plt

def k_means_clustering(data, k, max_iterations=100):
    m, n = data.shape

    centroids = data[np.random.choice(m, k, replace=False)]

    for _ in range(max_iterations):

        distances = np.linalg.norm(data[:, np.newaxis, :] - centroids, axis=2)
        labels = np.argmin(distances, axis=1)

        centroids = np.array([data[labels == j].mean(axis=0) for j in range(k)])

    return labels, centroids

    # TODO: Randomly initialize centroids
    
    # TODO: Iterate until convergence and update centroids and labels
    
    # TODO: Return labels and centroids

    pass



#
#
# def visualize_clusters(data, labels, centroids):
#     plt.scatter(data[:, 0], data[:, 1], c=labels, alpha=0.7, edgecolors='k', linewidths=0.5)
#     plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=100, label='Centroids')
#     plt.title('K-Means Clustering')
#     plt.xlabel('Feature 1')
#     plt.ylabel('Feature 2')
#     plt.legend()
#     plt.show()
#
# dataset = np.load("datasets/circles.npz")
# X = dataset['data']
#
# k = 3
# labels, centroids = k_means_clustering(X, k)
#
# visualize_clusters(X, labels, centroids)