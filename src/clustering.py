import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture


class Clusterer(BaseEstimator, ClusterMixin):
    def __init__(self, method='kmeans', n_clusters=5,
                 random_state=42, linkage='ward'):
        self.method = method
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.linkage = linkage
        self.labels_ = None
        self._model = None

    def fit(self, X):
        # Hierarchical and GMM need a dense array; KMeans handles sparse natively
        X_dense = X.toarray() if hasattr(X, 'toarray') else X

        if self.method == 'kmeans':
            self._model = KMeans(n_clusters=self.n_clusters,random_state=self.random_state,n_init=10, max_iter=300)
            self._model.fit(X)
            self.labels_ = self._model.labels_

        elif self.method == 'hierarchical':
            self._model = AgglomerativeClustering(n_clusters=self.n_clusters, linkage=self.linkage)
            self._model.fit(X_dense)
            self.labels_ = self._model.labels_

            # Store centroids so we can predict on new data later
            self._centroids = np.array([X_dense[self.labels_ == i].mean(axis=0) for i in range(self.n_clusters)])

        elif self.method == 'gmm':
            self._model = GaussianMixture(n_components=self.n_clusters,random_state=self.random_state,n_init=10, max_iter=200)
            self._model.fit(X_dense)
            self.labels_ = self._model.predict(X_dense)
        else:
            raise ValueError("method must be 'kmeans', 'hierarchical', or 'gmm'")

        return self

    def predict(self, X):
        X_dense = X.toarray() if hasattr(X, 'toarray') else X

        if self.method == 'kmeans':
            return self._model.predict(X)

        elif self.method == 'gmm':
            return self._model.predict(X_dense)
        elif self.method == 'hierarchical':
            # Assign to the nearest centroid found during training
            distances = np.linalg.norm(X_dense[:, np.newaxis] - self._centroids, axis=2)
            return np.argmin(distances, axis=1)
        else:
            raise ValueError("method must be 'kmeans', 'hierarchical', or 'gmm'")