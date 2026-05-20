import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy.cluster.hierarchy import dendrogram, linkage


class Visualizer:
    """Creates 2-D cluster plots: PCA, t-SNE, and Dendrogram."""

    @staticmethod
    def _to_dense(X):
        return X.toarray() if hasattr(X, 'toarray') else X

    def plot_pca(self, X, labels, title="PCA Visualization",
                 save_path=None, show=False):
        """Project clusters down to 2 principal components and plot them."""
        X = self._to_dense(X)

        if min(X.shape) < 2:
            print("Warning: not enough features/samples for PCA. Skipping.")
            return None

        pca = PCA(n_components=2)
        X_2d = pca.fit_transform(X)
        var = pca.explained_variance_ratio_

        fig, ax = plt.subplots(figsize=(10, 8))
        sc = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=labels,cmap='viridis', s=50, alpha=0.6)
        ax.set_xlabel(f'PC1 ({var[0]:.1%} variance)')
        ax.set_ylabel(f'PC2 ({var[1]:.1%} variance)')
        ax.set_title(title)
        fig.colorbar(sc, ax=ax, label='Cluster')

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        if show:
            plt.show()
        return fig

    def plot_tsne(self, X, labels, title="t-SNE Visualization",
                  save_path=None, show=False):
        """Project clusters with t-SNE (better at preserving local structure)."""
        X = self._to_dense(X)

        # perplexity must be less than the number of samples
        perplexity = min(30, X.shape[0] - 1)
        if perplexity < 1:
            raise ValueError("Need at least 2 samples for t-SNE.")

        tsne = TSNE(n_components=2, random_state=42,
                    perplexity=perplexity, max_iter=1000)
        X_2d = tsne.fit_transform(X)

        fig, ax = plt.subplots(figsize=(10, 8))
        sc = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=labels,
                        cmap='viridis', s=50, alpha=0.6)
        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        ax.set_title(title)
        fig.colorbar(sc, ax=ax, label='Cluster')

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        if show:
            plt.show()
        return fig

    def plot_dendrogram(self, X, title="Hierarchical Clustering Dendrogram",
                        save_path=None, show=False):
        """Show how samples merge bottom-up using Ward linkage."""
        X = self._to_dense(X)

        Z = linkage(X, method='ward')

        fig, ax = plt.subplots(figsize=(12, 6))
        dendrogram(Z, leaf_font_size=10, ax=ax)
        ax.set_title(title)
        ax.set_xlabel('Sample Index')
        ax.set_ylabel('Distance')

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        if show:
            plt.show()
        return fig