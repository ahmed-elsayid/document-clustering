import numpy as np
from sklearn.metrics import silhouette_score


class Evaluator:
    """Measures how well documents were clustered."""

    def __call__(self, X, labels) -> float:
        """Return the Silhouette Score (higher is better, range: -1 to 1)."""
        return silhouette_score(X, labels)

    def get_cluster_sizes(self, labels) -> dict:
        """Return a {cluster_id: count} mapping."""
        unique, counts = np.unique(labels, return_counts=True)
        return dict(zip(unique, counts))

    def get_top_terms(self, labels, texts, vectorizer, n_terms=10) -> dict:
        """
        Find the most representative words for each cluster using TF-IDF scores.

        Requires a fitted TfidfVectorizer and the original (cleaned) texts.
        Returns a {cluster_id: [top words]} dict.
        """
        import numpy as np
        from scipy.sparse import issparse

        X = vectorizer.transform(texts)
        feature_names = np.array(vectorizer.get_feature_names_out())
        top_terms = {}

        for cluster_id in np.unique(labels):
            # Average TF-IDF score across all docs in this cluster
            cluster_docs = X[labels == cluster_id]
            mean_tfidf = cluster_docs.mean(axis=0)
            if issparse(mean_tfidf):
                mean_tfidf = mean_tfidf.toarray()
            mean_tfidf = np.asarray(mean_tfidf).flatten()

            top_indices = mean_tfidf.argsort()[-n_terms:][::-1]
            top_terms[cluster_id] = feature_names[top_indices].tolist()

        return top_terms

    def get_representative_docs(self, X, labels, texts, n_docs=3) -> dict:
        """
        Return the n_docs closest to each cluster centroid.
        These are the most 'typical' documents for that cluster.
        """
        X_dense = X.toarray() if hasattr(X, 'toarray') else np.array(X)
        representative = {}

        for cluster_id in np.unique(labels):
            mask = labels == cluster_id
            cluster_indices = np.where(mask)[0]
            cluster_vecs = X_dense[mask]

            centroid = cluster_vecs.mean(axis=0)
            distances = np.linalg.norm(cluster_vecs - centroid, axis=1)
            closest = cluster_indices[distances.argsort()[:n_docs]]
            representative[cluster_id] = [texts[i] for i in closest]

        return representative

    def find_best_k(self, X, k_range=range(2, 11), method='kmeans') -> dict:
        """
        Try different values of k and return silhouette scores for each.
        Helps you pick the best number of clusters before committing.

        Returns a {k: silhouette_score} dict — higher score = better k.
        """
        from src.clustering import Clusterer

        scores = {}
        for k in k_range:
            clusterer = Clusterer(method=method, n_clusters=k, random_state=42)
            clusterer.fit(X)
            score = silhouette_score(X, clusterer.labels_)
            scores[k] = round(score, 4)
            print(f"  k={k:2d}  silhouette={score:.4f}")

        best_k = max(scores, key=scores.get)
        print(f"\n  → Best k: {best_k}  (score: {scores[best_k]})")
        return scores

    def print_report(self, X, labels, texts=None, vectorizer=None):
        """
        Print a full summary: silhouette score, cluster sizes,
        top terms (if vectorizer given), and example docs (if texts given).
        """
        score = self(X, labels)
        sizes = self.get_cluster_sizes(labels)

        print("── Evaluation Report ──────────────────────────────────────")
        print(f"  Silhouette Score : {score:.4f}  (closer to 1.0 is better)")
        print(f"  Total clusters   : {len(sizes)}")
        print()

        # Top terms (only available when using TF-IDF)
        top_terms = {}
        if vectorizer is not None and texts is not None:
            top_terms = self.get_top_terms(labels, texts, vectorizer)

        # Representative docs
        rep_docs = {}
        if texts is not None:
            rep_docs = self.get_representative_docs(X, labels, texts)

        for cluster_id, count in sorted(sizes.items()):
            print(f"  Cluster {cluster_id}  ({count} docs)")

            if cluster_id in top_terms:
                print(f"    Top terms : {', '.join(top_terms[cluster_id])}")

            if cluster_id in rep_docs:
                print("    Examples  :")
                for doc in rep_docs[cluster_id]:
                    snippet = doc[:120].replace('\n', ' ')
                    print(f"      • {snippet}...")

            print()

        print("───────────────────────────────────────────────────────────")