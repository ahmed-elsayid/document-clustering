import sys
from src.preprocessing import Preprocessor
from src.features import FeatureExtractor
from src.clustering import Clusterer
from src.evaluation import Evaluator
from src.visualization import Visualizer
from src.utils import load_people_wiki, load_20newsgroups


# ── Configuration ─────────────────────────────────────────────────────────────
# Change DATASET to 'newsgroups' to switch datasets
DATASET        = 'newsgroups'   # 'people_wiki' or 'newsgroups'
FEATURE_METHOD = 'embedding'         # 'tfidf' (fast) or 'embedding' (better quality)
CLUSTER_METHOD = 'kmeans'        # 'kmeans', 'hierarchical', or 'gmm'
N_CLUSTERS     = 5
FIND_BEST_K    = True           # Set True to run elbow search before clustering
N_DOCS         = 200             # Number of documents to load (None = all)
# ──────────────────────────────────────────────────────────────────────────────


def main():

    # ── 1. Load data ──────────────────────────────────────────────────────────
    print(f"Loading dataset: {DATASET} ...")
    if DATASET == 'people_wiki':
        raw_texts = load_people_wiki(path="data/people_wiki.csv", n=N_DOCS)
    elif DATASET == 'newsgroups':
        raw_texts = load_20newsgroups(n=N_DOCS)
    else:
        sys.exit(f"Unknown dataset: {DATASET}")

    print(f"  Loaded {len(raw_texts)} documents")

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    print("\nPreprocessing text...")
    prep = Preprocessor()
    cleaned_texts = [prep.preprocess(t) for t in raw_texts]
    print(f"  Sample: {cleaned_texts[0][:120]}...")

    # ── 3. Extract features ───────────────────────────────────────────────────
    print(f"\nExtracting features (method={FEATURE_METHOD})...")
    extractor = FeatureExtractor(method=FEATURE_METHOD)
    X = extractor.fit_transform(cleaned_texts)
    print(f"  Feature matrix shape: {X.shape}")

    # ── 4. (Optional) Find the best number of clusters ────────────────────────
    n_clusters = N_CLUSTERS
    if FIND_BEST_K:
        print("\nSearching for best k (this may take a minute)...")
        evaluator = Evaluator()
        scores = evaluator.find_best_k(X, k_range=range(2, 11), method=CLUSTER_METHOD)
        n_clusters = max(scores, key=scores.get)

    # ── 5. Cluster ────────────────────────────────────────────────────────────
    print(f"\nClustering with method={CLUSTER_METHOD}, k={n_clusters}...")
    clusterer = Clusterer(method=CLUSTER_METHOD, n_clusters=n_clusters, random_state=42)
    clusterer.fit(X)
    labels = clusterer.labels_

    # ── 6. Evaluate ───────────────────────────────────────────────────────────
    print()
    evaluator = Evaluator()

    # Pass the vectorizer only when using TF-IDF (needed for top-term extraction)
    vectorizer = extractor._vectorizer if FEATURE_METHOD == 'tfidf' else None
    evaluator.print_report(X, labels, texts=cleaned_texts, vectorizer=vectorizer)

    # ── 7. Visualise ──────────────────────────────────────────────────────────
    print("Generating plots...")
    viz = Visualizer()
    viz.plot_pca(X, labels,title=f"{DATASET} Clusters — PCA ({CLUSTER_METHOD}, k={n_clusters})",save_path="pca_plot.png")
    print("  Saved: pca_plot.png")
    viz.plot_dendrogram(X,title=f"{DATASET} — Ward Dendrogram",save_path="dendrogram.png")
    print("  Saved: dendrogram.png")
    # Uncomment to also generate t-SNE (slower):
    viz.plot_tsne(X, labels, title="Clusters — t-SNE", save_path="tsne_plot.png")

    # ── 8. Predict a new document ─────────────────────────────────────────────
    new_doc = "A biography about a famous scientist who won the Nobel Prize."
    new_X   = extractor.transform([prep.preprocess(new_doc)])
    cluster = clusterer.predict(new_X)[0]
    print(f'\nNew doc: "{new_doc}"\n→ Assigned to Cluster {cluster}')


if __name__ == "__main__":
    main()