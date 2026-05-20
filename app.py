import sys
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

sys.path.insert(0, ".")

from src.preprocessing import Preprocessor
from src.features import FeatureExtractor
from src.clustering import Clusterer
from src.evaluation import Evaluator
from src.visualization import Visualizer
from src.utils import load_people_wiki, load_20newsgroups

# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Document Clustering", page_icon="🗂️", layout="wide")
st.title("🗂️ Document Clustering Explorer")
st.caption("Unsupervised learning on Wikipedia biographies and 20 Newsgroups")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    dataset = st.selectbox(
        "Dataset",
        ["People Wikipedia", "20 Newsgroups"],
        help="People Wikipedia = biographical articles. 20 Newsgroups = news topics."
    )

    n_docs = st.slider("Number of documents", 50, 500, 200, step=50)

    if dataset == "20 Newsgroups":
        ALL_CATEGORIES = [
            "alt.atheism", "comp.graphics", "comp.os.ms-windows.misc",
            "comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware", "comp.windows.x",
            "misc.forsale", "rec.autos", "rec.motorcycles", "rec.sport.baseball",
            "rec.sport.hockey", "sci.crypt", "sci.electronics", "sci.med",
            "sci.space", "soc.religion.christian", "talk.politics.guns",
            "talk.politics.mideast", "talk.politics.misc", "talk.religion.misc",
        ]
        selected_cats = st.multiselect(
            "Filter categories (leave empty = all 20)",
            ALL_CATEGORIES,
            default=["sci.space", "rec.sport.hockey", "sci.med", "comp.graphics"]
        )
    else:
        selected_cats = None

    st.divider()

    feature_method = st.radio(
        "Feature method", ["tfidf", "embedding"],
        help="TF-IDF is fast. Embeddings give better quality but are slower."
    )

    cluster_method = st.radio(
        "Clustering algorithm", ["kmeans", "hierarchical", "gmm"]
    )

    n_clusters = st.slider("Number of clusters (k)", 2, 15, 5)

    find_best_k = st.toggle(
        "🔍 Find best k automatically", value=False,
        help="Runs silhouette scoring for k=2..10 and picks the best."
    )

    st.divider()
    run_btn = st.button("▶ Run Clustering", use_container_width=True, type="primary")


# ── Pipeline ──────────────────────────────────────────────────────────────────
# @st.cache_data handles serializable data (arrays, dicts, lists).
# Fitted sklearn/transformer objects go into st.session_state instead —
# cache_data can't serialize them reliably, which silently broke Predict.

@st.cache_data(show_spinner=False)
def load_and_preprocess(dataset, n_docs, selected_cats):
    """Load raw texts and clean them. Cached separately so we don't redo this on every setting change."""
    if dataset == "People Wikipedia":
        raw = load_people_wiki(path="data/people_wiki.csv", n=n_docs)
    else:
        raw = load_20newsgroups(
            categories=list(selected_cats) if selected_cats else None, n=n_docs
        )
    prep = Preprocessor()
    cleaned = [prep.preprocess(t) for t in raw]
    return cleaned


def run_pipeline(cleaned, feature_method, cluster_method, n_clusters, find_best_k):
    """
    Fit features + clustering. Stores fitted objects in session_state
    so Predict can use them after the cached data is retrieved.
    """
    from sklearn.metrics import silhouette_score

    # Features
    extractor = FeatureExtractor(method=feature_method)
    X = extractor.fit_transform(cleaned)

    # Optionally find best k
    k_scores = {}
    chosen_k = n_clusters
    if find_best_k:
        for k in range(2, 11):
            c = Clusterer(method=cluster_method, n_clusters=k, random_state=42)
            c.fit(X)
            k_scores[k] = round(silhouette_score(X, c.labels_), 4)
        chosen_k = max(k_scores, key=k_scores.get)

    # Cluster
    clusterer = Clusterer(method=cluster_method, n_clusters=chosen_k, random_state=42)
    clusterer.fit(X)
    labels = clusterer.labels_

    # Evaluate
    evaluator = Evaluator()
    silhouette = evaluator(X, labels)
    sizes      = evaluator.get_cluster_sizes(labels)
    vectorizer = extractor._vectorizer if feature_method == 'tfidf' else None
    top_terms  = evaluator.get_top_terms(labels, cleaned, vectorizer) if vectorizer else {}
    rep_docs   = evaluator.get_representative_docs(X, labels, cleaned)

    # ✅ Store fitted objects in session_state — safe from serialization issues
    st.session_state["extractor"] = extractor
    st.session_state["clusterer"] = clusterer

    return dict(
        X=X, labels=labels, cleaned=cleaned,
        silhouette=silhouette, sizes=sizes,
        top_terms=top_terms, rep_docs=rep_docs,
        k_scores=k_scores, chosen_k=chosen_k,
    )


# ── Main area ─────────────────────────────────────────────────────────────────
if not run_btn and "results" not in st.session_state:
    st.info("Configure settings in the sidebar and click **▶ Run Clustering** to start.")
    st.stop()

if run_btn:
    with st.spinner("Running pipeline — this may take a moment on first run..."):
        try:
            cats_key = tuple(selected_cats) if selected_cats else None
            cleaned  = load_and_preprocess(dataset, n_docs, cats_key)
            results  = run_pipeline(cleaned, feature_method, cluster_method, n_clusters, find_best_k)
            st.session_state["results"] = results
        except FileNotFoundError:
            st.error("**people_wiki.csv not found.** Place it at `data/people_wiki.csv` and re-run.")
            st.stop()

results = st.session_state["results"]
X       = results["X"]
labels  = results["labels"]
cleaned = results["cleaned"]

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_overview, tab_clusters, tab_viz, tab_elbow, tab_predict = st.tabs(
    ["📊 Overview", "🔍 Clusters", "🖼️ Visualizations", "📈 Best-k", "🔮 Predict"]
)

# ── Tab 1: Overview ───────────────────────────────────────────────────────────
with tab_overview:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Documents",    len(cleaned))
    col2.metric("Clusters (k)", results["chosen_k"])
    col3.metric("Silhouette ↑", f"{results['silhouette']:.4f}")
    col4.metric("Features",     X.shape[1])

    st.divider()
    st.subheader("Cluster sizes")
    sizes = results["sizes"]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar([f"C{k}" for k in sorted(sizes)],
           [sizes[k] for k in sorted(sizes)],
           color=plt.cm.viridis(np.linspace(0.2, 0.8, len(sizes))))
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Documents")
    ax.set_title("Documents per cluster")
    st.pyplot(fig)
    plt.close(fig)

    st.divider()
    st.subheader("Sample preprocessed documents")
    for i, doc in enumerate(cleaned[:5]):
        st.text(f"[{i}] {doc[:200]}...")

# ── Tab 2: Clusters ───────────────────────────────────────────────────────────
with tab_clusters:
    top_terms = results["top_terms"]
    rep_docs  = results["rep_docs"]

    for cid in sorted(results["sizes"]):
        count = results["sizes"][cid]
        with st.expander(f"Cluster {cid}  —  {count} documents", expanded=(cid == 0)):
            if top_terms:
                st.markdown("**Top terms:** " + "  ·  ".join(
                    [f"`{t}`" for t in top_terms.get(cid, [])]
                ))
            else:
                st.caption("Top terms not available with embedding features.")

            st.markdown("**Representative documents:**")
            for doc in rep_docs.get(cid, []):
                st.markdown(f"> {doc[:300].replace(chr(10), ' ')}...")

# ── Tab 3: Visualizations ─────────────────────────────────────────────────────
with tab_viz:
    viz = Visualizer()
    v_col1, v_col2 = st.columns(2)

    with v_col1:
        st.subheader("PCA")
        with st.spinner("Rendering PCA..."):
            fig_pca = viz.plot_pca(X, labels, title="Clusters — PCA")
            if fig_pca:
                st.pyplot(fig_pca)
                plt.close(fig_pca)

    with v_col2:
        st.subheader("t-SNE")
        with st.spinner("Rendering t-SNE (slow for large datasets)..."):
            fig_tsne = viz.plot_tsne(X, labels, title="Clusters — t-SNE")
            st.pyplot(fig_tsne)
            plt.close(fig_tsne)

    st.subheader("Dendrogram (Ward linkage)")
    X_sample = X[:100]
    with st.spinner("Rendering dendrogram..."):
        fig_dend = viz.plot_dendrogram(X_sample, title="Ward Dendrogram (first 100 docs)")
        st.pyplot(fig_dend)
        plt.close(fig_dend)

# ── Tab 4: Best-k ─────────────────────────────────────────────────────────────
with tab_elbow:
    if not results["k_scores"]:
        st.info("Enable **Find best k automatically** in the sidebar to see this chart.")
    else:
        k_scores = results["k_scores"]
        best_k   = results["chosen_k"]

        fig, ax = plt.subplots(figsize=(8, 4))
        ks     = sorted(k_scores)
        scores = [k_scores[k] for k in ks]
        ax.plot(ks, scores, marker='o', color='steelblue')
        ax.axvline(best_k, color='tomato', linestyle='--',
                   label=f"Best k={best_k}  ({k_scores[best_k]:.4f})")
        ax.set_xlabel("k (number of clusters)")
        ax.set_ylabel("Silhouette Score")
        ax.set_title("Silhouette Score vs. k")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

        st.success(f"Best k = **{best_k}** with silhouette = **{k_scores[best_k]}**")
        st.dataframe({"k": ks, "Silhouette Score": scores},
                     use_container_width=True, hide_index=True)

# ── Tab 5: Predict ────────────────────────────────────────────────────────────
with tab_predict:
    st.subheader("Assign a new document to a cluster")
    new_doc = st.text_area(
        "Paste any text here:",
        value="A biography about a Nobel Prize-winning physicist who studied quantum mechanics.",
        height=120
    )

    if st.button("🔮 Predict cluster"):
        # ✅ Pull fitted objects from session_state — always valid
        extractor = st.session_state.get("extractor")
        clusterer = st.session_state.get("clusterer")

        if extractor is None or clusterer is None:
            st.warning("Please run the pipeline first using the **▶ Run Clustering** button.")
        else:
            prep        = Preprocessor()
            cleaned_new = prep.preprocess(new_doc)
            new_X       = extractor.transform([cleaned_new])
            cluster     = clusterer.predict(new_X)[0]

            st.success(f"✅ Assigned to **Cluster {cluster}**")

            if results["top_terms"]:
                terms = results["top_terms"].get(cluster, [])
                st.markdown("**Top terms for this cluster:** " + "  ·  ".join(
                    [f"`{t}`" for t in terms]
                ))

            st.markdown("**Representative documents from this cluster:**")
            for doc in results["rep_docs"].get(cluster, []):
                st.markdown(f"> {doc[:300].replace(chr(10), ' ')}...")