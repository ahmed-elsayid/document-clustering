# 🗂️ Document Clustering

Unsupervised learning project that clusters text documents using K-Means, Hierarchical Clustering, and Gaussian Mixture Models. Supports two datasets, two feature extraction methods, and includes a Streamlit web app.

---

## 📁 Project Structure

```
.
├── src/
│   ├── preprocessing.py   # Text cleaning, tokenization, lemmatization
│   ├── features.py        # TF-IDF and sentence embedding extraction
│   ├── clustering.py      # K-Means, Hierarchical, GMM
│   ├── evaluation.py      # Silhouette score, top terms, representative docs
│   ├── visualization.py   # PCA, t-SNE, Dendrogram plots
│   └── utils.py           # Dataset loaders
├── data/                  # Put your CSV here (not tracked by git)
├── main.py                # CLI pipeline
├── app.py                 # Streamlit web app
├── requirements.txt
└── README.md
```

---

## 📦 Installation

```bash
# 1. Clone the repo
git clone https://github.com/ahmed-elsayid/document-clustering.git
cd document-clustering

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 📂 Datasets

### People Wikipedia
Download `people_wiki.csv` and place it at `data/people_wiki.csv`.  
Each row has a `text` column containing a biographical article.

### 20 Newsgroups
No download needed — fetched automatically via `sklearn.datasets.fetch_20newsgroups`.

---

## ⚙️ Configuration (`main.py`)

Edit the config block at the top of `main.py`:

```python
DATASET        = 'people_wiki'   # 'people_wiki' or 'newsgroups'
FEATURE_METHOD = 'tfidf'         # 'tfidf' (fast) or 'embedding' (better quality)
CLUSTER_METHOD = 'kmeans'        # 'kmeans', 'hierarchical', or 'gmm'
N_CLUSTERS     = 5
FIND_BEST_K    = False           # True = auto-select best k via silhouette score
N_DOCS         = 200             # Number of documents to load
```

---

## 🚀 Usage

### Run the CLI pipeline
```bash
python main.py
```

### Launch the Streamlit app
```bash
streamlit run app.py
```

---

## 🔬 Features

| Feature | Details |
|---|---|
| **Preprocessing** | Lowercase, URL removal, stopwords, lemmatization (NLTK) |
| **TF-IDF** | Sparse bag-of-words, L2-normalized |
| **Embeddings** | `all-MiniLM-L6-v2` via `sentence-transformers` |
| **K-Means** | Fast, works with sparse matrices |
| **Hierarchical** | Agglomerative with Ward linkage |
| **GMM** | Soft clustering with Gaussian Mixture Models |
| **Evaluation** | Silhouette score, top terms per cluster, representative docs |
| **Best-k search** | Silhouette sweep over k=2..10 |
| **Visualizations** | PCA, t-SNE, Dendrogram |
| **Web app** | Interactive Streamlit UI with all settings in a sidebar |

---

## 🖥️ Streamlit App

The app exposes all settings in a sidebar and has five tabs:

- **📊 Overview** — metrics and cluster size chart  
- **🔍 Clusters** — top terms and example documents per cluster  
- **🖼️ Visualizations** — PCA, t-SNE, and Dendrogram side by side  
- **📈 Best-k** — silhouette vs. k line chart  
- **🔮 Predict** — paste new text and see which cluster it belongs to  

---

## 📊 Example Results (20 Newsgroups, k=6, embeddings)

```
Silhouette Score : 0.0747
Cluster 0  (38 docs)   — sports / hockey
Cluster 1  (41 docs)   — space / science
Cluster 2  (29 docs)   — religion / politics
Cluster 3  (35 docs)   — computers / hardware
Cluster 4  (33 docs)   — medicine / health
Cluster 5  (24 docs)   — cars / motorcycles
```

> Note: silhouette scores on short news texts are naturally low (0.05–0.15).  
> This is expected — the clusters are still semantically meaningful.

---

## 🤝 Contributing

Pull requests are welcome. For major changes please open an issue first.

---

## 📄 License

MIT
