import warnings
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer

warnings.filterwarnings("ignore", category=UserWarning, module='sentence_transformers')


class FeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, method='tfidf', max_features=1000,embedding_model='all-MiniLM-L6-v2'):
        self.method = method
        self.max_features = max_features
        self.embedding_model = embedding_model

        self._vectorizer = None   # used by tfidf
        self._encoder = None      # used by embedding

    def fit(self, X):
        if self.method == 'tfidf':
            self._vectorizer = TfidfVectorizer(max_features=self.max_features)
            self._vectorizer.fit(X)

        elif self.method == 'embedding':
            self._encoder = SentenceTransformer(self.embedding_model)

        else:
            raise ValueError("method must be 'tfidf' or 'embedding'")

        return self

    def transform(self, X):
        if self.method == 'tfidf':
            if self._vectorizer is None:
                raise RuntimeError("Call fit() before transform().")
            return normalize(self._vectorizer.transform(X))

        elif self.method == 'embedding':
            if self._encoder is None:
                raise RuntimeError("Call fit() before transform().")
            embeddings = self._encoder.encode(
                X, show_progress_bar=True, convert_to_numpy=True
            )
            return normalize(embeddings)

        else:
            raise ValueError("method must be 'tfidf' or 'embedding'")

    def fit_transform(self, X):
        return self.fit(X).transform(X)