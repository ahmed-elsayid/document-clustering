import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


# Download required NLTK data on first use
for resource in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']:
    nltk.download(resource, quiet=True)
class Preprocessor:

    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()

    def preprocess(self, text: str) -> str:
        """Full pipeline: clean → tokenize → remove stopwords → lemmatize."""
        text = text.lower()
        text = re.sub(r'http\S+|www\S+', '', text)       # strip URLs
        text = re.sub(r'@\w+|#', '', text)                # strip mentions / hashtags
        text = re.sub(r'[^a-zA-Z\s]', '', text)           # keep letters only
        text = re.sub(r'\s+', ' ', text).strip()          # collapse whitespace

        tokens = word_tokenize(text)
        tokens = [w for w in tokens if w not in self.stop_words]
        tokens = [self.lemmatizer.lemmatize(w) for w in tokens]

        return ' '.join(tokens)