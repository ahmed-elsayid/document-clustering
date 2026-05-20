import pandas as pd
from sklearn.datasets import fetch_20newsgroups

def load_people_wiki(path="data/people_wiki.csv", n=None) -> list[str]:
    """
    Load biographical texts from the People Wikipedia CSV.
    Set n to an integer to load only the first n rows (useful for testing).
    """
    df = pd.read_csv(path)
    if n:
        df = df.iloc[:n]
    return df['text'].tolist()


def load_20newsgroups(categories=None, n=None) -> list[str]:
    """
    Load documents from the 20 Newsgroups dataset (downloaded automatically).
    Pass a list of category names to load a subset, e.g.:
        categories=['sci.space', 'rec.sport.hockey']
    Set n to limit the number of documents returned.
    """
    data = fetch_20newsgroups(
        subset='all',
        categories=categories,
        remove=('headers', 'footers', 'quotes'),  # strip metadata for cleaner text
        random_state=42
    )
    texts = data.data
    if n:
        texts = texts[:n]
    return texts