from sklearn.feature_extraction.text import TfidfVectorizer


def build_vectorizer() -> TfidfVectorizer:
    """TF-IDF over single words and word pairs seen in at least 2 messages."""
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2)
