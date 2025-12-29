import numpy as np

# Global state to keep track of fitting
_vectorizer = None
is_fitted = False

def get_vectorizer():
    global _vectorizer
    if _vectorizer is None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        _vectorizer = TfidfVectorizer(max_features=512, stop_words='english', ngram_range=(1, 2))
    return _vectorizer

def fit_corpus(texts):
    """Fit the vectorizer on the provided corpus"""
    global is_fitted
    if texts:
        v = get_vectorizer()
        v.fit(texts)
        is_fitted = True
        print(f"Vectorizer fitted on {len(texts)} documents")

def embed(text):
    """Create TF-IDF embedding for text"""
    global is_fitted
    
    v = get_vectorizer()
    if not is_fitted:
        # Fallback fit if not already fitted
        basic_terms = ['sugar', 'salt', 'wheat', 'milk', 'eggs', 'soy', 'nuts', 'preservatives', 'fat', 'protein', 'carbs']
        v.fit(basic_terms)
        is_fitted = True

    if isinstance(text, str) and text.strip():
        try:
            # Transform text to TF-IDF vector
            vector = v.transform([text]).toarray()[0]
            return vector.astype(np.float32)
        except Exception as e:
            print(f"Embedding error: {e}")
            return np.zeros(v.max_features, dtype=np.float32)
    
    return np.zeros(v.max_features, dtype=np.float32)