"""
search_engine.py
Local NLP search engine using TF-IDF (no cloud, no API keys needed).
TF-IDF = Term Frequency - Inverse Document Frequency.
It finds documents most relevant to your query using NLP math.
"""

import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sample_data import DOCUMENTS


class LocalSearchEngine:
    def __init__(self):
        self.documents = DOCUMENTS
        self.vectorizer = TfidfVectorizer(
            stop_words="english",   # Ignore common words like "the", "is", "how"
            ngram_range=(1, 2),     # Match single words AND two-word phrases
            max_features=5000
        )
        self._build_index()

    def _build_index(self):
        """Build the TF-IDF matrix from all documents."""
        # Combine title + content for richer matching
        corpus = [
            f"{doc['title']} {doc['title']} {doc['content']}"
            for doc in self.documents
        ]
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        print(f"✅ Search index built with {len(self.documents)} documents.")

    def _highlight(self, content, query):
        """Wrap matching words in <mark> tags for highlighting."""
        words = set(re.findall(r'\w+', query.lower()))
        words -= {"how", "do", "i", "the", "a", "an", "is", "what", "when",
                  "where", "can", "my", "we", "are", "for", "to", "of"}

        def replacer(match):
            word = match.group(0)
            if word.lower() in words:
                return f"<mark>{word}</mark>"
            return word

        return re.sub(r'\b\w+\b', replacer, content)

    def search(self, query, category_filter=None, top_k=10):
        """
        Search documents using NLP (TF-IDF + cosine similarity).
        Returns top matching documents sorted by relevance score.
        """
        if not query.strip():
            return []

        # Filter by category first if needed
        if category_filter:
            filtered_docs = [d for d in self.documents if d["category"] == category_filter]
            filtered_indices = [i for i, d in enumerate(self.documents) if d["category"] == category_filter]
        else:
            filtered_docs = self.documents
            filtered_indices = list(range(len(self.documents)))

        if not filtered_docs:
            return []

        # Transform query into TF-IDF vector
        query_vector = self.vectorizer.transform([query])

        # Get scores only for filtered documents
        filtered_matrix = self.tfidf_matrix[filtered_indices]
        scores = cosine_similarity(query_vector, filtered_matrix).flatten()

        # Sort by score descending
        ranked_indices = scores.argsort()[::-1]

        results = []
        for idx in ranked_indices[:top_k]:
            score = scores[idx]
            if score == 0:
                continue  # Skip completely irrelevant results
            doc = filtered_docs[idx]
            results.append({
                "id": doc["id"],
                "title": doc["title"],
                "category": doc["category"],
                "content": self._highlight(doc["content"], query),
                "score": round(float(score), 4)
            })

        return results


# Create a single shared instance
engine = LocalSearchEngine()
