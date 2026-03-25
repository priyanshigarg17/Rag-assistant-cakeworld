import faiss
import numpy as np

class FAISSStore:
    def __init__(self, dim):
        self.index = faiss.IndexFlatL2(dim)
        self.texts = []

    def add(self, embeddings, texts):
        self.index.add(np.array(embeddings, dtype=np.float32))
        self.texts.extend(texts)

    def search(self, query_embedding, k=5):
        k = min(k, len(self.texts))  # Guard if index has fewer than k items
        if k == 0:
            return []
        D, I = self.index.search(np.array([query_embedding], dtype=np.float32), k)
        return [self.texts[i] for i in I[0] if i < len(self.texts)]