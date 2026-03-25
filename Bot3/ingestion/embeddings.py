from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

def get_embeddings(texts):
    texts = [str(t) for t in texts if t is not None]
    return model.encode(texts, show_progress_bar=True)