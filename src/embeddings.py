from sentence_transformers import SentenceTransformer
from .config import EMBEDDING_MODEL

_model = None

def get_model():
    global _model
    if _model is None:
        print(f"[EMBED] loading model: {EMBEDDING_MODEL}")
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model

def embed_texts(texts):
    if not texts:
        return []
    return get_model().encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

def embedding_dimension():
    return int(get_model().get_sentence_embedding_dimension())
