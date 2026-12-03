from qdrant_client import QdrantClient
from .config import QDRANT_PATH, QDRANT_COLLECTION
from .embeddings import embed_texts

def retrieve(question, limit=3):
    client = QdrantClient(path=QDRANT_PATH)
    try:
        vector = embed_texts([question])[0]
        response = client.query_points(collection_name=QDRANT_COLLECTION, query=vector,
                                       limit=limit, with_payload=True)
        return [{"text": p.payload.get("text", ""), "source": p.payload.get("source", ""),
                 "page": p.payload.get("page", 1), "score": p.score} for p in response.points]
    finally:
        client.close()
