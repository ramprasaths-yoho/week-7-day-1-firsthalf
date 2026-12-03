import hashlib
import time
import uuid
from pathlib import Path
from qdrant_client import QdrantClient, models
from .config import CHUNK_SIZE, CHUNK_OVERLAP, QDRANT_PATH, QDRANT_COLLECTION
from .loaders import load_documents, parse_document
from .chunker import chunk_text
from .embeddings import embed_texts, embedding_dimension

_NAMESPACE = uuid.UUID("9c6d0f8d-7f3d-4a93-b5a4-25a7f0d2f7a1")

def stable_id(source, page, section, chunk_index, text):
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return str(uuid.uuid5(_NAMESPACE, f"{source}|{page}|{section}|{chunk_index}|{digest}"))

def log_step(step, count, started):
    print(f"[{step}] count={count} elapsed={time.perf_counter()-started:.2f}s")

def index_documents(folder):
    total = time.perf_counter()
    t = time.perf_counter()
    docs = load_documents(folder)
    log_step("LOAD", len(docs), t)
    if not docs:
        raise ValueError("No PDF, DOCX or TXT documents found.")

    t = time.perf_counter()
    parsed = []
    for doc in docs:
        parsed.extend([{**page, "source": doc["source"]} for page in parse_document(doc)])
    log_step("PARSE", len(parsed), t)

    t = time.perf_counter()
    chunks = []
    for record in parsed:
        for idx, text in enumerate(chunk_text(record["text"], CHUNK_SIZE, CHUNK_OVERLAP)):
            chunks.append({"source": record["source"], "page": record["page"],
                           "section": record["section"], "chunk_index": idx, "text": text})
    log_step("CHUNK", len(chunks), t)
    if not chunks:
        raise ValueError("No extractable text found in the documents.")

    t = time.perf_counter()
    vectors = embed_texts([c["text"] for c in chunks])
    log_step("EMBED", len(vectors), t)

    t = time.perf_counter()
    client = QdrantClient(path=QDRANT_PATH)
    dimension = embedding_dimension()
    if client.collection_exists(QDRANT_COLLECTION):
        info = client.get_collection(QDRANT_COLLECTION)
        if info.config.params.vectors.size != dimension:
            client.delete_collection(QDRANT_COLLECTION)
    if not client.collection_exists(QDRANT_COLLECTION):
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE))
    sources = sorted({d["source"] for d in docs})
    client.delete(collection_name=QDRANT_COLLECTION,
        points_selector=models.FilterSelector(filter=models.Filter(must=[
            models.FieldCondition(key="source", match=models.MatchAny(any=sources))])), wait=True)
    points = []
    for item, vector in zip(chunks, vectors):
        pid = stable_id(item["source"], item["page"], item["section"], item["chunk_index"], item["text"])
        points.append(models.PointStruct(id=pid, vector=vector, payload={**item, "stable_id": pid}))
    client.upsert(collection_name=QDRANT_COLLECTION, points=points, wait=True)
    log_step("STORE", len(points), t)
    client.close()
    print(f"[DONE] loaded {len(docs)} docs -> parsed {len(parsed)} pages/sections -> "
          f"{len(chunks)} chunks -> {len(vectors)} embeddings -> stored {len(points)} points")
    print(f"[DONE] total_elapsed={time.perf_counter()-total:.2f}s")
    return {"documents": len(docs), "pages": len(parsed), "chunks": len(chunks),
            "embeddings": len(vectors), "points": len(points)}

if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    index_documents(project / "data" / "documents")
