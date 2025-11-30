import os
import time
import requests
from typing import List, Dict
from chromadb import PersistentClient
from openai import OpenAI
from .config import (
    CHROMA_DB_DIR, COLLECTION_PREFIX, EMBEDDING_MODEL, 
    PROVIDER, OLLAMA_BASE_URL
)

# Initialize clients based on provider
if PROVIDER == "openai":
    openai_client = OpenAI()
else:
    openai_client = None

# Initialize sentence-transformers model if using local
if PROVIDER == "local":
    from sentence_transformers import SentenceTransformer
    print(f"[INIT] Loading local embedding model: {EMBEDDING_MODEL}")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"[INIT] Model loaded successfully")
else:
    embedding_model = None

# Ensure chroma storage dir exists
os.makedirs(CHROMA_DB_DIR, exist_ok=True)
chroma_client = PersistentClient(path=CHROMA_DB_DIR)

# Helper to get/create collection for a PDF
def _get_collection_for_pdf(pdf_id: str):
    name = COLLECTION_PREFIX + pdf_id
    try:
        coll = chroma_client.get_collection(name)
    except Exception:
        coll = chroma_client.create_collection(name)
    return coll

# --- Embeddings (batch) ---
def get_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """
    Call embedding API in batch. Returns list of vectors (same order as texts).
    """
    if not texts:
        return []
    
    print(f"[get_embeddings_batch] Encoding {len(texts)} texts with {PROVIDER}...", flush=True)
    start = time.time()
    
    try:
        if PROVIDER == "local":
            # Local sentence-transformers embeddings
            embeddings = embedding_model.encode(texts, show_progress_bar=False)
            embeddings = [emb.tolist() for emb in embeddings]
            elapsed = time.time() - start
            print(f"[get_embeddings_batch] Got embeddings in {elapsed:.2f}s", flush=True)
            return embeddings
            
        elif PROVIDER == "ollama":
            # Ollama embeddings
            embeddings = []
            for text in texts:
                resp = requests.post(
                    f"{OLLAMA_BASE_URL}/api/embeddings",
                    json={"model": EMBEDDING_MODEL, "prompt": text}
                )
                resp.raise_for_status()
                embeddings.append(resp.json()["embedding"])
            elapsed = time.time() - start
            print(f"[get_embeddings_batch] Got embeddings in {elapsed:.2f}s", flush=True)
            return embeddings
            
        else:  # openai
            resp = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
            elapsed = time.time() - start
            print(f"[get_embeddings_batch] Got embeddings in {elapsed:.2f}s", flush=True)
            return [d.embedding for d in resp.data]
            
    except Exception as e:
        print(f"[get_embeddings_batch] ERROR: {e}", flush=True)
        raise

# --- Indexing (batch insert) ---
from concurrent.futures import ThreadPoolExecutor

def index_chunks(pdf_id: str, chunks: List[Dict], batch_size: int = 200):
    if not chunks:
        return {"message": "No chunks to index."}

    coll = _get_collection_for_pdf(pdf_id)

    texts = [c["text"] for c in chunks]
    metadatas = [{"page": c.get("page")} for c in chunks]
    ids = [f"{pdf_id}_chunk_{i}" for i in range(len(chunks))]

    # Split into batches
    batches = [(texts[i:i+batch_size], metadatas[i:i+batch_size], ids[i:i+batch_size])
               for i in range(0, len(texts), batch_size)]
    
    def process_batch(batch):
        batch_texts, batch_meta, batch_ids = batch
        embeddings = get_embeddings_batch(batch_texts)
        coll.add(ids=batch_ids, documents=batch_texts, metadatas=batch_meta, embeddings=embeddings)
        return len(batch_texts)
    
    # Use threads for faster batch processing
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(process_batch, batches))
    
    total_indexed = sum(results)
    print(f"[index_chunks] COMPLETE - Indexed {total_indexed} chunks")
    return {"message": f"Indexed {total_indexed} chunks."}

# --- Query ---
def query_top_k(pdf_id: str, query_embedding: List[float], top_k: int = 5):
    """
    Returns list of items with keys: id, document, metadata, distance
    """
    name = COLLECTION_PREFIX + pdf_id
    try:
        coll = chroma_client.get_collection(name)
    except Exception:
        return []

    res = coll.query(
        query_embeddings=[query_embedding], 
        n_results=top_k, 
        include=['metadatas', 'distances', 'documents']
    )
    
    out = []
    if not res or not res.get('ids'):
        return out
    
    batch_ids = res['ids'][0]
    batch_docs = res['documents'][0]
    batch_mds = res['metadatas'][0]
    batch_dists = res['distances'][0]
    
    for idx in range(len(batch_ids)):
        out.append({
            "id": batch_ids[idx],
            "document": batch_docs[idx],
            "metadata": batch_mds[idx],
            "distance": float(batch_dists[idx]) if batch_dists else None
        })
    return out