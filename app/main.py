import os
import uuid
import tempfile
from typing import Dict
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from threading import Thread

# Absolute imports (fix for running from parent dir)
from app.pdf_utils import pdf_to_chunks
from app.indexer import index_chunks, query_top_k, get_embeddings_batch
from app.llm_client import build_prompt, call_chat_model
from app.schemas import UploadResp, QueryIn, QueryOut, StatusResp
from app.config import MIN_SIMILARITY

app = FastAPI(title="RAG PDF Q&A")

# In-memory mapping PDF → metadata
PDF_STORE: Dict[str, dict] = {}

def do_indexing(pdf_id: str, pdf_path: str):
    """
    Synchronous indexing function to run in thread.
    This avoids async complications with blocking I/O.
    """
    import sys
    import traceback
    
    try:
        print(f">>> [THREAD] Background indexing started for {pdf_id}", flush=True)
        print(f">>> [THREAD] PDF path: {pdf_path}", flush=True)
        print(f">>> [THREAD] File exists: {os.path.exists(pdf_path)}", flush=True)
        
        # Extract chunks with timeout check
        print(f">>> [THREAD] Starting pdf_to_chunks...", flush=True)
        chunks = pdf_to_chunks(pdf_path)
        print(f">>> [THREAD] pdf_to_chunks returned! Got {len(chunks)} chunks", flush=True)
        
        if not chunks:
            PDF_STORE[pdf_id]["status"] = "failed"
            PDF_STORE[pdf_id]["error"] = "No text extracted from PDF"
            print(f">>> [THREAD] No chunks for {pdf_id}", flush=True)
            return
        
        # Index chunks (small batch for speed)
        print(f">>> [THREAD] Starting index_chunks for {len(chunks)} chunks...", flush=True)
        index_chunks(pdf_id, chunks, batch_size=10)  # Super small for local speed
        print(f">>> [THREAD] index_chunks complete!", flush=True)
        
        # Update store
        PDF_STORE[pdf_id]["status"] = "ready"
        PDF_STORE[pdf_id]["chunks"] = len(chunks)
        print(f">>> [THREAD] Indexing complete for {pdf_id} ({len(chunks)} chunks)", flush=True)
        
    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"
        tb = traceback.format_exc()
        PDF_STORE[pdf_id]["status"] = "failed"
        PDF_STORE[pdf_id]["error"] = error_msg
        print(f">>> [THREAD] ERROR for {pdf_id}:", flush=True)
        print(f">>> [THREAD] {error_msg}", flush=True)
        print(f">>> [THREAD] Traceback:\n{tb}", flush=True)
        sys.stderr.flush()

# ---------------------------
#      UPLOAD PDF
# ---------------------------
@app.post("/upload", response_model=UploadResp)
async def upload_pdf(file: UploadFile = File(...)):
    print(">>> Upload endpoint started")

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files allowed")

    pdf_id = str(uuid.uuid4())
    
    # Cross-platform temp path
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
        pdf_path = tmp_file.name

    # Save file
    content = await file.read()
    with open(pdf_path, "wb") as f:
        f.write(content)

    print(f">>> PDF saved: {pdf_path} (size: {len(content)} bytes)")

    # Initialize store entry
    PDF_STORE[pdf_id] = {
        "path": pdf_path,
        "status": "processing",
        "chunks": 0,
        "filename": file.filename
    }

    # Start indexing in separate thread
    thread = Thread(target=do_indexing, args=(pdf_id, pdf_path), daemon=True)
    thread.start()
    
    print(f">>> Indexing thread started for {pdf_id}")

    return {
        "pdf_id": pdf_id,
        "chunks_indexed": 0,
        "message": "PDF uploaded. Indexing in progress. Check /status/{pdf_id}"
    }


# ---------------------------
#      CHECK STATUS
# ---------------------------
@app.get("/status/{pdf_id}", response_model=StatusResp)
async def check_status(pdf_id: str):
    if pdf_id not in PDF_STORE:
        raise HTTPException(status_code=404, detail="PDF not found")
    
    info = PDF_STORE[pdf_id]
    return {
        "pdf_id": pdf_id,
        "status": info.get("status", "unknown"),
        "chunks": info.get("chunks", 0),
        "error": info.get("error"),
        "filename": info.get("filename")
    }


# ---------------------------
#      QUERY PDF
# ---------------------------
@app.post("/query", response_model=QueryOut)
async def query_doc(q: QueryIn):
    if q.pdf_id not in PDF_STORE:
        raise HTTPException(status_code=404, detail="PDF not found. Did you upload it?")

    # Check if indexing is complete
    status = PDF_STORE[q.pdf_id].get("status", "unknown")
    if status == "processing":
        raise HTTPException(
            status_code=425, 
            detail="PDF still processing. Check /status/{pdf_id} and try again shortly."
        )
    elif status == "failed":
        error = PDF_STORE[q.pdf_id].get("error", "Unknown error")
        raise HTTPException(status_code=500, detail=f"Indexing failed: {error}")

    print(f">>> Query: '{q.question}' on PDF {q.pdf_id}")

    # Auto-boost top_k for broad queries
    if any(word in q.question.lower() for word in ['what', 'how', 'guidance', 'methodology', 'improve']):
        q.top_k = max(q.top_k, 10)  # More context for advice-like queries
        print(f">>> Boosted top_k to {q.top_k} for broad query")

    # Embed question
    q_emb = get_embeddings_batch([q.question])[0]

    # Retrieve chunks
    raw = query_top_k(q.pdf_id, q_emb, top_k=q.top_k)
    if not raw:
        return {
            "answer": "I don't know — not in the document.", 
            "citations": [], 
            "evidence": []
        }

    # Convert distance to similarity
    best_dist = raw[0].get("distance")
    sim = 1.0 / (1.0 + best_dist) if best_dist is not None else 1

    print(f">>> Best similarity: {sim:.3f} (threshold: {MIN_SIMILARITY})")

    if sim < MIN_SIMILARITY:
        print(f">>> Warning: Similarity below threshold, but will attempt to answer anyway")

    # Build evidence and citations
    retrieved_texts = []
    citations = []

    for r in raw:
        page = r.get("metadata", {}).get("page", "?")
        text = r.get("document", "")

        retrieved_texts.append(f"[Page {page}] {text}")
        citations.append({
            "page": int(page) if isinstance(page, (int, float)) else None,
            "snippet": text[:200]
        })

    # Build prompt and call LLM (Ollama dynamic)
    messages = build_prompt(q.question, retrieved_texts)
    answer = call_chat_model(messages)

    print(f">>> Answer generated: {answer[:100]}...")
    
    return {
        "answer": answer, 
        "citations": citations, 
        "evidence": retrieved_texts
    }


@app.get("/")
def root():
    return {"message": "RAG PDF Q&A API running"}


@app.get("/list")
def list_pdfs():
    """List all uploaded PDFs and their status"""
    return {
        "pdfs": [
            {
                "pdf_id": pid,
                "status": info.get("status"),
                "chunks": info.get("chunks", 0),
                "filename": info.get("filename")
            }
            for pid, info in PDF_STORE.items()
        ]
    }