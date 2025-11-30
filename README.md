# Ollama RAG-Based PDF Question Answering System

## Overview
This project implements a **RAG (Retrieval-Augmented Generation) pipeline** for answering questions from PDFs using **Ollama**.  
It retrieves relevant text chunks and generates answers with **source page numbers**.

## Deliverables
1. RAG pipeline (`app/indexer.py`, `app/llm_client.py`, `app/pdf_utils.py`)  
2. API endpoint (`app/main.py`)  
3. PDF ingestion script / notebook (`scripts/ingest_pdf.py`, `notebooks/pdf_ingestion.ipynb`)  
4. README (this file)  

## Installation
```bash
git clone <repo_url>
cd Ollama_RAG
pip install -r requirements.txt

-----------------------------------
1️⃣ RAG Pipeline

Purpose: Retrieve relevant text chunks from a PDF and generate answers to user questions.

Components:

PDF Ingestion

Extract text from PDF pages.

Split into chunks with metadata (page numbers).

Vectorization

Convert text chunks to embeddings (OpenAI embeddings or any other embedding model).

Store embeddings + metadata in a vector database (FAISS, Chroma, Milvus).

Retrieval

Given a user question, embed it.

Retrieve top k similar chunks from the vector store.

Answer Generation

Pass retrieved chunks + question to a generative model (GPT) to generate the answer.

Return answer along with source page numbers.

Client-ready Notes:

Ensure that chunking preserves page references.

Consider caching embeddings for frequently accessed PDFs.

2️⃣ API Endpoint

Endpoint: POST /query

Request JSON:

-----------------------------------

# Project Overview


# Installation

git clone <repo>: https://github.com/Jayaprakash99747/RAG-Based-PDF-Question-Answering-System.git

cd project
pip install -r requirements.txt


# Environment Variables

.env file:

# i used OLLAMA:

PROVIDER=local  # Fast embeddings (sentence-transformers)
CHAT_MODEL=llama3.2  # Ollama for dynamic responses
EMBEDDING_MODEL=all-MiniLM-L6-v2  # Fast local embedding
MIN_SIMILARITY=0.3
CHUNK_SIZE=500  # Smaller for speed/fewer chunks
CHUNK_OVERLAP=100
OLLAMA_BASE_URL=http://localhost:11434

OPENAI_API_KEY=your_api_key_here


# How to Run

Ingest PDFs: Run ingest_pdf.py or notebook to create vector store.

# Start API:

uvicorn main:app --reload




Query API: Use POST /query with JSON body.

# Example

{
  "pdf_id": "example_pdf_001",
  "question": "What methodology does the document suggest for improving model performance?",
  "top_k": 5
}


# Response:

{
  "answer": " ",
  "sources": [2, 5]
}


# Dependencies

fastapi
uvicorn[standard]
python-multipart
pypdfium2
openai
chromadb
python-dotenv
pydantic
tqdm
requests
sentence-transformers
numpy 

