import os
from pathlib import Path
from dotenv import load_dotenv  

# Load environment variables from .env
load_dotenv()                   

BASE_DIR = Path(__file__).resolve().parent.parent

# Choose provider: "openai", "ollama", or "local"
PROVIDER = os.getenv("PROVIDER", "local")  # Default local for speed

# OpenAI settings
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Ollama settings
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", str(BASE_DIR / "data" / "chroma_db"))

# similarity threshold (cosine) below which we refuse to answer
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", 0.3))

# chunking settings
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))  # Smaller for speed
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))

# Model settings based on provider
if PROVIDER == "local":
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2")  # Ollama for chat
elif PROVIDER == "ollama":
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2")
else:  # openai
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")

# chroma collection name prefix
COLLECTION_PREFIX = "pdfs_"

# Print config on startup
print(f">>> CONFIG: Provider={PROVIDER}")
print(f">>> CONFIG: Embedding model={EMBEDDING_MODEL}")
print(f">>> CONFIG: Chat model={CHAT_MODEL}")

# Ensure API key present for OpenAI
if PROVIDER == "openai" and not OPENAI_API_KEY:
    print("WARNING: OPENAI_API_KEY not set!")