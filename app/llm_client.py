import requests
from openai import OpenAI
from .config import CHAT_MODEL, PROVIDER, OLLAMA_BASE_URL, OPENAI_API_KEY
from .indexer import embedding_model, get_embeddings_batch  # For fallback re-rank
from numpy import dot
from numpy.linalg import norm

if PROVIDER == "openai" or (PROVIDER == "local" and OPENAI_API_KEY):
    openai_client = OpenAI()
else:
    openai_client = None

SYSTEM_PROMPT = """
You are an assistant that MUST answer ONLY from the provided document snippets.
- Use ONLY the information present in the snippets given.
- If the answer is not present in the snippets, respond exactly: "I don't know — not in the document."
- When you provide facts, append citations in square brackets using page numbers, e.g. [Page 3].
- Keep answers concise and avoid hallucination.
"""

def build_prompt(question: str, retrieved_texts: list) -> list:
    """
    retrieved_texts: list of strings (already include page marks e.g. "[Page 3] ...")
    returns messages list for the chat API
    """
    context = "\n\n".join(retrieved_texts)
    user = f"Question: {question}\n\nContext snippets:\n{context}\n\nAnswer concisely and include page citations as [Page X]."
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user}
    ]

def call_chat_model(messages: list, temperature: float = 0.0, max_tokens: int = 512) -> str:
    """
    Call chat model based on provider.
    Falls back to dynamic extraction if no LLM available.
    """
    # Dynamic Fallback: Re-rank chunks, extract query-overlapping sentences
    def dynamic_fallback(retrieved_texts: list, question: str):
        print("[call_chat_model] Using dynamic extraction", flush=True)
        if not retrieved_texts or not embedding_model:
            return "I don't know — not in the document."
        
        # Extract clean texts and pages
        clean_texts = []
        pages = []
        for text in retrieved_texts:
            if '[Page ' in text:
                page_part = text.split('[Page ')[1].split(']')[0]
                clean_text = text.split('] ', 1)[1] if '] ' in text else text
                clean_texts.append(clean_text.strip())
                pages.append(int(page_part) if page_part.isdigit() else page_part)
            else:
                clean_texts.append(text.strip())
                pages.append("?")
        
        if not clean_texts:
            return "I don't know — not in the document."
        
        # Step 1: Re-rank by embedding cosine similarity to query
        query_emb = embedding_model.encode([question])
        text_embs = embedding_model.encode(clean_texts)
        similarities = []
        for i, emb in enumerate(text_embs):
            sim = dot(query_emb, emb) / (norm(query_emb) * norm(emb))
            similarities.append((i, float(sim)))
        
        # Top 4 chunks by sim
        top_indices = sorted(similarities, key=lambda x: x[1], reverse=True)[:4]
        top_chunks = [(clean_texts[idx], pages[idx], sim) for idx, sim in top_indices if sim > 0.3]  # Threshold for relevance
        
        if not top_chunks:
            return "I don't know — not in the document."
        
        # Step 2: Dynamic sentence extraction – sentences with most query word overlap
        query_words = set(question.lower().split())  # Dynamic query terms
        all_sentences = []
        for chunk, page, sim in top_chunks:
            sentences = [s.strip() for s in chunk.split('.') if s.strip() and len(s) > 10]  # Valid sentences
            for sent in sentences:
                overlap = len([w for w in query_words if w in sent.lower()])
                if overlap > 0:  # Only if matches query
                    all_sentences.append((sent, page, overlap / len(query_words)))
        
        # Rank sentences by overlap ratio
        all_sentences.sort(key=lambda x: x[2], reverse=True)
        top_sentences = all_sentences[:3]  # Top 3
        
        if not top_sentences:
            return "I don't know — not in the document."
        
        # Step 3: Pure dynamic synthesis – concat top sentences with pages
        answer = f"From the document:\n"
        for i, (sent, page, ratio) in enumerate(top_sentences, 1):
            answer += f"{i}. {sent.capitalize()} [{page}]\n"
        return answer.strip()
    
    try:
        if PROVIDER == "ollama":
            # Ollama chat completion (dynamic via prompt)
            prompt = "\n\n".join([f"{m['role']}: {m['content']}" for m in messages])
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": CHAT_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens
                    }
                }
            )
            resp.raise_for_status()
            return resp.json()["response"].strip()
            
        elif openai_client:
            # OpenAI chat completion
            resp = openai_client.chat.completions.create(
                model=CHAT_MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            return resp.choices[0].message.content.strip()
            
        else:
            # No LLM: Use dynamic fallback
            user_msg = [m for m in messages if m['role'] == 'user'][0]['content']
            if "Context snippets:" in user_msg:
                context_part = user_msg.split("Context snippets:")[1].split("\n\nAnswer")[0].strip()
                retrieved_texts = [t.strip() for t in context_part.split('\n\n') if t.strip()]
            else:
                retrieved_texts = []
            question = user_msg.split("Question:")[1].split("\n\nContext")[0].strip() if "Question:" in user_msg else ""
            return dynamic_fallback(retrieved_texts, question)
            
    except Exception as e:
        print(f"[call_chat_model] ERROR: {e}", flush=True)
        # On error: Use dynamic fallback
        user_msg = [m for m in messages if m['role'] == 'user'][0]['content']
        if "Context snippets:" in user_msg:
            context_part = user_msg.split("Context snippets:")[1].split("\n\nAnswer")[0].strip()
            retrieved_texts = [t.strip() for t in context_part.split('\n\n') if t.strip()]
        else:
            retrieved_texts = []
        question = user_msg.split("Question:")[1].split("\n\nContext")[0].strip() if "Question:" in user_msg else ""
        return dynamic_fallback(retrieved_texts, question)