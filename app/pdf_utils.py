import pypdfium2 as pdfium
from .config import CHUNK_SIZE, CHUNK_OVERLAP

def pdf_to_chunks(path: str):
    """
    Ultra-fast PDF text extraction using pypdfium2.
    Returns a list of {"text": chunk, "page": page_number}.
    """
    chunks = []
    
    try:
        print(f"[pdf_to_chunks] Opening PDF: {path}", flush=True)
        pdf = pdfium.PdfDocument(path)
        total_pages = len(pdf)
        print(f"[pdf_to_chunks] PDF has {total_pages} pages", flush=True)

        for page_number in range(total_pages):
            try:
                print(f"[pdf_to_chunks] Processing page {page_number + 1}/{total_pages}", flush=True)
                page = pdf[page_number]
                text_page = page.get_textpage()
                text = text_page.get_text_range() or ""
                
                print(f"[pdf_to_chunks] Page {page_number + 1} extracted {len(text)} chars", flush=True)

                # Chunk this page's text
                if not text.strip():
                    print(f"[pdf_to_chunks] Page {page_number + 1} is empty, skipping", flush=True)
                    continue
                
                start = 0
                length = len(text)
                page_chunks = 0

                while start < length:
                    end = min(start + CHUNK_SIZE, length)
                    chunk_text = text[start:end].strip()

                    if chunk_text:
                        chunks.append({
                            "text": chunk_text,
                            "page": page_number + 1
                        })
                        page_chunks += 1

                    # Move forward - ensure we always progress
                    if end >= length:
                        break
                    
                    # Move start forward, considering overlap
                    next_start = end - CHUNK_OVERLAP
                    
                    # Ensure we're always moving forward
                    if next_start <= start:
                        next_start = start + 1
                    
                    start = next_start

                print(f"[pdf_to_chunks] Page {page_number + 1} created {page_chunks} chunks", flush=True)
                
            except Exception as e:
                print(f"[pdf_to_chunks] ERROR on page {page_number + 1}: {e}", flush=True)
                import traceback
                traceback.print_exc()
                continue  # Skip problematic pages

        print(f"[pdf_to_chunks] DONE - Total chunks: {len(chunks)}", flush=True)
        
    except Exception as e:
        print(f"[pdf_to_chunks] FATAL ERROR: {e}", flush=True)
        import traceback
        traceback.print_exc()
        raise

    return chunks