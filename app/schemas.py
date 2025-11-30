from pydantic import BaseModel
from typing import Optional, List

class UploadResp(BaseModel):
    pdf_id: Optional[str]
    chunks_indexed: int
    message: Optional[str] = None

class StatusResp(BaseModel):
    pdf_id: str
    status: str
    chunks: int
    error: Optional[str] = None
    filename: Optional[str] = None

class QueryIn(BaseModel):
    pdf_id: str
    question: str
    top_k: Optional[int] = 5

class EvidenceItem(BaseModel):
    page: Optional[int]
    snippet: str

class QueryOut(BaseModel):
    answer: str
    citations: List[EvidenceItem]
    evidence: List[str]