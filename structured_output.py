from pydantic import BaseModel, Field
from typing import List
from datetime import datetime, timezone

class ArticleResponse(BaseModel):
    title: str = Field(..., description="The title of the generated article.")
    subtitle: str = Field(..., description="The subtitle of the generated article.")
    summary: str = Field(..., description="A brief summary of the article.")
    article_markdown: str = Field(..., description="The full article body formatted in Markdown.")
    keywords: List[str] = Field(..., description="A list of relevant keywords for the article.")
    references: List[str] = Field(..., description="A list of references used in the article.")
    source_documents: List[str] = Field(..., description="Local documents or sources used.")
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(), description="Timestamp of generation.")

class ResearchResponse(BaseModel):
    topic: str = Field(..., description="The research topic.")
    research_summary: str = Field(..., description="A comprehensive summary of the research.")
    important_points: List[str] = Field(..., description="Key points extracted from the research.")
    sources: List[str] = Field(..., description="A list of sources consulted.")

class RAGResponse(BaseModel):
    retrieved_documents: List[str] = Field(..., description="The titles or names of the retrieved documents.")
    similarity_scores: List[float] = Field(..., description="The similarity scores of the retrieved chunks.")
    context_used: str = Field(..., description="The exact context used from the local knowledge base.")

class ErrorResponse(BaseModel):
    error: str = Field(..., description="The type or title of the error.")
    details: str = Field(..., description="Detailed explanation of why the failure occurred.")

from typing import Optional
class TeamResponse(BaseModel):
    article: Optional[ArticleResponse] = Field(None, description="The generated article, if requested.")
    research: Optional[ResearchResponse] = Field(None, description="Research findings, if doing research.")
    rag: Optional[RAGResponse] = Field(None, description="RAG information, if checking local documents.")
    error: Optional[ErrorResponse] = Field(None, description="Error details, if a failure occurred.")
