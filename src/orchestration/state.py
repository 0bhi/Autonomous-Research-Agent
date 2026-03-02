"""Lean state model - only current working state"""

from pydantic import BaseModel, ConfigDict, Field
from typing import List, Dict, Optional, Any
from datetime import datetime


class SearchResult(BaseModel):
    """Search result from web search"""
    title: str
    url: str
    snippet: str
    source: Optional[str] = None


class Document(BaseModel):
    """Document from RAG retrieval"""
    id: str
    text: str
    source: str
    url: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    score: Optional[float] = None


class Citation(BaseModel):
    """Citation in report"""
    text: str
    url: str
    source: str
    page_number: Optional[int] = None


class Evaluation(BaseModel):
    """Evaluation from critic agent"""
    overall_score: float
    completeness_score: float
    accuracy_score: float
    citation_quality_score: float
    recommendations: List[str] = Field(default_factory=list)


class ResearchState(BaseModel):
    """
    Lean state model - only current working state.
    NO state_history or execution_trace here - those are persisted externally.
    """
    query: str
    user_id: str
    subtasks: List[str] = Field(default_factory=list)
    search_results: List[SearchResult] = Field(default_factory=list)
    scraped_content: Dict[str, str] = Field(default_factory=dict)  # url -> content
    retrieved_context: List[Document] = Field(default_factory=list)
    report: Optional[str] = None
    citations: List[Citation] = Field(default_factory=list)
    evaluation: Optional[Evaluation] = None
    cost: float = 0.0
    total_tokens: int = 0
    errors: List[str] = Field(default_factory=list)
    security_flags_summary: Dict[str, int] = Field(
        default_factory=dict
    )  # type -> count (summary only)
    current_agent: Optional[str] = None
    is_complete: bool = False
    step_count: int = 0  # Workflow-controlled counter
    writer_iterations: int = 0
    re_search_attempts: int = 0
    seen_urls: List[str] = Field(default_factory=list)

    model_config = ConfigDict(
        json_encoders={datetime: lambda v: v.isoformat()},
    )

