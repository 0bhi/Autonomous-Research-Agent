"""Build minimal agent inputs"""

from typing import Dict, Any, Optional
from .state import ResearchState
from pydantic import BaseModel


class AgentInput(BaseModel):
    """Minimal agent input - only required fields"""
    agent_name: str
    job_id: Optional[str] = None
    query: Optional[str] = None
    subtasks: Optional[list[str]] = None
    search_results: Optional[list[Dict[str, Any]]] = None
    scraped_content: Optional[Dict[str, str]] = None
    retrieved_context: Optional[list[Dict[str, Any]]] = None
    report: Optional[str] = None
    citations: Optional[list[Dict[str, Any]]] = None


class AgentInputBuilder:
    """Build minimal inputs for agents"""

    def build_agent_input(
        self, state: ResearchState, agent_name: str, job_id: Optional[str] = None
    ) -> AgentInput:
        """
        Build minimal input for agent - only extract required fields

        Args:
            state: Current research state
            agent_name: Name of agent
            job_id: Optional job identifier for Qdrant isolation

        Returns:
            Minimal agent input
        """
        input_data = {"agent_name": agent_name}
        if job_id is not None:
            input_data["job_id"] = job_id

        # Extract only fields needed by this agent
        if agent_name == "planner":
            input_data["query"] = state.query

        elif agent_name == "search":
            input_data["query"] = state.query
            input_data["subtasks"] = state.subtasks

        elif agent_name == "scraper":
            # Only pass URLs to scrape
            input_data["search_results"] = [
                {"url": r.url, "title": r.title, "snippet": r.snippet}
                for r in state.search_results
            ]

        elif agent_name == "rag":
            # Only pass scraped content for retrieval
            input_data["scraped_content"] = state.scraped_content
            input_data["query"] = state.query

        elif agent_name == "writer":
            input_data["query"] = state.query
            input_data["subtasks"] = state.subtasks
            input_data["retrieved_context"] = [
                {
                    "id": doc.id,
                    "text": doc.text,
                    "source": doc.source,
                    "url": doc.url,
                }
                for doc in state.retrieved_context
            ]

        elif agent_name == "critic":
            input_data["report"] = state.report
            input_data["citations"] = [
                {"text": c.text, "url": c.url, "source": c.source}
                for c in state.citations
            ]

        return AgentInput(**input_data)

