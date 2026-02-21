"""Search agent - web search"""

from .base import BaseAgent, AgentResult
from src.orchestration.input_builder import AgentInput
from src.models.llm import LLMProvider
from src.tools.web_search import WebSearchTool
from src.orchestration.state import SearchResult
import time


class SearchAgent(BaseAgent):
    """Search agent - executes web searches"""

    def __init__(self, llm_provider: LLMProvider, **kwargs):
        super().__init__("search", llm_provider, **kwargs)
        self.search_tool = WebSearchTool()

    async def execute(self, agent_input: AgentInput) -> AgentResult:
        """Execute search agent"""
        start_time = time.time()

        query = agent_input.query or ""
        subtasks = agent_input.subtasks or []

        # Check security (advisory)
        security_flags = self._check_security(query)

        # Perform searches for query and subtasks
        all_results = []
        all_flags = security_flags.copy()

        # Search main query
        results, flags = await self.search_tool.search(query, num_results=5)
        all_results.extend(results)
        all_flags.extend(flags)

        # Search each subtask
        for subtask in subtasks[:3]:  # Limit to 3 subtasks to avoid too many searches
            results, flags = await self.search_tool.search(subtask, num_results=3)
            all_results.extend(results)
            all_flags.extend(flags)

        # Convert to SearchResult objects
        search_results = [
            SearchResult(
                title=r.get("title", ""),
                url=r.get("url", ""),
                snippet=r.get("snippet", ""),
                source=r.get("source"),
            )
            for r in all_results
        ]

        # Sanitize output
        output_dict = {
            "search_results": [r.model_dump() for r in search_results]
        }
        sanitized_output, sanitize_flags = self._sanitize_output(output_dict)
        all_flags.extend(sanitize_flags)

        duration = time.time() - start_time

        return AgentResult(
            output=sanitized_output,
            cost=0.0,  # Search tool costs handled separately
            duration=duration,
            security_flags=all_flags,
        )

