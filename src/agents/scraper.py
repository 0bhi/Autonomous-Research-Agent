"""Scraper agent - content extraction"""

from .base import BaseAgent, AgentResult
from src.orchestration.input_builder import AgentInput
from src.models.llm import LLMProvider
from src.tools.scraper import WebScraper
import time


class ScraperAgent(BaseAgent):
    """Scraper agent - extracts content from URLs"""

    def __init__(self, llm_provider: LLMProvider, **kwargs):
        super().__init__("scraper", llm_provider, **kwargs)
        self.scraper = WebScraper()

    async def execute(self, agent_input: AgentInput) -> AgentResult:
        """Execute scraper agent"""
        start_time = time.time()

        search_results = agent_input.search_results or []

        # Extract URLs
        urls = [r.get("url", "") for r in search_results if r.get("url")]
        urls = urls[:10]  # Limit to 10 URLs

        # Scrape content
        scraped_content, flags = await self.scraper.scrape_multiple(urls)

        # Sanitize output
        sanitized_output, sanitize_flags = self._sanitize_output(scraped_content)
        flags.extend(sanitize_flags)

        duration = time.time() - start_time

        return AgentResult(
            output={"scraped_content": sanitized_output},
            cost=0.0,
            duration=duration,
            security_flags=flags,
        )

