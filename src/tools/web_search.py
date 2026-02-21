"""Web search tools"""

import os
import httpx
from typing import List, Dict, Any, Optional
from src.security.prompt_injection import SecurityFlag
from src.security.sanitizer import ToolOutputSanitizer


class WebSearchTool:
    """Web search tool using SerpAPI or Tavily"""

    def __init__(self):
        self.serpapi_key = os.getenv("SERPAPI_KEY")
        self.tavily_key = os.getenv("TAVILY_API_KEY")
        self.sanitizer = ToolOutputSanitizer()

        # Use Tavily if available, otherwise SerpAPI
        self.provider = "tavily" if self.tavily_key else "serpapi" if self.serpapi_key else None
        # Don't raise error on init - will raise when search is called

    async def search(
        self, query: str, num_results: int = 10
    ) -> tuple[List[Dict[str, Any]], List[SecurityFlag]]:
        """
        Search the web

        Args:
            query: Search query
            num_results: Number of results to return

        Returns:
            Tuple of (search_results, security_flags)
        """
        if not self.provider:
            raise ValueError("Either SERPAPI_KEY or TAVILY_API_KEY must be set to use web search")
        flags = []

        # Sanitize query (advisory)
        sanitized_query, query_flags = self.sanitizer.sanitize(query, source="search_query")
        flags.extend(query_flags)

        # Perform search
        if self.provider == "tavily":
            results, search_flags = await self._search_tavily(sanitized_query, num_results)
        else:
            results, search_flags = await self._search_serpapi(sanitized_query, num_results)

        flags.extend(search_flags)

        # Sanitize results
        sanitized_results = []
        for result in results:
            sanitized_result, result_flags = self.sanitizer.sanitize(result, source="search_result")
            flags.extend(result_flags)
            sanitized_results.append(sanitized_result)

        return sanitized_results, flags

    async def _search_tavily(
        self, query: str, num_results: int
    ) -> tuple[List[Dict[str, Any]], List[SecurityFlag]]:
        """Search using Tavily API"""
        flags = []

        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": self.tavily_key,
                        "query": query,
                        "search_depth": "basic",
                        "num_results": num_results,
                    },
                    timeout=10.0,
                )
                response.raise_for_status()
                data = response.json()

                results = []
                for item in data.get("results", []):
                    results.append({
                        "title": item.get("title", ""),
                        "url": item.get("url", ""),
                        "snippet": item.get("content", ""),
                        "source": "tavily",
                    })

                return results, flags
        except Exception as e:
            flags.append(
                SecurityFlag(
                    type="search_api_error",
                    severity="medium",
                    score=0.6,
                    pattern_matched=str(e),
                    recommendation=f"Search API error: {e}",
                )
            )
            return [], flags

    async def _search_serpapi(
        self, query: str, num_results: int
    ) -> tuple[List[Dict[str, Any]], List[SecurityFlag]]:
        """Search using SerpAPI"""
        flags = []

        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    "https://serpapi.com/search",
                    params={
                        "api_key": self.serpapi_key,
                        "q": query,
                        "num": num_results,
                    },
                    timeout=10.0,
                )
                response.raise_for_status()
                data = response.json()

                results = []
                for item in data.get("organic_results", []):
                    results.append({
                        "title": item.get("title", ""),
                        "url": item.get("link", ""),
                        "snippet": item.get("snippet", ""),
                        "source": "serpapi",
                    })

                return results, flags
        except Exception as e:
            flags.append(
                SecurityFlag(
                    type="search_api_error",
                    severity="medium",
                    score=0.6,
                    pattern_matched=str(e),
                    recommendation=f"Search API error: {e}",
                )
            )
            return [], flags

