"""Tests for the re-search recovery loop.

Covers:
  - ResearchState has re_search_attempts and seen_urls fields
  - re_search_activity filters out seen URLs
  - Router re-selects scraper/rag when scraped_content and retrieved_context
    are cleared after a re-search trigger
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.orchestration.state import ResearchState, SearchResult, Document
from src.orchestration.router import AgentRouter


# ---------------------------------------------------------------------------
# ResearchState new fields
# ---------------------------------------------------------------------------


class TestResearchStateReSearchFields:

    def test_defaults(self):
        state = ResearchState(query="q", user_id="u")
        assert state.re_search_attempts == 0
        assert state.seen_urls == []

    def test_seen_urls_serialization(self):
        state = ResearchState(
            query="q", user_id="u",
            seen_urls=["http://a.com", "http://b.com"],
            re_search_attempts=1,
        )
        data = state.model_dump()
        assert data["seen_urls"] == ["http://a.com", "http://b.com"]
        assert data["re_search_attempts"] == 1

        restored = ResearchState(**data)
        assert restored.seen_urls == ["http://a.com", "http://b.com"]
        assert restored.re_search_attempts == 1


# ---------------------------------------------------------------------------
# re_search_activity URL filtering
# ---------------------------------------------------------------------------


class TestReSearchActivityFiltering:

    @pytest.fixture()
    def mock_search_tool(self):
        tool = AsyncMock()
        tool.search = AsyncMock(return_value=([], []))
        return tool

    async def test_filters_seen_urls(self, mock_search_tool):
        """Results with URLs in seen_urls must be excluded."""
        mock_search_tool.search = AsyncMock(return_value=([
            {"title": "Old", "url": "http://old.com", "snippet": "s"},
            {"title": "New", "url": "http://new.com", "snippet": "s"},
        ], []))

        with patch("src.workflows.activities.WebSearchTool", return_value=mock_search_tool):
            from src.workflows.activities import re_search_activity

            result = await re_search_activity(
                "test query", ["subtask1"], ["http://old.com"],
            )

        urls = [r["url"] for r in result]
        assert "http://old.com" not in urls
        assert "http://new.com" in urls

    async def test_deduplicates_within_batch(self, mock_search_tool):
        """Duplicate URLs across queries must appear only once."""
        mock_search_tool.search = AsyncMock(return_value=([
            {"title": "A", "url": "http://dup.com", "snippet": "s"},
        ], []))

        with patch("src.workflows.activities.WebSearchTool", return_value=mock_search_tool):
            from src.workflows.activities import re_search_activity

            result = await re_search_activity(
                "test query", ["subtask1"], [],
            )

        urls = [r["url"] for r in result]
        assert urls.count("http://dup.com") == 1

    async def test_returns_empty_when_all_seen(self, mock_search_tool):
        mock_search_tool.search = AsyncMock(return_value=([
            {"title": "Old", "url": "http://only.com", "snippet": "s"},
        ], []))

        with patch("src.workflows.activities.WebSearchTool", return_value=mock_search_tool):
            from src.workflows.activities import re_search_activity

            result = await re_search_activity(
                "test query", [], ["http://only.com"],
            )

        assert result == []


# ---------------------------------------------------------------------------
# Router re-selects scraper/rag after state reset
# ---------------------------------------------------------------------------


class TestRouterReSelectsAfterReset:
    """After clearing scraped_content and retrieved_context the router
    must re-select scraper (then rag) even though planner and search
    are still marked as completed."""

    def test_scraper_selected_after_reset(self):
        state = ResearchState(
            query="q", user_id="u",
            subtasks=["s1"],
            search_results=[SearchResult(title="t", url="http://x.com", snippet="s")],
            scraped_content={},
            retrieved_context=[],
        )
        router = AgentRouter()
        assert router.select_next_agent(state) == "scraper"

    def test_rag_selected_after_scraper_completes(self):
        state = ResearchState(
            query="q", user_id="u",
            subtasks=["s1"],
            search_results=[SearchResult(title="t", url="http://x.com", snippet="s")],
            scraped_content={"http://x.com": "content"},
            retrieved_context=[],
        )
        router = AgentRouter()
        assert router.select_next_agent(state) == "rag"

    def test_full_reset_sequence(self):
        """Simulate a state that had all agents done, then scraped_content
        and retrieved_context are cleared (re-search). Router should pick
        scraper again."""
        state = ResearchState(
            query="q", user_id="u",
            subtasks=["s1"],
            search_results=[SearchResult(title="t", url="http://new.com", snippet="s")],
            scraped_content={},
            retrieved_context=[],
            report="old report",
            re_search_attempts=1,
            seen_urls=["http://old.com"],
        )
        router = AgentRouter()
        next_agent = router.select_next_agent(state)
        assert next_agent == "scraper"
