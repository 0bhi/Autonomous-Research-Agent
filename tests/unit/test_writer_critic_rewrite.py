"""Tests for the writer-critic rewrite loop.

Covers:
  - writer_iterations field defaults and serialization
  - Router marks writer/critic incomplete when critic is unhappy and budget remains
  - Router marks writer/critic complete when score is good or budget exhausted
  - select_next_agent returns writer again after a bad critic evaluation
  - Loop terminates when MAX_WRITER_REWRITES is exhausted
"""

import pytest
from unittest.mock import patch

from src.orchestration.state import ResearchState, Evaluation, SearchResult, Document
from src.orchestration.router import AgentRouter, CRITIC_MIN_OVERALL_SCORE, MAX_WRITER_REWRITES


def _base_state(**overrides) -> ResearchState:
    """State with planner through rag completed so writer/critic logic is reachable."""
    defaults = dict(
        query="q",
        user_id="u",
        subtasks=["s1"],
        search_results=[SearchResult(title="t", url="http://x.com", snippet="s")],
        scraped_content={"http://x.com": "content"},
        retrieved_context=[Document(id="1", text="t", source="s")],
    )
    defaults.update(overrides)
    return ResearchState(**defaults)


def _good_eval() -> Evaluation:
    return Evaluation(
        overall_score=0.9,
        completeness_score=0.9,
        accuracy_score=0.9,
        citation_quality_score=0.9,
    )


def _bad_eval() -> Evaluation:
    return Evaluation(
        overall_score=0.5,
        completeness_score=0.5,
        accuracy_score=0.5,
        citation_quality_score=0.5,
    )


# ---------------------------------------------------------------------------
# ResearchState.writer_iterations field
# ---------------------------------------------------------------------------


class TestWriterIterationsField:

    def test_defaults_to_zero(self):
        state = ResearchState(query="q", user_id="u")
        assert state.writer_iterations == 0

    def test_round_trips_through_model_dump(self):
        state = ResearchState(query="q", user_id="u", writer_iterations=2)
        restored = ResearchState(**state.model_dump())
        assert restored.writer_iterations == 2


# ---------------------------------------------------------------------------
# _get_completed_agents: writer rules
# ---------------------------------------------------------------------------


class TestWriterCompletion:
    router = AgentRouter()

    def test_no_report_means_writer_not_completed(self):
        state = _base_state(report=None)
        completed = self.router._get_completed_agents(state)
        assert "writer" not in completed

    def test_report_exists_no_evaluation_means_writer_completed(self):
        state = _base_state(report="some report", writer_iterations=1)
        completed = self.router._get_completed_agents(state)
        assert "writer" in completed

    def test_report_good_eval_means_writer_completed(self):
        state = _base_state(report="r", evaluation=_good_eval(), writer_iterations=1)
        completed = self.router._get_completed_agents(state)
        assert "writer" in completed

    def test_report_bad_eval_budget_remaining_means_writer_not_completed(self):
        state = _base_state(
            report="r",
            evaluation=_bad_eval(),
            writer_iterations=1,
        )
        completed = self.router._get_completed_agents(state)
        assert "writer" not in completed

    def test_report_bad_eval_budget_exhausted_means_writer_completed(self):
        state = _base_state(
            report="r",
            evaluation=_bad_eval(),
            writer_iterations=MAX_WRITER_REWRITES + 1,
        )
        completed = self.router._get_completed_agents(state)
        assert "writer" in completed


# ---------------------------------------------------------------------------
# _get_completed_agents: critic rules
# ---------------------------------------------------------------------------


class TestCriticCompletion:
    router = AgentRouter()

    def test_no_evaluation_means_critic_not_completed(self):
        state = _base_state(report="r", writer_iterations=1)
        completed = self.router._get_completed_agents(state)
        assert "critic" not in completed

    def test_good_eval_means_critic_completed(self):
        state = _base_state(report="r", evaluation=_good_eval(), writer_iterations=1)
        completed = self.router._get_completed_agents(state)
        assert "critic" in completed

    def test_bad_eval_budget_remaining_means_critic_not_completed(self):
        state = _base_state(
            report="r",
            evaluation=_bad_eval(),
            writer_iterations=1,
        )
        completed = self.router._get_completed_agents(state)
        assert "critic" not in completed

    def test_bad_eval_budget_exhausted_means_critic_completed(self):
        state = _base_state(
            report="r",
            evaluation=_bad_eval(),
            writer_iterations=MAX_WRITER_REWRITES + 1,
        )
        completed = self.router._get_completed_agents(state)
        assert "critic" in completed


# ---------------------------------------------------------------------------
# select_next_agent: full routing scenarios
# ---------------------------------------------------------------------------


class TestSelectNextAgentRewrite:
    router = AgentRouter()

    def test_first_pass_selects_writer(self):
        state = _base_state()
        assert self.router.select_next_agent(state) == "writer"

    def test_after_writer_selects_critic(self):
        state = _base_state(report="r", writer_iterations=1)
        assert self.router.select_next_agent(state) == "critic"

    def test_bad_critic_triggers_writer_rerun(self):
        state = _base_state(
            report="r",
            evaluation=_bad_eval(),
            writer_iterations=1,
        )
        assert self.router.select_next_agent(state) == "writer"

    def test_good_critic_terminates(self):
        state = _base_state(
            report="r",
            evaluation=_good_eval(),
            writer_iterations=1,
        )
        assert self.router.select_next_agent(state) is None

    def test_bad_critic_budget_exhausted_terminates(self):
        state = _base_state(
            report="r",
            evaluation=_bad_eval(),
            writer_iterations=MAX_WRITER_REWRITES + 1,
        )
        assert self.router.select_next_agent(state) is None

    def test_rewrite_loop_bounded(self):
        """Simulate the full writer->critic->writer->critic loop and verify termination."""
        state = _base_state()
        iterations = 0

        while True:
            agent = self.router.select_next_agent(state)
            if agent is None:
                break
            iterations += 1
            if agent == "writer":
                state.report = "report v" + str(state.writer_iterations + 1)
                state.writer_iterations += 1
                state.evaluation = None
            elif agent == "critic":
                state.evaluation = _bad_eval()
            if iterations > 20:
                pytest.fail("Loop did not terminate within 20 iterations")

        assert state.writer_iterations == MAX_WRITER_REWRITES + 1
