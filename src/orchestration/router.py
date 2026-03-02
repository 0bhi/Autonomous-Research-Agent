"""Agent routing logic"""

import os
from typing import Optional, List
from .state import ResearchState

CRITIC_MIN_OVERALL_SCORE = float(os.getenv("CRITIC_MIN_OVERALL_SCORE", "0.8"))
MAX_WRITER_REWRITES = int(os.getenv("MAX_WRITER_REWRITES", "1"))


class AgentRouter:
    """Route to next agent based on state"""

    # Agent execution order and dependencies
    AGENT_ORDER = ["planner", "search", "scraper", "rag", "writer", "critic"]

    # Agent dependencies (which agents must complete before this one)
    AGENT_DEPENDENCIES = {
        "planner": [],
        "search": ["planner"],
        "scraper": ["search"],
        "rag": ["scraper"],
        "writer": ["rag"],
        "critic": ["writer"],
    }

    def select_next_agent(self, state: ResearchState) -> Optional[str]:
        """
        Select next agent to execute based on state

        Args:
            state: Current research state

        Returns:
            Next agent name or None if complete
        """
        # Check if already complete
        if state.is_complete:
            return None

        # Check which agents have completed
        completed = self._get_completed_agents(state)

        # Find next agent that hasn't completed and dependencies are met
        for agent in self.AGENT_ORDER:
            if agent not in completed:
                # Check dependencies
                deps = self.AGENT_DEPENDENCIES.get(agent, [])
                if all(dep in completed for dep in deps):
                    return agent

        # All agents completed
        return None

    def _get_completed_agents(self, state: ResearchState) -> List[str]:
        """Get list of completed agents based on state"""
        completed = []

        # Planner is complete if subtasks exist
        if state.subtasks:
            completed.append("planner")

        # Search is complete if search results exist
        if state.search_results:
            completed.append("search")

        # Scraper is complete if scraped content exists
        if state.scraped_content:
            completed.append("scraper")

        # RAG is complete if retrieved context exists
        if state.retrieved_context:
            completed.append("rag")

        # Writer: not complete if no report, or if critic is unhappy and rewrite budget remains
        if state.report:
            critic_unhappy = (
                state.evaluation is not None
                and state.evaluation.overall_score < CRITIC_MIN_OVERALL_SCORE
            )
            if critic_unhappy and state.writer_iterations <= MAX_WRITER_REWRITES:
                pass
            else:
                completed.append("writer")

        # Critic: not complete if no evaluation, or if critic is unhappy and rewrite budget remains
        if state.evaluation:
            critic_unhappy = state.evaluation.overall_score < CRITIC_MIN_OVERALL_SCORE
            if critic_unhappy and state.writer_iterations <= MAX_WRITER_REWRITES:
                pass
            else:
                completed.append("critic")

        return completed

    def get_agent_dependencies(self, agent_name: str) -> List[str]:
        """Get dependencies for an agent"""
        return self.AGENT_DEPENDENCIES.get(agent_name, [])

    def can_execute_parallel(self, agent1: str, agent2: str) -> bool:
        """Check if two agents can execute in parallel"""
        deps1 = set(self.get_agent_dependencies(agent1))
        deps2 = set(self.get_agent_dependencies(agent2))

        # Can execute in parallel if neither depends on the other
        return agent1 not in deps2 and agent2 not in deps1

