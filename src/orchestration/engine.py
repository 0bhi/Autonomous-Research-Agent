"""Stateless orchestration engine"""

from typing import Optional
from .state import ResearchState
from .router import AgentRouter


class OrchestrationEngine:
    """
    Stateless orchestration engine.
    Provides routing logic only - no execution loop.
    Execution loop lives in Temporal workflow.
    """

    def __init__(self):
        self.router = AgentRouter()

    def select_next_agent(self, state: ResearchState) -> Optional[str]:
        """
        Select next agent to execute

        Args:
            state: Current research state

        Returns:
            Next agent name or None if complete
        """
        return self.router.select_next_agent(state)

    def should_terminate(self, state: ResearchState) -> bool:
        """
        Check if orchestration should terminate

        Args:
            state: Current research state

        Returns:
            True if should terminate
        """
        # Check if all agents completed
        if state.is_complete:
            return True

        # Check if no next agent available
        next_agent = self.select_next_agent(state)
        if next_agent is None:
            return True

        # Check for critical errors
        if any("critical" in error.lower() for error in state.errors):
            return True

        return False

    def get_agent_dependencies(self, agent_name: str) -> list[str]:
        """Get dependencies for an agent"""
        return self.router.get_agent_dependencies(agent_name)

    def can_execute_parallel(self, agent1: str, agent2: str) -> bool:
        """Check if two agents can execute in parallel"""
        return self.router.can_execute_parallel(agent1, agent2)

