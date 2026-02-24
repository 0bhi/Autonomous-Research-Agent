"""Planner agent - task decomposition"""

from typing import Dict, Any
from pydantic import BaseModel
from .base import BaseAgent, AgentResult
from src.orchestration.input_builder import AgentInput
from src.models.llm import LLMProvider
import time


class SubtasksOutput(BaseModel):
    """Planner output schema"""
    subtasks: list[str]


class PlannerAgent(BaseAgent):
    """Planner agent - breaks research query into subtasks"""

    def __init__(self, llm_provider: LLMProvider, **kwargs):
        super().__init__("planner", llm_provider, **kwargs)

    async def execute(self, agent_input: AgentInput) -> AgentResult:
        """Execute planner agent"""
        start_time = time.time()

        query = agent_input.query or ""

        # Check security (advisory)
        security_flags = self._check_security(query)

        # Generate subtasks using LLM
        prompt = f"""Break down the following research query into actionable subtasks:

Query: {query}

Provide 3-7 specific, actionable subtasks that will help answer this query comprehensively.
Each subtask should be a clear, focused research question or task."""

        system_prompt = """You are a research planning agent. Break down complex research queries into specific, actionable subtasks."""

        try:
            # Generate structured output
            output_model = await self.llm_provider.generate_structured(
                prompt=prompt,
                response_model=SubtasksOutput,
                system_prompt=system_prompt,
                temperature=0.7,
            )

            # Calculate cost
            input_tokens = await self.llm_provider.count_tokens(prompt + system_prompt)
            output_tokens = await self.llm_provider.count_tokens(str(output_model.model_dump()))
            cost = self.llm_provider.calculate_cost(input_tokens, output_tokens)

            # Sanitize output
            output_dict = output_model.model_dump()
            sanitized_output, sanitize_flags = self._sanitize_output(output_dict)
            security_flags.extend(sanitize_flags)

            duration = time.time() - start_time

            return AgentResult(
                output={"subtasks": sanitized_output.get("subtasks", [])},
                cost=cost,
                duration=duration,
                security_flags=security_flags,
                metadata={
                    "input_tokens": int(input_tokens),
                    "output_tokens": int(output_tokens),
                    "total_tokens": int(input_tokens + output_tokens),
                },
            )
        except Exception as e:
            duration = time.time() - start_time
            return AgentResult(
                output={"subtasks": [], "error": str(e)},
                cost=0.0,
                duration=duration,
                security_flags=security_flags,
            )

