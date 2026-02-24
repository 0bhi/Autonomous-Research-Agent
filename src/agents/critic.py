"""Critic agent - quality evaluation"""

from .base import BaseAgent, AgentResult
from src.orchestration.input_builder import AgentInput
from src.models.llm import LLMProvider
from pydantic import BaseModel
from typing import List
import time


class Evaluation(BaseModel):
    """Evaluation model"""
    overall_score: float
    completeness_score: float
    accuracy_score: float
    citation_quality_score: float
    recommendations: List[str] = []


class CriticAgent(BaseAgent):
    """Critic agent - evaluates report quality"""

    def __init__(self, llm_provider: LLMProvider, **kwargs):
        super().__init__("critic", llm_provider, **kwargs)

    async def execute(self, agent_input: AgentInput) -> AgentResult:
        """Execute critic agent"""
        start_time = time.time()

        report = agent_input.report or ""
        citations = agent_input.citations or []

        # Check security (advisory)
        security_flags = self._check_security(report)

        # Evaluate report
        prompt = f"""Evaluate the following research report:

Report:
{report}

Citations:
{chr(10).join(f"- {c.get('text', '')} ({c.get('url', '')})" for c in citations)}

Provide scores (0-1) for:
1. Overall quality
2. Completeness (addresses all aspects)
3. Accuracy (factual correctness)
4. Citation quality (proper citations)

Also provide specific recommendations for improvement."""

        system_prompt = """You are a research report critic. Evaluate reports objectively and provide constructive feedback."""

        try:
            # Generate structured output
            output_model = await self.llm_provider.generate_structured(
                prompt=prompt,
                response_model=Evaluation,
                system_prompt=system_prompt,
                temperature=0.3,  # Lower temperature for evaluation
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
                output={"evaluation": sanitized_output},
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
                output={"evaluation": None, "error": str(e)},
                cost=0.0,
                duration=duration,
                security_flags=security_flags,
            )

