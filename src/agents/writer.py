"""Writer agent - report synthesis"""

from .base import BaseAgent, AgentResult
from src.orchestration.input_builder import AgentInput
from src.models.llm import LLMProvider
from pydantic import BaseModel
from typing import List, Dict, Any
import time

# Re-raise auth/forbidden so the activity fails instead of returning empty report
try:
    from openai import AuthenticationError, PermissionDeniedError
except ImportError:
    AuthenticationError = type(None)  # noqa: F811
    PermissionDeniedError = type(None)  # noqa: F811


class Citation(BaseModel):
    """Citation model"""
    text: str
    url: str
    source: str


class ReportOutput(BaseModel):
    """Writer output schema"""
    report: str
    citations: List[Citation]


class WriterAgent(BaseAgent):
    """Writer agent - synthesizes report with citations"""

    def __init__(self, llm_provider: LLMProvider, **kwargs):
        super().__init__("writer", llm_provider, **kwargs)

    async def execute(self, agent_input: AgentInput) -> AgentResult:
        """Execute writer agent"""
        start_time = time.time()

        query = agent_input.query or ""
        subtasks = agent_input.subtasks or []
        retrieved_context = agent_input.retrieved_context or []

        # Check security (advisory)
        security_flags = self._check_security(query)

        # Build context from retrieved documents
        context_text = "\n\n".join([
            f"Source: {doc.get('source', '')}\n{doc.get('text', '')}"
            for doc in retrieved_context[:10]
        ])

        # Generate report
        prompt = f"""Write a comprehensive research report based on the following query and context:

Query: {query}

Subtasks to address:
{chr(10).join(f"- {task}" for task in subtasks)}

Context from sources:
{context_text}

Requirements:
1. Write a detailed, well-structured report
2. Address all subtasks
3. Cite sources for all claims using the format: [Source: source_name]
4. Include a conclusion summarizing key findings
5. Ensure all citations reference the provided sources"""

        system_prompt = """You are a research report writer. Write comprehensive, well-cited reports based on research context."""

        try:
            # Generate structured output
            output_model = await self.llm_provider.generate_structured(
                prompt=prompt,
                response_model=ReportOutput,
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
                output=sanitized_output,
                cost=cost,
                duration=duration,
                security_flags=security_flags,
                metadata={
                    "input_tokens": int(input_tokens),
                    "output_tokens": int(output_tokens),
                    "total_tokens": int(input_tokens + output_tokens),
                },
            )
        except (AuthenticationError, PermissionDeniedError):
            # Don't hide 401/403: fail the activity so the workflow doesn't loop on empty report
            raise
        except Exception as e:
            duration = time.time() - start_time
            return AgentResult(
                output={"report": "", "citations": [], "error": str(e)},
                cost=0.0,
                duration=duration,
                security_flags=security_flags,
            )

