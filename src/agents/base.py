"""Base agent framework"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from pydantic import BaseModel
from src.orchestration.input_builder import AgentInput
from src.security.prompt_injection import SecurityFlag
from src.models.llm import LLMProvider


class AgentResult(BaseModel):
    """Agent execution result"""
    output: Dict[str, Any]
    cost: float = 0.0
    duration: float = 0.0
    security_flags: List[SecurityFlag] = []
    metadata: Dict[str, Any] = {}


class BaseAgent(ABC):
    """Base agent class"""

    def __init__(
        self,
        name: str,
        llm_provider: LLMProvider,
        prompt_injection_filter=None,
        output_sanitizer=None,
    ):
        self.name = name
        self.llm_provider = llm_provider
        self.prompt_injection_filter = prompt_injection_filter
        self.output_sanitizer = output_sanitizer

    @abstractmethod
    async def execute(self, agent_input: AgentInput) -> AgentResult:
        """Execute agent with minimal input"""
        pass

    def _check_security(self, input_text: str) -> List[SecurityFlag]:
        """Check input for security issues (advisory)"""
        if self.prompt_injection_filter:
            return self.prompt_injection_filter.detect_injection(input_text)
        return []

    def _sanitize_output(self, output: Any) -> tuple[Any, List[SecurityFlag]]:
        """Sanitize output (advisory)"""
        if self.output_sanitizer:
            return self.output_sanitizer.sanitize(output, source=f"{self.name}_agent")
        return output, []

