"""Base output validator"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from pydantic import BaseModel


class ValidationResult(BaseModel):
    """Validation result"""
    is_valid: bool
    confidence_score: float  # 0-1
    schema_errors: List[str] = []
    semantic_errors: List[str] = []
    completeness_issues: List[str] = []
    hallucination_flags: List[str] = []
    recommendations: List[str] = []


class OutputValidator(ABC):
    """Base class for output validators"""

    @abstractmethod
    async def validate(
        self, output: Dict[str, Any], context: Optional[Dict[str, Any]] = None
    ) -> ValidationResult:
        """Validate output"""
        pass

    def validate_schema(
        self, output: Dict[str, Any], expected_schema: Dict[str, Any]
    ) -> List[str]:
        """Validate schema - basic implementation"""
        errors = []
        for key, expected_type in expected_schema.items():
            if key not in output:
                errors.append(f"Missing required field: {key}")
            elif not isinstance(output[key], expected_type):
                errors.append(
                    f"Field {key} has wrong type: expected {expected_type}, got {type(output[key])}"
                )
        return errors

    def validate_semantics(
        self, output: Dict[str, Any], context: Optional[Dict[str, Any]] = None
    ) -> List[str]:
        """Validate semantics - basic implementation"""
        errors = []
        # Basic semantic checks
        for key, value in output.items():
            if isinstance(value, str) and len(value.strip()) == 0:
                errors.append(f"Field {key} is empty")
        return errors

    def check_completeness(
        self, output: Dict[str, Any], requirements: List[str]
    ) -> List[str]:
        """Check completeness"""
        issues = []
        for requirement in requirements:
            if requirement not in output or not output[requirement]:
                issues.append(f"Missing or empty: {requirement}")
        return issues

    def detect_hallucinations(
        self, output: Dict[str, Any], sources: List[Dict[str, Any]]
    ) -> List[str]:
        """Detect hallucinations - basic implementation"""
        flags = []
        # Basic check: if output contains claims but no sources
        if "claims" in output and not sources:
            flags.append("Output contains claims but no sources provided")
        return flags

    def score_confidence(self, output: Dict[str, Any]) -> float:
        """Score confidence - basic implementation"""
        # Basic heuristic: more complete = higher confidence
        if not output:
            return 0.0

        # Check for key indicators of quality
        score = 0.5  # Base score

        # Has content
        if any(v for v in output.values() if isinstance(v, str) and len(v) > 10):
            score += 0.2

        # Has structure
        if len(output) > 1:
            score += 0.2

        # Has metadata
        if any("source" in str(v).lower() or "citation" in str(v).lower() for v in output.values()):
            score += 0.1

        return min(score, 1.0)

