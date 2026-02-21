"""Agent-specific validators"""

import logging
from typing import Dict, Any, Optional, List
from .output_validator import OutputValidator, ValidationResult

logger = logging.getLogger(__name__)


class PlannerValidator(OutputValidator):
    """Validator for planner agent - strict structure validation"""

    async def validate(
        self, output: Dict[str, Any], context: Optional[Dict[str, Any]] = None
    ) -> ValidationResult:
        """Validate planner output"""
        errors = []
        completeness_issues = []

        # Check for subtasks
        if "subtasks" not in output:
            errors.append("Missing 'subtasks' field")
        else:
            subtasks = output.get("subtasks", [])
            if not isinstance(subtasks, list):
                errors.append("'subtasks' must be a list")
            else:
                # Validate each subtask
                for i, subtask in enumerate(subtasks):
                    if not isinstance(subtask, str):
                        errors.append(f"Subtask {i} must be a string")
                    elif len(subtask.strip()) == 0:
                        errors.append(f"Subtask {i} is empty")
                    elif len(subtask) < 10:
                        completeness_issues.append(f"Subtask {i} is too short to be actionable")
                    # Check for circular dependencies (basic check)
                    if any(other in subtask for other in subtasks if other != subtask):
                        errors.append(f"Subtask {i} may have circular dependency")

        # Check minimum subtask count
        if "subtasks" in output and isinstance(output["subtasks"], list):
            if len(output["subtasks"]) < 1:
                completeness_issues.append("Need at least one subtask")

        confidence = self.score_confidence(output)

        return ValidationResult(
            is_valid=len(errors) == 0,
            confidence_score=confidence,
            schema_errors=errors,
            completeness_issues=completeness_issues,
        )


class WriterValidator(OutputValidator):
    """Validator for writer agent - citation strict validation"""

    async def validate(
        self, output: Dict[str, Any], context: Optional[Dict[str, Any]] = None
    ) -> ValidationResult:
        """Validate writer output"""
        errors = []
        completeness_issues = []
        hallucination_flags = []

        # Check for report
        if "report" not in output:
            errors.append("Missing 'report' field")
        else:
            report = output.get("report", "")
            if not isinstance(report, str):
                errors.append("'report' must be a string")
            elif len(report.strip()) < 100:
                completeness_issues.append("Report is too short")

        # Check for citations
        if "citations" not in output:
            errors.append("Missing 'citations' field")
        else:
            citations = output.get("citations", [])
            if not isinstance(citations, list):
                errors.append("'citations' must be a list")
            else:
                # Validate each citation
                for i, citation in enumerate(citations):
                    if not isinstance(citation, dict):
                        errors.append(f"Citation {i} must be a dictionary")
                    else:
                        if "url" not in citation:
                            errors.append(f"Citation {i} missing 'url'")
                        elif not self._is_valid_url(citation["url"]):
                            errors.append(f"Citation {i} has invalid URL")

                        if "text" not in citation:
                            errors.append(f"Citation {i} missing 'text'")

                        # Check citation-text alignment if report exists
                        if "report" in output and "text" in citation:
                            if citation["text"] not in output["report"]:
                                hallucination_flags.append(
                                    f"Citation {i} text does not appear in report"
                                )

        # Check that every claim has a citation (basic heuristic)
        if "report" in output and "citations" in output:
            report_text = output["report"]
            # Look for sentences that might be claims (contain facts/numbers)
            import re
            sentences = re.split(r"[.!?]+", report_text)
            claim_indicators = ["according to", "research shows", "study found", "data indicates"]
            potential_claims = [
                s for s in sentences
                if any(indicator in s.lower() for indicator in claim_indicators)
                or re.search(r"\d+", s)  # Contains numbers
            ]

            if len(potential_claims) > len(output.get("citations", [])):
                completeness_issues.append(
                    f"Report has {len(potential_claims)} potential claims but only {len(output.get('citations', []))} citations"
                )

        confidence = self.score_confidence(output)

        return ValidationResult(
            is_valid=len(errors) == 0,
            confidence_score=confidence,
            schema_errors=errors,
            completeness_issues=completeness_issues,
            hallucination_flags=hallucination_flags,
        )

    def _is_valid_url(self, url: str) -> bool:
        """Check if URL is valid"""
        from urllib.parse import urlparse
        try:
            result = urlparse(url)
            return all([result.scheme, result.netloc])
        except Exception:
            return False


class ScraperValidator(OutputValidator):
    """Validator for scraper agent - content quality strict"""

    async def validate(
        self, output: Dict[str, Any], context: Optional[Dict[str, Any]] = None
    ) -> ValidationResult:
        """Validate scraper output"""
        errors = []
        completeness_issues = []

        # Check for scraped_content
        if "scraped_content" not in output:
            errors.append("Missing 'scraped_content' field")
        else:
            content = output.get("scraped_content", {})
            if not isinstance(content, dict):
                errors.append("'scraped_content' must be a dictionary")
            else:
                # Validate each URL's content
                for url, text in content.items():
                    if not isinstance(text, str):
                        errors.append(f"Content for {url} must be a string")
                    elif len(text.strip()) == 0:
                        errors.append(f"Content for {url} is empty")
                    elif len(text) < 50:
                        completeness_issues.append(f"Content for {url} is too short (minimum 50 chars)")
                    # Check for valid HTML structure (basic)
                    if "<html" in text.lower() and "</html>" not in text.lower():
                        errors.append(f"Content for {url} has invalid HTML structure")

        confidence = self.score_confidence(output)

        return ValidationResult(
            is_valid=len(errors) == 0,
            confidence_score=confidence,
            schema_errors=errors,
            completeness_issues=completeness_issues,
        )


class RAGValidator(OutputValidator):
    """Validator for RAG agent - retrieval quality"""

    async def validate(
        self, output: Dict[str, Any], context: Optional[Dict[str, Any]] = None
    ) -> ValidationResult:
        """Validate RAG output"""
        errors = []
        completeness_issues = []

        # Check for retrieved_context
        if "retrieved_context" not in output:
            errors.append("Missing 'retrieved_context' field")
        else:
            context_list = output.get("retrieved_context", [])
            if not isinstance(context_list, list):
                errors.append("'retrieved_context' must be a list")
            else:
                # Check minimum context diversity
                if len(context_list) < 3:
                    completeness_issues.append("Need at least 3 retrieved documents for diversity")

                # Check source diversity
                sources = [doc.get("source", "") for doc in context_list if isinstance(doc, dict)]
                unique_sources = set(sources)
                if len(unique_sources) < 2 and len(context_list) > 1:
                    completeness_issues.append("Low source diversity - multiple documents from same source")

                # Validate each document
                for i, doc in enumerate(context_list):
                    if not isinstance(doc, dict):
                        errors.append(f"Document {i} must be a dictionary")
                    else:
                        if "text" not in doc:
                            errors.append(f"Document {i} missing 'text'")
                        elif len(doc.get("text", "")) < 20:
                            completeness_issues.append(f"Document {i} text is too short")

        confidence = self.score_confidence(output)

        return ValidationResult(
            is_valid=len(errors) == 0,
            confidence_score=confidence,
            schema_errors=errors,
            completeness_issues=completeness_issues,
        )


class SearchValidator(OutputValidator):
    """Validator for search agent - result quality"""

    async def validate(
        self, output: Dict[str, Any], context: Optional[Dict[str, Any]] = None
    ) -> ValidationResult:
        """Validate search output"""
        errors = []
        completeness_issues = []

        # Check for search_results
        if "search_results" not in output:
            errors.append("Missing 'search_results' field")
        else:
            results = output.get("search_results", [])
            if not isinstance(results, list):
                errors.append("'search_results' must be a list")
            else:
                # Check minimum result count
                if len(results) < 3:
                    completeness_issues.append("Need at least 3 search results")

                # Validate each result
                for i, result in enumerate(results):
                    if not isinstance(result, dict):
                        errors.append(f"Search result {i} must be a dictionary")
                    else:
                        if "url" not in result:
                            errors.append(f"Search result {i} missing 'url'")
                        if "title" not in result:
                            errors.append(f"Search result {i} missing 'title'")
                        if "snippet" not in result:
                            completeness_issues.append(f"Search result {i} missing 'snippet'")

        confidence = self.score_confidence(output)

        return ValidationResult(
            is_valid=len(errors) == 0,
            confidence_score=confidence,
            schema_errors=errors,
            completeness_issues=completeness_issues,
        )


class CriticValidator(OutputValidator):
    """Validator for critic agent - evaluation completeness"""

    async def validate(
        self, output: Dict[str, Any], context: Optional[Dict[str, Any]] = None
    ) -> ValidationResult:
        """Validate critic output"""
        errors = []
        completeness_issues = []

        # Check for evaluation
        if "evaluation" not in output:
            errors.append("Missing 'evaluation' field")
        else:
            evaluation = output.get("evaluation", {})
            if not isinstance(evaluation, dict):
                errors.append("'evaluation' must be a dictionary")
            else:
                # Check required scores
                required_scores = [
                    "overall_score",
                    "completeness_score",
                    "accuracy_score",
                    "citation_quality_score",
                ]
                for score in required_scores:
                    if score not in evaluation:
                        errors.append(f"Missing required score: {score}")
                    elif not isinstance(evaluation[score], (int, float)):
                        errors.append(f"Score {score} must be a number")
                    elif not (0 <= evaluation[score] <= 1):
                        errors.append(f"Score {score} must be between 0 and 1")

                # Check recommendations
                if "recommendations" not in evaluation:
                    completeness_issues.append("Missing 'recommendations' field")
                elif not isinstance(evaluation["recommendations"], list):
                    errors.append("'recommendations' must be a list")
                elif len(evaluation["recommendations"]) == 0:
                    completeness_issues.append("No recommendations provided")

        confidence = self.score_confidence(output)

        return ValidationResult(
            is_valid=len(errors) == 0,
            confidence_score=confidence,
            schema_errors=errors,
            completeness_issues=completeness_issues,
        )


class DefaultValidator(OutputValidator):
    """Concrete validator for unknown agents - accepts any non-empty output."""

    async def validate(
        self, output: Dict[str, Any], context: Optional[Dict[str, Any]] = None
    ) -> ValidationResult:
        """Validate output with minimal checks."""
        errors = []
        if not isinstance(output, dict):
            errors.append("Output must be a dict")
        confidence = self.score_confidence(output) if isinstance(output, dict) else 0.0
        return ValidationResult(
            is_valid=len(errors) == 0,
            confidence_score=confidence,
            schema_errors=errors,
            completeness_issues=[],
        )


def get_validator(agent_name: str) -> OutputValidator:
    """Get validator for agent"""
    validators = {
        "planner": PlannerValidator(),
        "writer": WriterValidator(),
        "scraper": ScraperValidator(),
        "rag": RAGValidator(),
        "search": SearchValidator(),
        "critic": CriticValidator(),
    }
    if agent_name not in validators:
        logger.warning(
            "Unknown agent name %r: no dedicated validator registered, using DefaultValidator",
            agent_name,
            extra={"agent_name": agent_name},
        )
    return validators.get(agent_name, DefaultValidator())

