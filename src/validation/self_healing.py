"""Self-healing system for output repair"""

from typing import Dict, Any, Optional, List
from .output_validator import ValidationResult
from src.models.llm import LLMProvider


class SelfHealing:
    """Auto-repair system for invalid outputs"""

    def __init__(self, llm_provider: LLMProvider):
        self.llm_provider = llm_provider

    async def repair_schema_errors(
        self, output: Dict[str, Any], errors: List[str], agent_name: str
    ) -> Dict[str, Any]:
        """Repair schema errors"""
        # Try automatic fixes first
        repaired = output.copy()

        for error in errors:
            if "Missing required field" in error:
                # Extract field name
                field = error.split(":")[-1].strip()
                # Add default value based on field name
                if "list" in field.lower() or "array" in field.lower():
                    repaired[field] = []
                elif "dict" in field.lower() or "object" in field.lower():
                    repaired[field] = {}
                else:
                    repaired[field] = ""
            elif "wrong type" in error:
                # Try to convert type
                # This is basic - in production, use more sophisticated conversion
                pass

        return repaired

    async def repair_semantic_errors(
        self, output: Dict[str, Any], errors: List[str], context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Repair semantic errors"""
        repaired = output.copy()

        for error in errors:
            if "empty" in error.lower():
                # Try to fill empty fields
                field = error.split(":")[0].split()[-1] if ":" in error else None
                if field and field in repaired:
                    # Set a placeholder
                    repaired[field] = "[Content to be filled]"

        return repaired

    async def enhance_completeness(
        self, output: Dict[str, Any], requirements: List[str]
    ) -> Dict[str, Any]:
        """Enhance completeness"""
        enhanced = output.copy()

        for requirement in requirements:
            if requirement not in enhanced or not enhanced[requirement]:
                # Add placeholder
                if "list" in requirement.lower():
                    enhanced[requirement] = []
                elif "dict" in requirement.lower():
                    enhanced[requirement] = {}
                else:
                    enhanced[requirement] = "[To be completed]"

        return enhanced

    async def re_prompt_with_feedback(
        self,
        agent_name: str,
        original_output: Dict[str, Any],
        validation_result: ValidationResult,
    ) -> Dict[str, Any]:
        """Re-prompt LLM with validation feedback"""
        feedback_prompt = f"""The previous output failed validation. Please fix the following issues:

Errors:
{chr(10).join(validation_result.schema_errors)}
{chr(10).join(validation_result.semantic_errors)}

Completeness Issues:
{chr(10).join(validation_result.completeness_issues)}

Original Output:
{original_output}

Please provide a corrected output that addresses all these issues."""

        # Use LLM to generate corrected output
        # This is a simplified version - in production, use structured output
        corrected_text = await self.llm_provider.generate(
            prompt=feedback_prompt,
            system_prompt=f"You are a {agent_name} agent. Fix the output based on validation feedback.",
            temperature=0.3,  # Lower temperature for more consistent fixes
        )

        # Try to parse as JSON/dict
        import json
        try:
            corrected = json.loads(corrected_text)
            return corrected
        except json.JSONDecodeError:
            # Fallback: return original with note
            original_output["_repair_attempted"] = True
            original_output["_repair_feedback"] = feedback_prompt
            return original_output

