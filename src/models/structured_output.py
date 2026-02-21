"""Structured output parsing utilities"""

from typing import Type, TypeVar, Optional
from pydantic import BaseModel, ValidationError
import json
import re

T = TypeVar("T", bound=BaseModel)


def parse_structured_output(
    text: str, response_model: Type[T], retry_on_error: bool = True
) -> Optional[T]:
    """
    Parse LLM output into Pydantic model

    Attempts to extract JSON from text and validate against model.
    Handles common formatting issues.
    """
    # Try to extract JSON from text
    json_match = re.search(r"\{.*\}", text, re.DOTALL)
    if json_match:
        json_str = json_match.group(0)
    else:
        json_str = text

    try:
        data = json.loads(json_str)
        return response_model(**data)
    except (json.JSONDecodeError, ValidationError) as e:
        if retry_on_error:
            # Try to fix common issues
            # Remove markdown code blocks
            json_str = re.sub(r"```json\s*", "", json_str)
            json_str = re.sub(r"```\s*", "", json_str)
            # Try again
            try:
                data = json.loads(json_str)
                return response_model(**data)
            except (json.JSONDecodeError, ValidationError):
                return None
        return None

