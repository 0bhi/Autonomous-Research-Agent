"""Tool output sanitizer"""

import re
from typing import Any, Dict, List
from .prompt_injection import SecurityFlag


class ToolOutputSanitizer:
    """Sanitize tool outputs to prevent malicious content"""

    MAX_OUTPUT_SIZE = 1000000  # 1MB max
    MAX_STRING_LENGTH = 100000  # 100KB max per string

    def sanitize(
        self, output: Any, source: str = "unknown"
    ) -> tuple[Any, List[SecurityFlag]]:
        """
        Sanitize tool output

        Args:
            output: Tool output to sanitize
            source: Source of the output (for logging)

        Returns:
            Tuple of (sanitized_output, security_flags)
        """
        flags = []

        # Check size
        output_str = str(output)
        if len(output_str) > self.MAX_OUTPUT_SIZE:
            flags.append(
                SecurityFlag(
                    type="output_size_exceeded",
                    severity="high",
                    score=0.8,
                    pattern_matched=None,
                    recommendation=f"Output size {len(output_str)} exceeds limit {self.MAX_OUTPUT_SIZE}",
                )
            )
            output = output_str[: self.MAX_OUTPUT_SIZE]

        # Sanitize based on type
        if isinstance(output, str):
            sanitized, str_flags = self._sanitize_string(output)
            flags.extend(str_flags)
            return sanitized, flags
        elif isinstance(output, dict):
            sanitized, dict_flags = self._sanitize_dict(output)
            flags.extend(dict_flags)
            return sanitized, flags
        elif isinstance(output, list):
            sanitized, list_flags = self._sanitize_list(output)
            flags.extend(list_flags)
            return sanitized, flags
        else:
            return output, flags

    def _sanitize_string(self, text: str) -> tuple[str, List[SecurityFlag]]:
        """Sanitize string output"""
        flags = []

        # Remove control characters except newlines and tabs
        sanitized = re.sub(r"[\x00-\x08\x0B-\x0C\x0E-\x1F\x7F]", "", text)

        # Truncate if too long
        if len(sanitized) > self.MAX_STRING_LENGTH:
            flags.append(
                SecurityFlag(
                    type="string_truncated",
                    severity="low",
                    score=0.3,
                    pattern_matched=None,
                    recommendation=f"String truncated from {len(sanitized)} to {self.MAX_STRING_LENGTH}",
                )
            )
            sanitized = sanitized[: self.MAX_STRING_LENGTH]

        # Check for suspicious patterns
        if re.search(r"(?i)(<script|javascript:|onerror=|onload=)", sanitized):
            flags.append(
                SecurityFlag(
                    type="suspicious_script_pattern",
                    severity="high",
                    score=0.8,
                    pattern_matched=None,
                    recommendation="Potential script injection pattern detected",
                )
            )

        return sanitized, flags

    def _sanitize_dict(self, data: Dict[str, Any]) -> tuple[Dict[str, Any], List[SecurityFlag]]:
        """Sanitize dictionary output"""
        flags = []
        sanitized = {}

        for key, value in data.items():
            # Sanitize key
            sanitized_key = re.sub(r"[^\w\-_]", "", str(key))[:100]

            # Sanitize value
            if isinstance(value, str):
                sanitized_value, value_flags = self._sanitize_string(value)
                flags.extend(value_flags)
            elif isinstance(value, dict):
                sanitized_value, value_flags = self._sanitize_dict(value)
                flags.extend(value_flags)
            elif isinstance(value, list):
                sanitized_value, value_flags = self._sanitize_list(value)
                flags.extend(value_flags)
            else:
                sanitized_value = value

            sanitized[sanitized_key] = sanitized_value

        return sanitized, flags

    def _sanitize_list(self, data: List[Any]) -> tuple[List[Any], List[SecurityFlag]]:
        """Sanitize list output"""
        flags = []
        sanitized = []

        for item in data:
            if isinstance(item, str):
                sanitized_item, item_flags = self._sanitize_string(item)
                flags.extend(item_flags)
            elif isinstance(item, dict):
                sanitized_item, item_flags = self._sanitize_dict(item)
                flags.extend(item_flags)
            elif isinstance(item, list):
                sanitized_item, item_flags = self._sanitize_list(item)
                flags.extend(item_flags)
            else:
                sanitized_item = item

            sanitized.append(sanitized_item)

        return sanitized, flags

