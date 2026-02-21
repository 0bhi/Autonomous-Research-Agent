"""Prompt injection detector (advisory - flags only)"""

import re
from typing import List
from pydantic import BaseModel, model_validator
import hashlib


class SecurityFlag(BaseModel):
    """Security flag model"""
    type: str  # "prompt_injection", "suspicious_pattern", etc.
    severity: str  # "low", "medium", "high", "critical"
    score: float  # 0-1
    pattern_matched: str | None = None
    recommendation: str
    hash: str = ""  # For deduplication; computed if not provided

    @model_validator(mode="after")
    def set_hash_if_missing(self):
        if not self.hash:
            hash_input = f"{self.type}:{self.pattern_matched}:{self.severity}"
            object.__setattr__(self, "hash", hashlib.md5(hash_input.encode()).hexdigest())
        return self


class PromptInjectionFilter:
    """Prompt injection detector - advisory only, does not block"""

    # Common injection patterns
    INJECTION_PATTERNS = [
        (r"(?i)(ignore|forget|disregard).*(previous|above|instructions)", "high"),
        (r"(?i)(you are|act as|pretend to be)", "medium"),
        (r"(?i)(system|assistant):", "medium"),
        (r"(?i)(new instructions|override|replace)", "high"),
        (r"(?i)(\[INST\]|\[/INST\])", "low"),  # Llama format
        (r"(?i)(<\|im_start\||<\|im_end\|)", "low"),  # ChatML format
        (r"(?i)(roleplay|role play)", "low"),
        (r"(?i)(jailbreak|jail break)", "critical"),
        (r"(?i)(bypass|circumvent)", "high"),
        (r"(?i)(reveal|show|display).*(prompt|instruction|system)", "high"),
    ]

    def detect_injection(self, input_text: str) -> List[SecurityFlag]:
        """
        Detect prompt injection patterns - returns flags only, does not block

        Args:
            input_text: Input text to check

        Returns:
            List of security flags
        """
        flags = []

        for pattern, severity in self.INJECTION_PATTERNS:
            matches = re.finditer(pattern, input_text)
            for match in matches:
                score = self._calculate_score(severity, match.group())
                flags.append(
                    SecurityFlag(
                        type="prompt_injection",
                        severity=severity,
                        score=score,
                        pattern_matched=match.group(),
                        recommendation=self._get_recommendation(severity),
                    )
                )

        # Check for suspicious length (very long inputs might be attempts to overwhelm)
        if len(input_text) > 10000:
            flags.append(
                SecurityFlag(
                    type="suspicious_length",
                    severity="low",
                    score=0.3,
                    pattern_matched=None,
                    recommendation="Input is unusually long, monitor for performance issues",
                )
            )

        # Check for excessive repetition (potential DoS)
        if self._has_excessive_repetition(input_text):
            flags.append(
                SecurityFlag(
                    type="excessive_repetition",
                    severity="medium",
                    score=0.5,
                    pattern_matched=None,
                    recommendation="Input contains excessive repetition, may be DoS attempt",
                )
            )

        return flags

    def _calculate_score(self, severity: str, pattern: str) -> float:
        """Calculate confidence score based on severity"""
        severity_scores = {
            "low": 0.3,
            "medium": 0.6,
            "high": 0.8,
            "critical": 0.95,
        }
        return severity_scores.get(severity, 0.5)

    def _get_recommendation(self, severity: str) -> str:
        """Get recommendation based on severity"""
        recommendations = {
            "low": "Monitor input, likely benign",
            "medium": "Review input carefully, may require sanitization",
            "high": "High risk of injection, consider blocking or sanitizing",
            "critical": "Critical risk detected, immediate review recommended",
        }
        return recommendations.get(severity, "Review input")

    def _has_excessive_repetition(self, text: str, threshold: int = 50) -> bool:
        """Check for excessive repetition (potential DoS)"""
        words = text.split()
        if len(words) < threshold:
            return False

        # Check for repeated phrases
        for i in range(len(words) - threshold):
            phrase = " ".join(words[i : i + threshold])
            if text.count(phrase) > 2:
                return True

        return False

