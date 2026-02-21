"""HTML content sanitizer"""

import bleach
from typing import List
from .prompt_injection import SecurityFlag


class HTMLSanitizer:
    """Sanitize HTML content"""

    # Allowed tags
    ALLOWED_TAGS = [
        "p", "br", "strong", "em", "u", "h1", "h2", "h3", "h4", "h5", "h6",
        "ul", "ol", "li", "blockquote", "code", "pre", "a", "img",
        "table", "thead", "tbody", "tr", "td", "th",
    ]

    # Allowed attributes
    ALLOWED_ATTRIBUTES = {
        "a": ["href", "title"],
        "img": ["src", "alt", "title"],
        "code": ["class"],
        "pre": ["class"],
    }

    # Allowed protocols
    ALLOWED_PROTOCOLS = ["http", "https", "mailto"]

    def sanitize(self, html_content: str) -> tuple[str, List[SecurityFlag]]:
        """
        Sanitize HTML content

        Args:
            html_content: HTML content to sanitize

        Returns:
            Tuple of (sanitized_html, security_flags)
        """
        flags = []

        # Check for dangerous patterns before sanitization
        if self._has_dangerous_patterns(html_content):
            flags.append(
                SecurityFlag(
                    type="dangerous_html_pattern",
                    severity="high",
                    score=0.8,
                    pattern_matched=None,
                    recommendation="Dangerous HTML patterns detected, content sanitized",
                )
            )

        # Sanitize with bleach
        sanitized = bleach.clean(
            html_content,
            tags=self.ALLOWED_TAGS,
            attributes=self.ALLOWED_ATTRIBUTES,
            protocols=self.ALLOWED_PROTOCOLS,
            strip=True,
        )

        # Check what was removed
        removed_tags = self._get_removed_tags(html_content, sanitized)
        if removed_tags:
            flags.append(
                SecurityFlag(
                    type="html_tags_removed",
                    severity="medium",
                    score=0.5,
                    pattern_matched=", ".join(removed_tags),
                    recommendation=f"Removed potentially dangerous tags: {', '.join(removed_tags)}",
                )
            )

        return sanitized, flags

    def _has_dangerous_patterns(self, html: str) -> bool:
        """Check for dangerous HTML patterns"""
        dangerous_patterns = [
            r"<script",
            r"javascript:",
            r"onerror\s*=",
            r"onload\s*=",
            r"onclick\s*=",
            r"<iframe",
            r"<embed",
            r"<object",
            r"<form",
        ]

        import re
        for pattern in dangerous_patterns:
            if re.search(pattern, html, re.IGNORECASE):
                return True

        return False

    def _get_removed_tags(self, original: str, sanitized: str) -> List[str]:
        """Get list of tags that were removed during sanitization"""
        import re

        # Extract tags from original
        original_tags = set(re.findall(r"<(\w+)", original, re.IGNORECASE))
        sanitized_tags = set(re.findall(r"<(\w+)", sanitized, re.IGNORECASE))

        removed = original_tags - sanitized_tags
        return list(removed)

