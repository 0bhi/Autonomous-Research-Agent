"""Citation validator"""

import re
from typing import List, Dict, Any
from urllib.parse import urlparse
import httpx
from .prompt_injection import SecurityFlag


class CitationValidator:
    """Validate citations in reports"""

    def validate_citations(
        self, citations: List[Dict[str, Any]], report_text: str
    ) -> tuple[List[Dict[str, Any]], List[SecurityFlag]]:
        """
        Validate citations

        Args:
            citations: List of citation dictionaries
            report_text: Report text to check citation alignment

        Returns:
            Tuple of (validated_citations, security_flags)
        """
        flags = []
        validated = []

        for citation in citations:
            citation_flags = []

            # Validate URL format
            url = citation.get("url", "")
            if not self._is_valid_url(url):
                citation_flags.append(
                    SecurityFlag(
                        type="invalid_citation_url",
                        severity="high",
                        score=0.8,
                        pattern_matched=url,
                        recommendation=f"Invalid citation URL: {url}",
                    )
                )

            # Check URL accessibility (async, but this is sync for now)
            # In production, this should be async
            if url and self._is_valid_url(url):
                if not self._is_accessible(url):
                    citation_flags.append(
                        SecurityFlag(
                            type="citation_url_inaccessible",
                            severity="medium",
                            score=0.6,
                            pattern_matched=url,
                            recommendation=f"Citation URL not accessible: {url}",
                        )
                    )

            # Validate citation-text alignment
            citation_text = citation.get("text", "")
            if citation_text and not self._is_text_aligned(citation_text, report_text):
                citation_flags.append(
                    SecurityFlag(
                        type="citation_text_misaligned",
                        severity="medium",
                        score=0.5,
                        pattern_matched=None,
                        recommendation="Citation text does not appear in report",
                    )
                )

            # Check for hallucinated citations (suspicious patterns)
            if self._is_suspicious_citation(citation):
                citation_flags.append(
                    SecurityFlag(
                        type="suspicious_citation",
                        severity="low",
                        score=0.4,
                        pattern_matched=None,
                        recommendation="Citation has suspicious characteristics",
                    )
                )

            flags.extend(citation_flags)

            # Add validation status to citation
            citation["validated"] = len(citation_flags) == 0
            citation["flags"] = [f.type for f in citation_flags]
            validated.append(citation)

        return validated, flags

    def _is_valid_url(self, url: str) -> bool:
        """Check if URL is valid"""
        try:
            result = urlparse(url)
            return all([result.scheme, result.netloc])
        except Exception:
            return False

    def _is_accessible(self, url: str, timeout: float = 5.0) -> bool:
        """Check if URL is accessible (synchronous check)"""
        try:
            response = httpx.get(url, timeout=timeout, follow_redirects=True)
            return response.status_code < 400
        except Exception:
            return False

    def _is_text_aligned(self, citation_text: str, report_text: str) -> bool:
        """Check if citation text appears in report"""
        # Normalize text for comparison
        citation_normalized = re.sub(r"\s+", " ", citation_text.lower().strip())
        report_normalized = re.sub(r"\s+", " ", report_text.lower())

        # Check if citation text or a significant portion appears in report
        if len(citation_normalized) < 10:
            return True  # Too short to validate

        # Check for substring match
        if citation_normalized in report_normalized:
            return True

        # Check for significant word overlap (at least 50% of words)
        citation_words = set(citation_normalized.split())
        report_words = set(report_normalized.split())

        if len(citation_words) == 0:
            return True

        overlap = len(citation_words & report_words) / len(citation_words)
        return overlap >= 0.5

    def _is_suspicious_citation(self, citation: Dict[str, Any]) -> bool:
        """Check for suspicious citation patterns"""
        url = citation.get("url", "").lower()
        text = citation.get("text", "").lower()

        # Check for placeholder URLs
        suspicious_patterns = [
            "example.com",
            "placeholder",
            "test.com",
            "localhost",
            "http://http://",  # Double protocol
        ]

        for pattern in suspicious_patterns:
            if pattern in url or pattern in text:
                return True

        # Check for very short or empty citations
        if len(text) < 5:
            return True

        return False

