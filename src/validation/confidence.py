"""Confidence scoring"""

from typing import Dict, Any, List, Optional
import re


class ConfidenceScorer:
    """Score confidence in outputs"""

    def score_output_quality(
        self, output: Dict[str, Any], context: Optional[Dict[str, Any]] = None
    ) -> float:
        """Score overall output quality"""
        scores = []

        # Completeness score
        completeness = self._score_completeness(output)
        scores.append(completeness)

        # Structure score
        structure = self._score_structure(output)
        scores.append(structure)

        # Content quality score
        content = self._score_content_quality(output)
        scores.append(content)

        # Average scores
        return sum(scores) / len(scores) if scores else 0.0

    def score_citation_quality(
        self, citations: List[Dict[str, Any]], sources: List[Dict[str, Any]]
    ) -> float:
        """Score citation quality"""
        if not citations:
            return 0.0

        scores = []

        # Citation coverage
        coverage = min(len(citations) / max(len(sources), 1), 1.0)
        scores.append(coverage)

        # Citation validity
        valid_citations = sum(
            1 for c in citations
            if c.get("url") and self._is_valid_url(c["url"])
        )
        validity = valid_citations / len(citations) if citations else 0.0
        scores.append(validity)

        # Citation-text alignment (basic heuristic)
        alignment = 0.8  # Assume good alignment if citations exist
        scores.append(alignment)

        return sum(scores) / len(scores)

    def score_factual_consistency(
        self, output: Dict[str, Any], sources: List[Dict[str, Any]]
    ) -> float:
        """Score factual consistency with sources"""
        if not sources:
            return 0.5  # Neutral if no sources

        # Basic heuristic: more sources = higher confidence
        source_count_score = min(len(sources) / 5.0, 1.0)

        # Check for source references in output
        output_text = str(output).lower()
        source_references = sum(
            1 for source in sources
            if source.get("url", "").lower() in output_text
            or source.get("source", "").lower() in output_text
        )
        reference_score = source_references / len(sources) if sources else 0.0

        return (source_count_score + reference_score) / 2.0

    def aggregate_confidence(self, scores: List[float]) -> float:
        """Aggregate multiple confidence scores"""
        if not scores:
            return 0.0

        # Weighted average (can be customized)
        return sum(scores) / len(scores)

    def _score_completeness(self, output: Dict[str, Any]) -> float:
        """Score completeness"""
        if not output:
            return 0.0

        # Check for empty values
        non_empty = sum(1 for v in output.values() if v)
        total = len(output)

        return non_empty / total if total > 0 else 0.0

    def _score_structure(self, output: Dict[str, Any]) -> float:
        """Score structure quality"""
        if not output:
            return 0.0

        score = 0.5  # Base score

        # Has multiple fields
        if len(output) > 1:
            score += 0.2

        # Has nested structure (indicates complexity)
        if any(isinstance(v, (dict, list)) for v in output.values()):
            score += 0.2

        # Has metadata
        if any("metadata" in k.lower() or "meta" in k.lower() for k in output.keys()):
            score += 0.1

        return min(score, 1.0)

    def _score_content_quality(self, output: Dict[str, Any]) -> float:
        """Score content quality"""
        score = 0.5  # Base score

        # Check for substantial text content
        text_content = " ".join(
            str(v) for v in output.values() if isinstance(v, str)
        )

        if len(text_content) > 100:
            score += 0.2
        if len(text_content) > 500:
            score += 0.2
        if len(text_content) > 1000:
            score += 0.1

        # Check for citations/references
        if "citation" in text_content.lower() or "reference" in text_content.lower():
            score += 0.1

        return min(score, 1.0)

    def _is_valid_url(self, url: str) -> bool:
        """Check if URL is valid"""
        from urllib.parse import urlparse
        try:
            result = urlparse(url)
            return all([result.scheme, result.netloc])
        except Exception:
            return False

