"""Retrieval quality scoring"""

from typing import List, Dict, Any
from pydantic import BaseModel
from .retrieval import Document


class RetrievalQuality(BaseModel):
    """Retrieval quality assessment"""
    confidence: float  # 0-1
    diversity: float  # 0-1
    coverage: float  # 0-1
    source_count: int
    is_sufficient: bool
    recommendations: List[str] = []


class RetrievalQualityScorer:
    """Score retrieval quality"""

    MIN_RETRIEVAL_CONFIDENCE = 0.6
    MIN_DIVERSITY = 0.5
    MIN_SOURCE_COUNT = 3

    def assess_quality(
        self, retrieved_context: List[Document], query: str
    ) -> RetrievalQuality:
        """
        Assess retrieval quality

        Args:
            retrieved_context: Retrieved documents
            query: Original query

        Returns:
            RetrievalQuality assessment
        """
        if not retrieved_context:
            return RetrievalQuality(
                confidence=0.0,
                diversity=0.0,
                coverage=0.0,
                source_count=0,
                is_sufficient=False,
                recommendations=["No documents retrieved"],
            )

        # Score confidence
        confidence = self.score_confidence(retrieved_context)

        # Score diversity
        diversity = self.check_diversity(retrieved_context)

        # Score coverage
        coverage = self.check_coverage(retrieved_context, query)

        # Source count
        source_count = len(set(doc.source for doc in retrieved_context))

        # Determine if sufficient
        is_sufficient = (
            confidence >= self.MIN_RETRIEVAL_CONFIDENCE
            and diversity >= self.MIN_DIVERSITY
            and source_count >= self.MIN_SOURCE_COUNT
        )

        # Generate recommendations
        recommendations = []
        if confidence < self.MIN_RETRIEVAL_CONFIDENCE:
            recommendations.append(
                f"Low confidence ({confidence:.2f}), consider re-searching with different queries"
            )
        if diversity < self.MIN_DIVERSITY:
            recommendations.append(
                f"Low diversity ({diversity:.2f}), retrieved documents are too similar"
            )
        if source_count < self.MIN_SOURCE_COUNT:
            recommendations.append(
                f"Low source count ({source_count}), need more diverse sources"
            )

        return RetrievalQuality(
            confidence=confidence,
            diversity=diversity,
            coverage=coverage,
            source_count=source_count,
            is_sufficient=is_sufficient,
            recommendations=recommendations,
        )

    def score_confidence(self, retrieved_context: List[Document]) -> float:
        """Score overall confidence"""
        if not retrieved_context:
            return 0.0

        # Average similarity scores
        scores = [doc.score for doc in retrieved_context if doc.score is not None]
        if not scores:
            return 0.5  # Neutral if no scores

        avg_score = sum(scores) / len(scores)

        # Weight by number of results
        count_bonus = min(len(retrieved_context) / 10.0, 0.2)

        return min(avg_score + count_bonus, 1.0)

    def check_diversity(self, retrieved_context: List[Document]) -> float:
        """Check source diversity"""
        if not retrieved_context:
            return 0.0

        sources = [doc.source for doc in retrieved_context]
        unique_sources = set(sources)

        # Diversity = unique sources / total documents
        diversity = len(unique_sources) / len(sources) if sources else 0.0

        # Bonus for having multiple unique sources
        if len(unique_sources) >= 3:
            diversity = min(diversity + 0.2, 1.0)

        return diversity

    def check_coverage(self, retrieved_context: List[Document], query: str) -> float:
        """Check query coverage"""
        if not retrieved_context:
            return 0.0

        # Check if query terms appear in retrieved documents
        query_terms = set(query.lower().split())

        covered_terms = set()
        for doc in retrieved_context:
            doc_terms = set(doc.text.lower().split())
            covered_terms.update(query_terms & doc_terms)

        coverage = len(covered_terms) / len(query_terms) if query_terms else 0.0

        return coverage

