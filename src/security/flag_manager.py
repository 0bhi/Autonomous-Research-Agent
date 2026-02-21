"""Security flag manager for deduplication and summary"""

from typing import List, Dict
from .prompt_injection import SecurityFlag


class SecurityFlagManager:
    """Manage security flags - deduplication and summarization"""

    def deduplicate_flags(self, flags: List[SecurityFlag]) -> List[SecurityFlag]:
        """
        Remove duplicate flags based on hash

        Args:
            flags: List of security flags

        Returns:
            Deduplicated list of flags
        """
        seen_hashes = set()
        deduplicated = []

        for flag in flags:
            if flag.hash not in seen_hashes:
                seen_hashes.add(flag.hash)
                deduplicated.append(flag)

        return deduplicated

    def create_summary(self, flags: List[SecurityFlag]) -> Dict[str, int]:
        """
        Create summary of flags (type -> count)

        Args:
            flags: List of security flags

        Returns:
            Dictionary mapping flag type to count
        """
        summary = {}
        for flag in flags:
            flag_type = flag.type
            summary[flag_type] = summary.get(flag_type, 0) + 1

        return summary

    def merge_summaries(
        self, summary1: Dict[str, int], summary2: Dict[str, int]
    ) -> Dict[str, int]:
        """
        Merge two flag summaries

        Args:
            summary1: First summary
            summary2: Second summary

        Returns:
            Merged summary
        """
        merged = summary1.copy()
        for flag_type, count in summary2.items():
            merged[flag_type] = merged.get(flag_type, 0) + count

        return merged

    def get_critical_flags(self, flags: List[SecurityFlag]) -> List[SecurityFlag]:
        """Get only critical severity flags"""
        return [f for f in flags if f.severity == "critical"]

    def get_high_severity_flags(self, flags: List[SecurityFlag]) -> List[SecurityFlag]:
        """Get high and critical severity flags"""
        return [f for f in flags if f.severity in ["high", "critical"]]

