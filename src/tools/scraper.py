"""Web scraping tools"""

import httpx
from bs4 import BeautifulSoup
from typing import Dict, List, Optional
from src.security.html_sanitizer import HTMLSanitizer
from src.security.sanitizer import ToolOutputSanitizer
from src.security.prompt_injection import SecurityFlag


class WebScraper:
    """Web scraper with HTML sanitization"""

    def __init__(self):
        self.html_sanitizer = HTMLSanitizer()
        self.output_sanitizer = ToolOutputSanitizer()
        self.timeout = 10.0

    async def scrape(
        self, url: str, max_length: int = 50000
    ) -> tuple[Dict[str, str], List[SecurityFlag]]:
        """
        Scrape content from URL

        Args:
            url: URL to scrape
            max_length: Maximum content length

        Returns:
            Tuple of (scraped_content_dict, security_flags)
        """
        flags = []

        try:
            # Fetch content
            async with httpx.AsyncClient(follow_redirects=True, timeout=self.timeout) as client:
                response = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
                response.raise_for_status()
                html_content = response.text
        except Exception as e:
            flags.append(
                SecurityFlag(
                    type="scraping_error",
                    severity="medium",
                    score=0.6,
                    pattern_matched=str(e),
                    recommendation=f"Failed to scrape {url}: {e}",
                )
            )
            return {}, flags

        # Parse HTML
        soup = BeautifulSoup(html_content, "html.parser")

        # Remove script and style elements
        for script in soup(["script", "style", "meta", "link"]):
            script.decompose()

        # Extract text
        text = soup.get_text(separator=" ", strip=True)

        # Truncate if too long
        if len(text) > max_length:
            text = text[:max_length]
            flags.append(
                SecurityFlag(
                    type="content_truncated",
                    severity="low",
                    score=0.3,
                    pattern_matched=None,
                    recommendation=f"Content truncated from {len(soup.get_text())} to {max_length} chars",
                )
            )

        # Sanitize HTML (advisory)
        sanitized_text, html_flags = self.html_sanitizer.sanitize(text)
        flags.extend(html_flags)

        # Sanitize output
        content_dict = {url: sanitized_text}
        sanitized_content, output_flags = self.output_sanitizer.sanitize(
            content_dict, source="scraped_content"
        )
        flags.extend(output_flags)

        return sanitized_content, flags

    async def scrape_multiple(
        self, urls: List[str], max_length: int = 50000
    ) -> tuple[Dict[str, str], List[SecurityFlag]]:
        """
        Scrape multiple URLs

        Args:
            urls: List of URLs to scrape
            max_length: Maximum content length per URL

        Returns:
            Tuple of (scraped_content_dict, security_flags)
        """
        all_content = {}
        all_flags = []

        for url in urls:
            content, flags = await self.scrape(url, max_length)
            all_content.update(content)
            all_flags.extend(flags)

        return all_content, all_flags

