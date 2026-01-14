"""Domain registry for managing domain metadata and tool mappings."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Domain:
    """Represents a knowledge domain with associated metadata and tools.

    Attributes:
        name: Unique identifier for the domain (e.g., "CODE_DEVELOPMENT")
        description: Human-readable description of the domain
        keywords: List of keywords that indicate this domain applies
        required_tools: Tool names that must be available for this domain
        optional_tools: Optional tool names that enhance domain capabilities
        reasoning_pattern: Strategy for reasoning in this domain
        max_steps: Default maximum steps for tasks in this domain
        system_prompt: Domain-specific system instructions
        specialties: List of specific areas of expertise within the domain
        confidence_threshold: Minimum confidence score to apply this domain
    """

    name: str
    description: str
    keywords: List[str] = field(default_factory=list)
    required_tools: List[str] = field(default_factory=list)
    optional_tools: List[str] = field(default_factory=list)
    reasoning_pattern: str = "react"
    max_steps: int = 10
    system_prompt: Optional[str] = None
    specialties: List[str] = field(default_factory=list)
    confidence_threshold: float = 0.5


class DomainRegistry:
    """Registry for managing and querying available domains.

    Provides centralized domain management with methods for:
    - Registering and updating domains
    - Querying domains by keywords, tools, or name
    - Calculating domain relevance scores
    """

    def __init__(self):
        self._domains: Dict[str, Domain] = {}

    def register(self, domain: Domain) -> None:
        """Register a domain in the registry.

        Args:
            domain: Domain instance to register

        Raises:
            ValueError: If a domain with the same name already exists
        """
        if domain.name in self._domains:
            raise ValueError(f"Domain '{domain.name}' already registered")
        self._domains[domain.name] = domain

    def register_multiple(self, *domains: Domain) -> None:
        """Register multiple domains at once.

        Args:
            *domains: Domain instances to register
        """
        for domain in domains:
            self.register(domain)

    def get(self, name: str) -> Optional[Domain]:
        """Retrieve a domain by name.

        Args:
            name: Domain name to retrieve

        Returns:
            Domain if found, None otherwise
        """
        return self._domains.get(name)

    def get_all(self) -> List[Domain]:
        """Get all registered domains.

        Returns:
            List of all domains in the registry
        """
        return list(self._domains.values())

    def find_by_keywords(self, text: str) -> List[tuple[Domain, float]]:
        """Find domains matching keywords in text with relevance scores.

        Args:
            text: Text to analyze for domain keywords

        Returns:
            List of (Domain, score) tuples, sorted by score descending
        """
        text_lower = text.lower()
        scores = []

        for domain in self._domains.values():
            score = self._calculate_keyword_score(domain, text_lower)
            if score >= domain.confidence_threshold:
                scores.append((domain, score))

        return sorted(scores, key=lambda x: x[1], reverse=True)

    def find_by_tools(self, tool_names: List[str]) -> List[Domain]:
        """Find domains that require or use the given tools.

        Args:
            tool_names: List of tool names to search for

        Returns:
            List of domains that use any of the specified tools
        """
        tool_set = set(tool_names.lower() for tool_name in tool_names)
        matching_domains = []

        for domain in self._domains.values():
            domain_tools = set(
                t.lower() for t in domain.required_tools + domain.optional_tools
            )
            if tool_set.intersection(domain_tools):
                matching_domains.append(domain)

        return matching_domains

    def get_domains_for_tools(
        self, tool_names: List[str], include_optional: bool = False
    ) -> List[Domain]:
        """Get domains that can be served by the available tools.

        Args:
            tool_names: Available tool names
            include_optional: Whether to consider optional tools as requirements

        Returns:
            List of domains that can be fully supported
        """
        tool_set = set(tool_names.lower() for tool_name in tool_names)
        supported_domains = []

        for domain in self._domains.values():
            required_set = set(t.lower() for t in domain.required_tools)

            if include_optional:
                required_set.update(t.lower() for t in domain.optional_tools)

            if required_set.issubset(tool_set):
                supported_domains.append(domain)

        return supported_domains

    def calculate_relevance(
        self, text: str, tool_names: Optional[List[str]] = None
    ) -> List[tuple[Domain, float]]:
        """Calculate comprehensive relevance scores for all domains.

        Combines keyword matching and tool availability for better
        domain selection.

        Args:
            text: Task description to analyze
            tool_names: Available tools (optional, affects score)

        Returns:
            List of (Domain, score) tuples, sorted by score descending
        """
        text_lower = text.lower()
        scores = {}

        for domain in self._domains.values():
            keyword_score = self._calculate_keyword_score(domain, text_lower)
            tool_score = 0.0

            if tool_names:
                tool_score = self._calculate_tool_score(domain, tool_names)

            combined_score = (keyword_score * 0.7) + (tool_score * 0.3)

            if combined_score >= domain.confidence_threshold:
                scores[domain.name] = (domain, combined_score)

        return sorted(scores.values(), key=lambda x: x[1], reverse=True)

    def _calculate_keyword_score(self, domain: Domain, text: str) -> float:
        """Calculate keyword matching score for a domain.

        Args:
            domain: Domain to score
            text: Lowercase text to analyze

        Returns:
            Score between 0.0 and 1.0
        """
        if not domain.keywords:
            return 0.0

        matches = sum(1 for keyword in domain.keywords if keyword in text)
        return min(matches / len(domain.keywords), 1.0)

    def _calculate_tool_score(self, domain: Domain, tool_names: List[str]) -> float:
        """Calculate tool availability score for a domain.

        Args:
            domain: Domain to score
            tool_names: Available tool names

        Returns:
            Score between 0.0 and 1.0
        """
        if not domain.required_tools:
            return 0.0

        tool_set = set(tool_names.lower() for tool_name in tool_names)
        required_set = set(t.lower() for t in domain.required_tools)

        available_count = sum(1 for tool in required_set if tool in tool_set)
        return available_count / len(required_set)

    def __len__(self) -> int:
        """Return number of registered domains."""
        return len(self._domains)

    def __contains__(self, name: str) -> bool:
        """Check if domain is registered by name."""
        return name in self._domains
