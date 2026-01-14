"""Domain detection using keyword matching and LLM-based analysis."""

from typing import List, Optional, Tuple

from app.domain.registry import Domain, DomainRegistry
from app.llm import LLM
from app.logger import logger


class DomainDetector:
    """Detects applicable domains for a given task or context.

    Uses a hybrid approach:
    1. Keyword-based matching for fast, reliable detection
    2. LLM-based analysis for nuanced, multi-domain tasks

    Attributes:
        registry: DomainRegistry containing available domains
        llm: LLM instance for enhanced detection
        use_llm_detection: Whether to use LLM-based detection
    """

    def __init__(
        self, registry: DomainRegistry, llm: Optional[LLM] = None, use_llm_detection: bool = True
    ):
        self.registry = registry
        self.llm = llm
        self.use_llm_detection = use_llm_detection

    async def detect(
        self, task: str, available_tools: Optional[List[str]] = None
    ) -> List[Tuple[Domain, float]]:
        """Detect relevant domains for a task.

        Combines keyword matching with optional LLM analysis
        for robust domain detection.

        Args:
            task: Task description or user request
            available_tools: Optional list of available tool names

        Returns:
            List of (Domain, confidence_score) tuples, sorted by confidence
        """
        keyword_results = self.registry.find_by_keywords(task)
        tool_filtered = self.registry.calculate_relevance(task, available_tools)

        if not self.use_llm_detection or not self.llm:
            return self._merge_results(keyword_results, tool_filtered)

        llm_results = await self._llm_detect(task)

        return self._merge_results(keyword_results, tool_filtered, llm_results)

    async def detect_single(
        self, task: str, available_tools: Optional[List[str]] = None
    ) -> Optional[Tuple[Domain, float]]:
        """Detect the single most relevant domain for a task.

        Args:
            task: Task description or user request
            available_tools: Optional list of available tool names

        Returns:
            Tuple of (Domain, confidence) for best match, or None
        """
        results = await self.detect(task, available_tools)
        return results[0] if results else None

    def detect_by_tools(self, tool_names: List[str]) -> List[Domain]:
        """Detect domains based solely on available tools.

        Useful for determining which domains an agent can support.

        Args:
            tool_names: List of available tool names

        Returns:
            List of domains that can be supported by the tools
        """
        return self.registry.get_domains_for_tools(tool_names, include_optional=True)

    async def _llm_detect(self, task: str) -> List[Tuple[Domain, float]]:
        """Use LLM to detect relevant domains.

        Args:
            task: Task description to analyze

        Returns:
            List of (Domain, confidence) tuples based on LLM analysis
        """
        if not self.llm:
            return []

        domains_info = "\n".join(
            f"- {d.name}: {d.description}\n  Keywords: {', '.join(d.keywords[:5])}"
            for d in self.registry.get_all()
        )

        prompt = f"""Analyze the following task and identify which domains are most relevant.

Available domains:
{domains_info}

Task: {task}

Provide your answer as a JSON object with this format:
{{
  "domains": [
    {{"name": "DOMAIN_NAME", "confidence": 0.0-1.0}}
  ]
}}

Only include domains with confidence > 0.3. Consider multiple domains if the task spans different areas.
Return only the JSON, no other text."""

        try:
            response = await self.llm.ask(
                messages=[{"role": "user", "content": prompt}],
                system_msgs=[{"role": "system", "content": "You are a domain classification expert. Always respond with valid JSON only."}],
            )

            if not response or not response.content:
                return []

            import json

            parsed = json.loads(response.content)
            domains_data = parsed.get("domains", [])

            results = []
            for domain_data in domains_data:
                domain_name = domain_data.get("name")
                confidence = domain_data.get("confidence", 0.0)

                domain = self.registry.get(domain_name)
                if domain and confidence > 0.3:
                    results.append((domain, confidence))

            return sorted(results, key=lambda x: x[1], reverse=True)

        except Exception as e:
            logger.warning(f"LLM domain detection failed: {e}, falling back to keyword matching")
            return []

    def _merge_results(
        self,
        *result_sets: List[List[Tuple[Domain, float]]],
    ) -> List[Tuple[Domain, float]]:
        """Merge multiple detection result sets with weighted scoring.

        Args:
            *result_sets: Variable number of result lists to merge

        Returns:
            Combined and deduplicated results, sorted by confidence
        """
        if not result_sets:
            return []

        combined_scores = {}

        for result_set in result_sets:
            for domain, score in result_set:
                if domain.name not in combined_scores:
                    combined_scores[domain.name] = [score]
                else:
                    combined_scores[domain.name].append(score)

        final_results = []
        for domain_name, scores in combined_scores.items():
            domain = self.registry.get(domain_name)
            if domain:
                avg_score = sum(scores) / len(scores)
                final_results.append((domain, avg_score))

        return sorted(final_results, key=lambda x: x[1], reverse=True)

    def detect_multi_domain(
        self, task: str, threshold: float = 0.5
    ) -> List[Tuple[Domain, float]]:
        """Detect if task spans multiple domains.

        Args:
            task: Task description to analyze
            threshold: Minimum confidence threshold for multi-domain detection

        Returns:
            List of (Domain, confidence) tuples where multiple domains qualify
        """
        results = self.registry.find_by_keywords(task)

        if len(results) > 1:
            high_confidence = [
                (domain, score) for domain, score in results if score >= threshold
            ]

            return high_confidence if len(high_confidence) > 1 else [results[0]]

        return results if results else []

    def get_domain_overlap(
        self, task1: str, task2: str
    ) -> List[Tuple[Domain, float]]:
        """Find domains common to two tasks.

        Useful for task consolidation and workflow planning.

        Args:
            task1: First task description
            task2: Second task description

        Returns:
            List of (Domain, combined_score) tuples for overlapping domains
        """
        results1 = self.registry.find_by_keywords(task1)
        results2 = self.registry.find_by_keywords(task2)

        domain1_map = {domain.name: score for domain, score in results1}
        domain2_map = {domain.name: score for domain, score in results2}

        overlap = []
        for domain_name in set(domain1_map.keys()) & set(domain2_map.keys()):
            domain = self.registry.get(domain_name)
            combined_score = (domain1_map[domain_name] + domain2_map[domain_name]) / 2
            overlap.append((domain, combined_score))

        return sorted(overlap, key=lambda x: x[1], reverse=True)
