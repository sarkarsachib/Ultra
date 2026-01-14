"""Intelligent tool selection based on domain and context."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from app.domain.registry import Domain
from app.logger import logger
from app.tool import ToolCollection


@dataclass
class ToolSelection:
    """Result of tool selection process.

    Attributes:
        tool_name: Name of selected tool
        confidence: Confidence in this selection (0.0-1.0)
        reasoning: Why this tool was selected
        alternatives: Alternative tools that could work
        domain_alignment: How well this tool aligns with domain
        complexity_match: Match between task and tool complexity
    """

    tool_name: str
    confidence: float
    reasoning: str
    alternatives: List[str] = field(default_factory=list)
    domain_alignment: float = 0.5
    complexity_match: float = 0.5


@dataclass
class ToolRanking:
    """Ranked list of tools for a task.

    Attributes:
        rankings: List of ToolSelection objects
        task: Task description
        primary_domain: Primary domain for the task
    """

    rankings: List[ToolSelection]
    task: str
    primary_domain: Optional[Domain] = None


class DynamicSelector:
    """Selects tools intelligently based on domain and context.

    The selector considers:
    - Domain requirements and preferences
    - Tool capabilities and metadata
    - Task complexity and nature
    - Past performance metrics
    - Available permissions and constraints

    Attributes:
        tools: ToolCollection to select from
        verbose: Whether to log detailed selection process
        tool_performance: Historical performance metrics
    """

    def __init__(self, tools: ToolCollection, verbose: bool = False):
        self.tools = tools
        self.verbose = verbose
        self.tool_performance: Dict[str, Dict[str, float]] = {}

        self._build_tool_index()

    def _build_tool_index(self) -> None:
        """Build an index mapping tools to their metadata.

        Extracts metadata from tool instances for fast lookup.
        """
        self.tool_metadata: Dict[str, Dict[str, Any]] = {}

        for tool in self.tools:
            metadata = {
                "domains": [],
                "complexity": 3,
                "success_metrics": [],
                "required_permissions": [],
                "name": tool.name,
                "description": tool.description,
            }

            if hasattr(tool, "domains"):
                metadata["domains"] = tool.domains or []
            if hasattr(tool, "complexity_level"):
                metadata["complexity"] = tool.complexity_level or 3
            if hasattr(tool, "success_metrics"):
                metadata["success_metrics"] = tool.success_metrics or []
            if hasattr(tool, "required_permissions"):
                metadata["required_permissions"] = (
                    tool.required_permissions or []
                )

            self.tool_metadata[tool.name.lower()] = metadata

    async def select(
        self,
        task: str,
        domain: Optional[Domain] = None,
        available_permissions: Optional[List[str]] = None,
        complexity_estimate: int = 3,
    ) -> ToolSelection:
        """Select the best tool for a task.

        Args:
            task: Task description
            domain: Optional domain to guide selection
            available_permissions: Optional permissions available
            complexity_estimate: Estimated task complexity (1-5)

        Returns:
            ToolSelection with best match and alternatives
        """
        logger.info(f"Selecting tool for task: {task}")

        candidate_tools = self._get_candidates(
            domain, available_permissions
        )

        if not candidate_tools:
            logger.warning("No candidate tools found")
            return self._create_fallback_selection(task)

        scored_tools = self._score_tools(
            task, candidate_tools, domain, complexity_estimate
        )

        if not scored_tools:
            return self._create_fallback_selection(task)

        sorted_tools = sorted(
            scored_tools, key=lambda x: x.confidence, reverse=True
        )

        best = sorted_tools[0]

        if self.verbose:
            logger.info(
                f"Selected tool: {best.tool_name} "
                f"(confidence: {best.confidence:.2f})"
            )

        return best

    async def select_multiple(
        self,
        task: str,
        num_tools: int = 3,
        domain: Optional[Domain] = None,
    ) -> ToolRanking:
        """Select multiple tools for a task.

        Args:
            task: Task description
            num_tools: Number of tools to return
            domain: Optional domain to guide selection

        Returns:
            ToolRanking with multiple selections
        """
        logger.info(f"Selecting {num_tools} tools for task: {task}")

        candidate_tools = list(self.tools.tool_map.keys())

        if not candidate_tools:
            return ToolRanking(
                rankings=[], task=task, primary_domain=domain
            )

        scored_tools = self._score_tools(
            task, candidate_tools, domain, complexity_estimate=3
        )

        sorted_tools = sorted(
            scored_tools, key=lambda x: x.confidence, reverse=True
        )[:num_tools]

        for i, selection in enumerate(sorted_tools):
            selection.alternatives = [
                s.tool_name
                for s in sorted_tools[:num_tools]
                if s.tool_name != selection.tool_name
            ]

        if self.verbose:
            logger.info(
                f"Top {num_tools} tools: "
                f"{[t.tool_name for t in sorted_tools[:num_tools]]}"
            )

        return ToolRanking(
            rankings=sorted_tools[:num_tools],
            task=task,
            primary_domain=domain,
        )

    def _get_candidates(
        self, domain: Optional[Domain], permissions: Optional[List[str]]
    ) -> List[str]:
        """Get candidate tools based on domain and permissions.

        Args:
            domain: Optional domain to filter by
            permissions: Optional permissions to check

        Returns:
            List of tool names that are candidates
        """
        candidates = list(self.tools.tool_map.keys())

        if domain and domain.required_tools:
            required_set = set(t.lower() for t in domain.required_tools)
            domain_candidates = []

            for tool_name in candidates:
                metadata = self.tool_metadata.get(tool_name.lower(), {})
                tool_domains = set(
                    d.lower() for d in metadata.get("domains", [])
                )

                if required_set.intersection(tool_domains):
                    domain_candidates.append(tool_name)

            if domain_candidates:
                candidates = domain_candidates

        if permissions:
            filtered = []

            for tool_name in candidates:
                metadata = self.tool_metadata.get(tool_name.lower(), {})
                required = metadata.get("required_permissions", [])

                if all(perm.lower() in permissions for perm in required):
                    filtered.append(tool_name)

            candidates = filtered or candidates

        return candidates

    def _score_tools(
        self,
        task: str,
        tool_names: List[str],
        domain: Optional[Domain],
        complexity_estimate: int,
    ) -> List[ToolSelection]:
        """Score tools based on multiple factors.

        Args:
            task: Task description (lowercase)
            tool_names: Tools to score
            domain: Optional domain for context
            complexity_estimate: Estimated task complexity

        Returns:
            List of ToolSelection objects with scores
        """
        task_lower = task.lower()
        selections = []

        for tool_name in tool_names:
            metadata = self.tool_metadata.get(tool_name.lower(), {})
            scores = {}

            scores["name_match"] = self._score_name_match(
                task_lower, tool_name, metadata
            )
            scores["domain_alignment"] = self._score_domain_alignment(
                domain, metadata.get("domains", [])
            )
            scores["complexity_match"] = self._score_complexity_match(
                complexity_estimate, metadata.get("complexity", 3)
            )
            scores["performance"] = self._score_performance(tool_name)

            weights = {
                "name_match": 0.3,
                "domain_alignment": 0.35,
                "complexity_match": 0.2,
                "performance": 0.15,
            }

            total_score = sum(
                scores[key] * weights[key] for key in scores
            )

            reasoning_parts = [
                f"Name relevance: {scores['name_match']:.2f}",
                f"Domain alignment: {scores['domain_alignment']:.2f}",
                f"Complexity match: {scores['complexity_match']:.2f}",
                f"Performance: {scores['performance']:.2f}",
            ]

            selections.append(
                ToolSelection(
                    tool_name=tool_name,
                    confidence=total_score,
                    reasoning=" | ".join(reasoning_parts),
                    domain_alignment=scores["domain_alignment"],
                    complexity_match=scores["complexity_match"],
                )
            )

        return selections

    def _score_name_match(
        self, task: str, tool_name: str, metadata: Dict[str, Any]
    ) -> float:
        """Score based on name/description matching with task.

        Args:
            task: Lowercase task description
            tool_name: Name of tool
            metadata: Tool metadata including description

        Returns:
            Score between 0.0 and 1.0
        """
        name_lower = tool_name.lower()
        description_lower = metadata.get("description", "").lower()

        task_words = set(task.split())
        name_words = set(name_lower.replace("_", " ").split())
        desc_words = set(description_lower.split())

        name_match = len(task_words.intersection(name_words)) / max(
            len(task_words), len(name_words)
        )
        desc_match = len(task_words.intersection(desc_words)) / max(
            len(task_words), len(desc_words)
        )

        return max(name_match, desc_match)

    def _score_domain_alignment(
        self, domain: Optional[Domain], tool_domains: List[str]
    ) -> float:
        """Score based on domain alignment.

        Args:
            domain: Optional domain to align with
            tool_domains: Domains the tool serves

        Returns:
            Score between 0.0 and 1.0
        """
        if not domain or not tool_domains:
            return 0.5

        domain_name = domain.name.lower()
        tool_domain_names = [d.lower() for d in tool_domains]

        if domain_name in tool_domain_names:
            return 1.0

        for tool_domain in tool_domain_names:
            if tool_domain in domain_name or domain_name in tool_domain:
                return 0.8

        return 0.3

    def _score_complexity_match(
        self, task_complexity: int, tool_complexity: int
    ) -> float:
        """Score based on complexity match.

        Args:
            task_complexity: Estimated task complexity (1-5)
            tool_complexity: Tool complexity level (1-5)

        Returns:
            Score between 0.0 and 1.0
        """
        if tool_complexity == task_complexity:
            return 1.0

        difference = abs(tool_complexity - task_complexity)

        if difference == 0:
            return 1.0
        elif difference == 1:
            return 0.8
        elif difference == 2:
            return 0.5
        else:
            return 0.2

    def _score_performance(self, tool_name: str) -> float:
        """Score based on historical performance.

        Args:
            tool_name: Name of tool

        Returns:
            Score between 0.0 and 1.0 based on performance
        """
        if tool_name not in self.tool_performance:
            return 0.5

        performance = self.tool_performance[tool_name]
        success_rate = performance.get("success_rate", 0.5)

        return min(success_rate, 1.0)

    def update_performance(self, tool_name: str, success: bool) -> None:
        """Update performance metrics for a tool.

        Args:
            tool_name: Tool that was used
            success: Whether execution was successful
        """
        if tool_name not in self.tool_performance:
            self.tool_performance[tool_name] = {
                "total": 0,
                "success": 0,
            }

        self.tool_performance[tool_name]["total"] += 1
        if success:
            self.tool_performance[tool_name]["success"] += 1

        total = self.tool_performance[tool_name]["total"]
        successful = self.tool_performance[tool_name]["success"]
        self.tool_performance[tool_name]["success_rate"] = successful / total

        if self.verbose:
            logger.info(
                f"Updated {tool_name} performance: "
                f"{successful}/{total} ({successful/total:.2%})"
            )

    def _create_fallback_selection(self, task: str) -> ToolSelection:
        """Create a fallback selection when no good match found.

        Args:
            task: Task description

        Returns:
            ToolSelection with first available tool
        """
        all_tools = list(self.tools.tool_map.keys())

        if not all_tools:
            return ToolSelection(
                tool_name="",
                confidence=0.0,
                reasoning="No tools available",
                alternatives=[],
                domain_alignment=0.0,
                complexity_match=0.0,
            )

        fallback = all_tools[0]
        return ToolSelection(
            tool_name=fallback,
            confidence=0.3,
            reasoning=f"Fallback to first available tool for: {task}",
            alternatives=all_tools[1:3],
            domain_alignment=0.0,
            complexity_match=0.5,
        )

    def get_tools_for_domain(self, domain: Domain) -> List[str]:
        """Get tools that support a given domain.

        Args:
            domain: Domain to find tools for

        Returns:
            List of tool names that serve this domain
        """
        matching = []

        for tool_name, metadata in self.tool_metadata.items():
            tool_domains = metadata.get("domains", [])

            if domain.name.lower() in [d.lower() for d in tool_domains]:
                matching.append(tool_name)

        return matching

    def add_tool(self, tool_name: str, metadata: Dict[str, Any]) -> None:
        """Add a tool to the index.

        Args:
            tool_name: Name of tool
            metadata: Tool metadata
        """
        self.tool_metadata[tool_name.lower()] = {
            "domains": metadata.get("domains", []),
            "complexity": metadata.get("complexity", 3),
            "success_metrics": metadata.get("success_metrics", []),
            "required_permissions": metadata.get("required_permissions", []),
            "name": tool_name,
            "description": metadata.get("description", ""),
        }

        def get_all_tool_names(self) -> List[str]:
        """Get all available tool names.

        Returns:
            List of tool names in the collection
        """
        return list(self.tools.tool_map.keys())
