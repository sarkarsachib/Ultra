"""Complexity analysis for tasks and subtasks."""

import re
from typing import Any, Dict, List, Optional

from app.reasoning.schema import ComplexityAnalysis, ComplexityTier
from app.domain.registry import Domain
from app.logger import logger


class ComplexityAnalyzer:
    """Analyzes task complexity using heuristic and keyword-based scoring."""

    COMPLEXITY_FACTORS = {
        "keywords": {
            "debug": 2.0,
            "analyze": 2.0,
            "research": 2.0,
            "design": 2.0,
            "refactor": 1.5,
            "optimize": 1.5,
            "compare": 1.0,
            "implement": 1.0,
            "create": 1.0,
            "synthesize": 2.5,
            "understand": 1.0,
            "explain": 1.0,
            "integrate": 1.5,
            "validate": 1.0,
            "test": 1.0,
            "fix": 1.5,
            "troubleshoot": 2.0,
            "investigate": 2.0,
        },
        "multi_step_keywords": {
            "then": 0.5,
            "after": 0.5,
            "next": 0.5,
            "following": 0.5,
            "subsequently": 0.5,
            "finally": 0.5,
            "meanwhile": 0.5,
            "concurrently": 0.5,
        },
        "domain_transition_keywords": {
            "also": 0.3,
            "additionally": 0.3,
            "furthermore": 0.3,
            "moreover": 0.3,
            "besides": 0.3,
        },
        "research_indicators": {
            "find": 1.0,
            "search": 1.0,
            "look up": 1.0,
            "learn about": 1.5,
            "explore": 1.5,
            "discover": 1.5,
            "gather information": 2.0,
            "collect data": 2.0,
        },
        "uncertainty_indicators": {
            "unknown": 1.0,
            "unclear": 1.0,
            "not sure": 1.0,
            "depends on": 1.0,
            "conditional": 1.5,
        }
    }

    DOMAIN_COMPLEXITY_MULTIPLIERS = {
        "CODE_DEVELOPMENT": 1.5,
        "DATA_ANALYSIS": 1.3,
        "RESEARCH": 1.8,
        "WEB_SCRAPING": 1.2,
        "PLANNING": 1.4,
    }

    EXTERNAL_DEPENDENCY_INDICATORS = [
        "api", "external", "network", "internet", "file", "database",
        "service", "third-party", "remote", "cloud"
    ]

    def __init__(self):
        self.min_score = 1.0
        self.max_score = 10.0

    def analyze(
        self,
        task: str,
        subtasks: Optional[Any] = None,
        domains: Optional[List[Domain]] = None,
        dag_override: Optional[Any] = None,
    ) -> ComplexityAnalysis:
        """Analyze task complexity.

        Args:
            task: The original task description
            subtasks: Optional subtask decomposition
            domains: Optional domain list
            dag_override: Optional dependency graph

        Returns:
            ComplexityAnalysis with computed metrics
        """
        logger.info(f"Analyzing complexity for task: {task[:80]}...")

        analysis = ComplexityAnalysis(
            score=self.base_complexity,
            domain_count=len(domains) if domains else 1,
            subtask_count=subtasks.task_count if subtasks else 1,
        )

        # Analyze keywords
        keyword_score = self._analyze_keywords(task)
        analysis.adjust_score(keyword_score)

        # Analyze domains
        if domains:
            domain_factor = self._analyze_domains(domains)
            analysis.adjust_score(domain_factor)

        # Analyze subtask structure
        if subtasks:
            subtask_factor = self._analyze_subtask_structure(subtasks)
            analysis.adjust_score(subtask_factor)

        # Analyze external dependencies
        external_factor = self._analyze_external_dependencies(task)
        if external_factor:
            analysis.external_dependencies.append(external_factor)
            analysis.adjust_score(1.0)

        # Determine reasoning type
        analysis.reasoning_type = self._infer_reasoning_type(task, analysis)

        # Check if research is required
        analysis.requires_research = self._check_research_needed(task, analysis)

        # Check if iteration is likely
        analysis.requires_iteration = self._check_iteration_needed(task, analysis)

        logger.info(
            f"Complexity analysis complete: {analysis.score:.1f} "
            f"({analysis.tier.name})"
        )

        return analysis

    @property
    def base_complexity(self) -> float:
        """Base complexity score for any task."""
        return 1.0

    def _analyze_keywords(self, task: str) -> float:
        """Analyze task for complexity-indicating keywords.

        Args:
            task: Task description

        Returns:
            Complexity score adjustment
        """
        task_lower = task.lower()
        score_adjustment = 0.0
        matched_keywords = []

        # Check primary complexity keywords
        for keyword, weight in self.COMPLEXITY_FACTORS["keywords"].items():
            if keyword in task_lower:
                score_adjustment += weight
                matched_keywords.append(keyword)

        # Check for multi-step indicators
        for keyword, weight in self.COMPLEXITY_FACTORS["multi_step_keywords"].items():
            if keyword in task_lower:
                score_adjustment += weight
                matched_keywords.append(keyword)

        # Check for domain transitions
        for keyword, weight in self.COMPLEXITY_FACTORS["domain_transition_keywords"].items():
            if keyword in task_lower:
                score_adjustment += weight
                matched_keywords.append(keyword)

        # Check for research needs
        for keyword, weight in self.COMPLEXITY_FACTORS["research_indicators"].items():
            if keyword in task_lower:
                score_adjustment += weight
                matched_keywords.append(keyword)
                logger.debug(f"Found research indicator: {keyword}")

        # Check for uncertainty
        for keyword, weight in self.COMPLEXITY_FACTORS["uncertainty_indicators"].items():
            pattern = r"\b" + re.escape(keyword) + r"\b"
            if re.search(pattern, task_lower, re.IGNORECASE):
                score_adjustment += weight
                matched_keywords.append(keyword)

        logger.debug(f"Keyword analysis matched: {matched_keywords}")
        return score_adjustment

    def _analyze_domains(self, domains: List[Domain]) -> float:
        """Analyze domain complexity.

        Args:
            domains: List of domains

        Returns:
            Complexity score adjustment
        """
        if not domains:
            return 0.0

        score_adjustment = 0.0

        # Domain count factor
        if len(domains) > 1:
            # Cross-domain adds complexity
            score_adjustment += (len(domains) - 1) * 1.5
            logger.debug(f"Multi-domain complexity: +{(len(domains) - 1) * 1.5}")

        # Domain-specific multipliers
        for domain in domains:
            multiplier = self.DOMAIN_COMPLEXITY_MULTIPLIERS.get(domain.name, 1.0)
            if multiplier > 1.0:
                score_adjustment += (multiplier - 1.0) * 2.0
                logger.debug(f"Domain {domain.name} multiplier: +{(multiplier - 1.0) * 2.0}")

        return score_adjustment

    def _analyze_subtask_structure(self, subtasks: Any) -> float:
        """Analyze subtask structure for complexity.

        Args:
            subtasks: Subtask decomposition

        Returns:
            Complexity score adjustment
        """
        score_adjustment = 0.0

        # More subtasks generally means more complexity
        if subtasks.task_count > 5:
            score_adjustment += (subtasks.task_count - 5) * 0.5
            logger.debug(f"High subtask count: +{(subtasks.task_count - 5) * 0.5}")

        # Check for deep nesting (if available)
        if hasattr(subtasks, "depth") and subtasks.depth > 3:
            score_adjustment += (subtasks.depth - 3) * 0.8
            logger.debug(f"Deep nesting complexity: +{(subtasks.depth - 3) * 0.8}")

        return score_adjustment

    def _analyze_external_dependencies(self, task: str) -> Optional[str]:
        """Analyze task for external dependencies.

        Args:
            task: Task description

        Returns:
            External dependency type or None
        """
        task_lower = task.lower()

        for indicator in self.EXTERNAL_DEPENDENCY_INDICATORS:
            if indicator in task_lower:
                logger.debug(f"Found external dependency: {indicator}")
                return indicator

        return None

    def _infer_reasoning_type(self, task: str, analysis: ComplexityAnalysis) -> str:
        """Infer the type of reasoning required.

        Args:
            task: Task description
            analysis: Current complexity analysis

        Returns:
            Reasoning type string
        """
        task_lower = task.lower()

        if analysis.score >= 7:
            return "synthesis"
        elif analysis.score >= 5:
            return "iterative"
        elif "compare" in task_lower or "analyze" in task_lower:
            return "iterative"
        elif "design" in task_lower or "create" in task_lower:
            return "creative"
        else:
            return "straightforward"

    def _check_research_needed(self, task: str, analysis: ComplexityAnalysis) -> bool:
        """Check if research is likely needed.

        Args:
            task: Task description
            analysis: Current complexity analysis

        Returns:
            True if research likely needed
        """
        task_lower = task.lower()

        # Check research keywords
        research_keywords = self.COMPLEXITY_FACTORS["research_indicators"]
        has_research_keywords = any(keyword in task_lower for keyword in research_keywords)

        # Check uncertainty indicators
        uncertainty_keywords = self.COMPLEXITY_FACTORS["uncertainty_indicators"]
        has_uncertainty = any(keyword in task_lower for keyword in uncertainty_keywords)

        # Check if asking about unknown information
        has_unknown_refs = ("unknown" in task_lower or
                          "don't know" in task_lower or
                          "not familiar" in task_lower)

        return has_research_keywords or has_uncertainty or has_unknown_refs

    def _check_iteration_needed(self, task: str, analysis: ComplexityAnalysis) -> bool:
        """Check if iteration is likely needed.

        Args:
            task: Task description
            analysis: Current complexity analysis

        Returns:
            True if iteration likely needed
        """
        task_lower = task.lower()

        # Check for optimization tasks
        if "optimize" in task_lower or "improve" in task_lower:
            return True

        # Check for refinement tasks
        if "refine" in task_lower or "tune" in task_lower:
            return True

        # Check for high complexity
        if analysis.score >= 7:
            return True

        # Check for multi-step with dependencies
        if analysis.requires_research and ("then" in task_lower or "after" in task_lower):
            return True

        return False

    def estimate_resources(
        self, complexity: ComplexityAnalysis
    ) -> Dict[str, Any]:
        """Estimate resources needed based on complexity.

        Args:
            complexity: Complexity analysis

        Returns:
            Dictionary with resource estimates
        """
        # Base estimates
        base_steps = max(5, complexity.subtask_count * 2)
        
        # Complexity multiplier
        complexity_multiplier = complexity.score / 5.0  # Normalize to 1.0 at score 5
        
        # Research overhead
        research_multiplier = 2.0 if complexity.requires_research else 1.0
        
        # Calculate estimated steps
        estimated_steps = int(base_steps * complexity_multiplier * research_multiplier)
        
        # Estimate tokens (rough heuristic)
        estimated_tokens = estimated_steps * 500  # 500 tokens per step on average
        
        # Estimate time (heuristic)
        estimated_time_minutes = estimated_steps * 2  # 2 minutes per step
        
        # Identify likely tools
        likely_tools = self._predict_tools(complexity)

        return {
            "estimated_steps": estimated_steps,
            "estimated_tokens": estimated_tokens,
            "estimated_time_minutes": estimated_time_minutes,
            "tool_combinations": likely_tools,
        }

    def _predict_tools(self, complexity: ComplexityAnalysis) -> List[str]:
        """Predict likely tool combinations based on complexity.

        Args:
            complexity: Complexity analysis

        Returns:
            List of likely tool categories
        """
        tools = []

        if complexity.requires_research:
            tools.append("search")
            tools.append("browser")

        if complexity.domain_count > 1:
            tools.append("multi_domain_synthesizer")

        if complexity.score > 6:
            tools.append("advanced_reasoning")

        if complexity.external_dependencies:
            tools.append("external_api")
            tools.append("file_io")

        if not tools:
            tools.append("basic_execution")

        return tools

    def get_complexity_breakdown(self, analysis: ComplexityAnalysis) -> Dict[str, Any]:
        """Get detailed breakdown of complexity factors.

        Args:
            analysis: Complexity analysis result

        Returns:
            Dictionary with detailed breakdown
        """
        return {
            "base_score": self.base_complexity,
            "keyword_score": analysis.score - self.base_complexity,  # Approximation
            "domain_factor": analysis.domain_count - 1 if analysis.domain_count > 1 else 0,
            "subtask_factor": analysis.subtask_count - 1,  # Approximation
            "research_bonus": 1.0 if analysis.requires_research else 0.0,
            "iteration_bonus": 0.5 if analysis.requires_iteration else 0.0,
            "external_dependencies": len(analysis.external_dependencies) * 1.0,
        }

    def validate_complexity(self, analysis: ComplexityAnalysis) -> Tuple[bool, List[str]]:
        """Validate the complexity analysis for consistency.

        Args:
            analysis: Complexity analysis to validate

        Returns:
            Tuple of (is_valid, list_of_warnings)
        """
        warnings = []

        # Check score bounds
        if not (self.min_score <= analysis.score <= self.max_score):
            warnings.append(f"Complexity score {analysis.score} out of bounds [{self.min_score}, {self.max_score}]")

        # Check tier consistency
        expected_tier = ComplexityTier.from_score(analysis.score)
        if analysis.tier != expected_tier:
            warnings.append(f"Tier {analysis.tier.name} inconsistent with score {analysis.score}")

        # Check for potential underestimation
        if analysis.subtask_count > 5 and analysis.score < 4:
            warnings.append("High subtask count but low complexity score")

        if analysis.domain_count > 2 and analysis.score < 5:
            warnings.append("Multiple domains but low complexity score")

        return len(warnings) == 0, warnings