"""Knowledge context injection for domain-specific task optimization."""

from typing import Any, Dict, List, Optional

from app.reasoning.schema import SubtaskDecomposition
from app.domain.registry import Domain
from app.logger import logger


class ContextInjector:
    """Injects relevant domain knowledge and context into task planning."""

    # Domain-specific context templates
    DOMAIN_CONTEXT_TEMPLATES = {
        "CODE_DEVELOPMENT": {
            "common_patterns": [
                "Follow language-specific best practices",
                "Use appropriate error handling",
                "Consider code maintainability",
                "Verify dependencies are available",
            ],
            "anti_patterns": [
                "Avoid hardcoding values",
                "Don't ignore error cases",
                "Avoid unnecessary complexity",
            ],
            "considerations": [
                "Code quality and readability",
                "Testing strategies",
                "Documentation needs",
                "Performance implications",
            ],
            "examples": [
                "Use meaningful variable names",
                "Add comments for complex logic",
                "Consider edge cases",
            ],
        },
        "DATA_ANALYSIS": {
            "common_patterns": [
                "Start with data exploration",
                "Validate data quality",
                "Consider statistical significance",
                "Visualize when appropriate",
            ],
            "anti_patterns": [
                "Don't jump to conclusions",
                "Avoid overfitting",
                "Don't ignore outliers without investigation",
            ],
            "considerations": [
                "Data source reliability",
                "Sample size adequacy",
                "Methodology appropriateness",
                "Result interpretability",
            ],
            "examples": [
                "Check for missing data",
                "Verify distribution assumptions",
                "Consider confounding variables",
            ],
        },
        "RESEARCH": {
            "common_patterns": [
                "Start with broad search",
                "Use multiple sources",
                "Verify source credibility",
                "Synthesize findings",
            ],
            "anti_patterns": [
                "Don't rely on single sources",
                "Avoid outdated information",
                "Don't ignore contradictory evidence",
            ],
            "considerations": [
                "Source authority and recency",
                "Information reliability",
                "Multiple perspective validation",
                "Bias awareness",
            ],
            "examples": [
                "Cross-reference across sources",
                "Check publication dates",
                "Consider author credentials",
                "Verify claims with primary sources",
            ],
        },
        "WEB_SCRAPING": {
            "common_patterns": [
                "Respect robots.txt",
                "Use appropriate request rates",
                "Handle dynamic content",
                "Validate extracted data",
            ],
            "anti_patterns": [
                "Don't overload servers",
                "Avoid detecting as bot",
                "Don't ignore terms of service",
            ],
            "considerations": [
                "Legal and ethical constraints",
                "Server load considerations",
                "Anti-scraping measures",
                "Data quality assurance",
            ],
            "examples": [
                "Implement rate limiting",
                "Use headers to appear as browser",
                "Handle CAPTCHAs gracefully",
                "Cache results when possible",
            ],
        },
        "PLANNING": {
            "common_patterns": [
                "Define clear objectives",
                "Break down into manageable steps",
                "Consider dependencies",
                "Allow for flexibility",
            ],
            "anti_patterns": [
                "Don't over-plan",
                "Avoid unnecessary detail",
                "Don't ignore constraints",
            ],
            "considerations": [
                "Goal clarity",
                "Resource availability",
                "Time constraints",
                "Risk factors",
            ],
            "examples": [
                "Start with end goal in mind",
                "Identify critical path",
                "Build in buffers",
                "Plan for contingencies",
            ],
        },
    }

    # General task optimization principles
    GENERAL_PRINCIPLES = [
        "Start with understanding the requirements",
        "Break complex tasks into smaller steps",
        "Validate assumptions early",
        "Consider edge cases and failure modes",
        "Document decisions and rationale",
        "Stay focused on the primary objective",
    ]

    # Domain transition guidance
    DOMAIN_TRANSITIONS = {
        ("RESEARCH", "CODE_DEVELOPMENT"): "Apply research findings to implementation",
        ("CODE_DEVELOPMENT", "DATA_ANALYSIS"): "Use code to process and analyze data",
        ("DATA_ANALYSIS", "RESEARCH"): "Analyze findings to guide further research",
        ("PLANNING", "CODE_DEVELOPMENT"): "Execute planned implementation",
        ("RESEARCH", "PLANNING"): "Use research insights for better planning",
    }

    def __init__(self):
        # Cache for frequently accessed domain knowledge
        self._domain_cache: Dict[str, Dict[str, Any]] = {}

    async def inject(
        self,
        task: str,
        domains: Optional[List[Domain]] = None,
        decomposition: Optional[SubtaskDecomposition] = None,
        risks: Optional[List[str]] = None,
    ) -> Optional[str]:
        """Inject relevant context for task execution.

        Args:
            task: The original task description
            domains: Domains identified for the task
            decomposition: Task decomposition result
            risks: Risk factors to consider

        Returns:
            Injected context as formatted string
        """
        logger.info("Injecting context for enhanced task planning")

        if not domains:
            logger.debug("No domains specified, using generic context")
            return self._generate_generic_context(task, risks)

        try:
            # Build context components
            context_parts = []

            # Add domain-specific knowledge
            domain_context = self._build_domain_context(domains, decomposition)
            if domain_context:
                context_parts.append(domain_context)

            # Add cross-domain considerations if multiple domains
            if len(domains) > 1:
                cross_domain_context = self._build_cross_domain_context(domains)
                if cross_domain_context:
                    context_parts.append(cross_domain_context)

            # Add task-specific guidance
            task_specific_context = self._build_task_specific_context(task, domains, decomposition, risks)
            if task_specific_context:
                context_parts.append(task_specific_context)

            # Add synthesis and integration guidance
            synthesis_context = self._build_synthesis_context(domains, decomposition)
            if synthesis_context:
                context_parts.append(synthesis_context)

            # Combine all context parts
            if context_parts:
                full_context = "\n\n".join(context_parts)
                logger.debug(f"Injected context size: {len(full_context)} characters")
                return full_context
            else:
                return self._generate_generic_context(task, risks)

        except Exception as e:
            logger.warning(f"Context injection failed: {e}")
            return self._generate_generic_context(task, risks)

    def _build_domain_context(self, domains: List[Domain], decomposition: Optional[SubtaskDecomposition]) -> str:
        """Build domain-specific context.

        Args:
            domains: List of domains
            decomposition: Task decomposition

        Returns:
            Formatted domain context string
        """
        context_lines = ["## Domain-Specific Knowledge"]

        for domain in domains:
            template = self.DOMAIN_CONTEXT_TEMPLATES.get(domain.name, None)
            if not template:
                continue

            context_lines.append(f"\n### {domain.name}")

            # Add common patterns
            if template.get("common_patterns"):
                context_lines.append("**Best Practices:**")
                for pattern in template["common_patterns"][:3]:  # Top 3
                    context_lines.append(f"- {pattern}")

            # Add key considerations
            if template.get("considerations"):
                context_lines.append("\n**Key Considerations:**")
                for consideration in template["considerations"][:2]:  # Top 2
                    context_lines.append(f"- {consideration}")

            # Add decomposition-specific guidance if available
            if decomposition and domain.name == "CODE_DEVELOPMENT":
                subtask_count = decomposition.task_count
                if subtask_count > 5:
                    context_lines.append(f"\n**Note:** High subtask count ({subtask_count}) - consider modular design")

        if len(context_lines) == 1:  # Only header was added
            return ""

        return "\n".join(context_lines)

    def _build_cross_domain_context(self, domains: List[Domain]) -> str:
        """Build cross-domain considerations.

        Args:
            domains: List of domains

        Returns:
            Formatted cross-domain context string
        """
        if len(domains) < 2:
            return ""

        context_lines = ["## Cross-Domain Considerations"]

        # Add transition guidance for relevant pairs
        for i in range(len(domains)):
            for j in range(i + 1, len(domains)):
                domain_a = domains[i].name
                domain_b = domains[j].name

                # Check both directions
                transition_key = (domain_a, domain_b)
                if transition_key in self.DOMAIN_TRANSITIONS:
                    context_lines.append(f"\n**{domain_a} → {domain_b}:**")
                    context_lines.append(f"- {self.DOMAIN_TRANSITIONS[transition_key]}")

                transition_key = (domain_b, domain_a)
                if transition_key in self.DOMAIN_TRANSITIONS:
                    context_lines.append(f"\n**{domain_b} → {domain_a}:**")
                    context_lines.append(f"- {self.DOMAIN_TRANSITIONS[transition_key]}")

        # Add general multi-domain guidance
        if len(domains) > 1:
            context_lines.append("\n**General Multi-Domain Tips:**")
            context_lines.append("- Validate intermediate results across domains")
            context_lines.append("- Ensure consistent terminology and concepts")
            context_lines.append("- Plan for domain context switching overhead")

        if len(context_lines) <= 2:  # Only header and general tips
            return ""

        return "\n".join(context_lines)

    def _build_task_specific_context(
        self,
        task: str,
        domains: List[Domain],
        decomposition: Optional[SubtaskDecomposition],
        risks: Optional[List[str]],
    ) -> str:
        """Build task-specific context.

        Args:
            task: Task description
            domains: List of domains
            decomposition: Task decomposition
            risks: Risk factors

        Returns:
            Formatted task-specific context string
        """
        context_lines = ["## Task-Specific Insights"]

        # Analyze task length and complexity indicators
        task_words = len(task.split())
        if task_words > 50:
            context_lines.append(f"- **Complexity Note:** Long task description ({task_words} words) suggests high complexity")

        # Decomposition-based insights
        if decomposition:
            subtask_count = decomposition.task_count

            if subtask_count > 10:
                context_lines.append(f"- **Decomposition:** {subtask_count} subtasks identified - plan for extended execution")
            elif subtask_count > 5:
                context_lines.append(f"- **Decomposition:** Moderate complexity with {subtask_count} subtasks")
            elif subtask_count == 1:
                context_lines.append("- **Simplicity:** Single subtask - fast execution likely")

            # Add reasoning insights
            if decomposition.confidence > 0.8:
                context_lines.append("- **High Confidence:** Well-structured decomposition")
            elif decomposition.confidence < 0.5:
                context_lines.append("- **Low Confidence:** Decomposition may need refinement")

        # Risk-based guidance
        if risks:
            high_risk_count = sum(1 for risk in risks if hasattr(risk, 'impact') and risk.impact == 'high')
            if high_risk_count > 0:
                context_lines.append(f"- **Risk Alert:** {high_risk_count} high-impact risks identified - proceed cautiously")

            tool_risks = [r for r in risks if hasattr(r, 'category') and r.category == 'tool_availability']
            if tool_risks:
                context_lines.append("- **Tools:** Verify tool availability early")

        if len(context_lines) == 1:  # Only header
            return ""

        return "\n".join(context_lines)

    def _build_synthesis_context(self, domains: List[Domain], decomposition: Optional[SubtaskDecomposition]) -> str:
        """Build synthesis and integration guidance.

        Args:
            domains: List of domains
            decomposition: Task decomposition

        Returns:
            Formatted synthesis context string
        """
        context_lines = ["## Synthesis & Integration Strategy"]

        # Multi-domain synthesis guidance
        if len(domains) > 1:
            context_lines.append("- **Integration Required:** Combine insights from multiple domains")
            context_lines.append("- **Consistency Check:** Ensure results align across domains")

        # Decomposition-based synthesis
        if decomposition:
            subtask_count = decomposition.task_count

            if subtask_count > 3:
                context_lines.append("- **Progressive Synthesis:** Regularly synthesize intermediate results")
                context_lines.append("- **Final Integration:** Plan for comprehensive final synthesis")

            if decomposition.parallelization_opportunities:
                parallel_groups = len(decomposition.parallelization_opportunities)
                context_lines.append(f"- **Parallelization:** {parallel_groups} parallel execution opportunities")

        # Validation guidance
        context_lines.append("- **Validation:** Regularly verify results against objectives")
        context_lines.append("- **Adaptation:** Be prepared to adjust approach based on findings")

        # Completion criteria
        context_lines.append("- **Success Criteria:** Clear definition of when task is complete")

        if len(context_lines) == 1:  # Only header
            return ""

        return "\n".join(context_lines)

    def _generate_generic_context(self, task: str, risks: Optional[List[str]]) -> str:
        """Generate generic context when domain-specific context isn't available.

        Args:
            task: Task description
            risks: Risk factors

        Returns:
            Generic context string
        """
        context_lines = ["## General Task Guidance"]

        # Add general principles
        context_lines.append("**Core Principles:**")
        for principle in self.GENERAL_PRINCIPLES[:4]:  # Top 4
            context_lines.append(f"- {principle}")

        # Add risk awareness (generic)
        if risks:
            context_lines.append("\n**Risk Awareness:**")
            context_lines.append("- Be prepared for unexpected challenges")
            context_lines.append("- Have fallback approaches ready")

        return "\n".join(context_lines)

    def identify_domain_gaps(
        self, task: str, domains: List[Domain], available_domains: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Identify domain gaps and suggest bridging strategies.

        Args:
            task: Task description
            domains: Identified domains
            available_domains: Available domain names

        Returns:
            Dictionary with gap analysis and suggestions
        """
        gaps = {
            "identified_gaps": [],
            "bridging_strategies": [],
            "domain_confidence": {},
        }

        if not available_domains:
            return gaps

        # Check for domain mismatches
        task_lower = task.lower()

        # Define domain indicators
        domain_indicators = {
            "CODE_DEVELOPMENT": ["code", "program", "implement", "function", "class"],
            "DATA_ANALYSIS": ["analyze", "data", "statistics", "plot", "visualize", "correlation"],
            "RESEARCH": ["research", "investigate", "explore", "find information"],
            "WEB_SCRAPING": ["scrape", "website", "browse", "navigate", "click"],
            "PLANNING": ["plan", "organize", "structure", "design", "layout"],
        }

        # Find mentioned but unaddressed domains
        for domain_name, indicators in domain_indicators.items():
            if domain_name not in [d.name for d in domains]:
                matches = sum(1 for indicator in indicators if indicator in task_lower)
                if matches > 1:
                    gaps["identified_gaps"].append(f"Task mentions {domain_name} concepts but domain not identified")

        # Suggest bridging strategies
        if gaps["identified_gaps"]:
            gaps["bridging_strategies"].append("Research basic concepts from mentioned domains")
            gaps["bridging_strategies"].append("Proceed cautiously in unfamiliar areas")
            gaps["bridging_strategies"].append("Consider generic approaches when domains unavailable")

        # Assess domain confidence
        for domain in domains:
            confidence = self._assess_domain_confidence(domain)
            gaps["domain_confidence"][domain.name] = confidence

        return gaps

    def _assess_domain_confidence(self, domain: Domain) -> Dict[str, Any]:
        """Assess confidence in working with a domain.

        Args:
            domain: Domain to assess

        Returns:
            Confidence assessment
        """
        confidence_factors = {
            "has_specialties": bool(domain.specialties),
            "has_required_tools": bool(domain.required_tools),
            "has_system_prompt": bool(domain.system_prompt),
            "keywords_defined": bool(domain.keywords),
        }

        # Calculate confidence score
        true_count = sum(1 for value in confidence_factors.values() if value)
        confidence_score = true_count / len(confidence_factors)

        return {
            "score": confidence_score,
            "factors": confidence_factors,
            "recommendations": self._get_confidence_recommendations(confidence_score),
        }

    def _get_confidence_recommendations(self, confidence_score: float) -> List[str]:
        """Get recommendations based on confidence score.

        Args:
            confidence_score: Confidence score (0-1)

        Returns:
            List of recommendations
        """
        if confidence_score >= 0.75:
            return ["Proceed with standard approach"]
        elif confidence_score >= 0.5:
            return ["Proceed with extra validation", "Consider fallback approaches"]
        else:
            return ["Proceed cautiously", "Use generic approaches", "Validate frequently"]


def create_context_injector() -> ContextInjector:
    """Factory function for ContextInjector.

    Returns:
        Configured ContextInjector instance
    """
    return ContextInjector()