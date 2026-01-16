"""Risk assessment engine for task execution."""

import re
from typing import Any, Dict, List, Optional

from app.reasoning.schema import RiskAssessment, RiskFactor
from app.domain.registry import Domain
from app.logger import logger


class RiskAssessor:
    """Assesses risks in task execution and suggests mitigations."""

    # Risk categories and impact scores
    IMPACT_SCORES = {"low": 0.3, "medium": 0.6, "high": 1.0}

    # Domain fallback mappings
    DOMAIN_FALLBACKS = {
        "WEB_SCRAPING": ["RESEARCH", "CODE_DEVELOPMENT"],
        "RESEARCH": ["WEB_SCRAPING", "CODE_DEVELOPMENT"],
        "DATA_ANALYSIS": ["CODE_DEVELOPMENT", "RESEARCH"],
        "CODE_DEVELOPMENT": ["DATA_ANALYSIS", "RESEARCH"],
        "PLANNING": ["RESEARCH", "CODE_DEVELOPMENT"],
    }

    # Risk thresholds
    OVERALL_RISK_THRESHOLDS = {
        "low": 0.3,
        "medium": 0.6,
        "high": 1.0,
    }

    def __init__(self):
        self.risk_indicators = {
            "tool_availability": [
                "requires", "needs", "must have", "depend on", "rely on", "without"
            ],
            "domain_gap": [
                "unfamiliar", "unknown", "new domain", "never worked with", "learning"
            ],
            "complexity": [
                "complex", "difficult", "challenging", "hard", "sophisticated", "advanced"
            ],
            "external_dependency": [
                "api", "external", "third-party", "network", "internet", "service"
            ],
            "data_requirement": [
                "specific data", "requires data", "need access to", "proprietary", "private"
            ],
            "time_sensitive": [
                "real-time", "urgent", "immediate", "asap", "quickly", "fast"
            ],
        }

    def assess(
        self,
        task: str,
        domains: Optional[List[Domain]] = None,
        complexity: Optional[Any] = None,
        dag_override: Optional[Any] = None,
        available_tools: Optional[List[str]] = None,
    ) -> RiskAssessment:
        """Assess risks for task execution.

        Args:
            task: Task description
            domains: Domains involved in the task
            complexity: Complexity analysis result
            dag_override: Dependency graph
            available_tools: Available tool names

        Returns:
            RiskAssessment with identified risks and mitigations
        """
        logger.info(f"Assessing risks for task: {task[:80]}...")

        assessment = RiskAssessment(overall_risk_score=0.0)

        # Assess tool availability risks
        if available_tools:
            tool_risks = self._assess_tool_availability_risks(task, domains or [], available_tools)
            for risk in tool_risks:
                assessment.add_factor(risk)

        # Assess domain risks
        if domains:
            domain_risks = self._assess_domain_risks(domains)
            for risk in domain_risks:
                assessment.add_factor(risk)

        # Assess complexity risks
        if complexity:
            complexity_risks = self._assess_complexity_risks(complexity)
            for risk in complexity_risks:
                assessment.add_factor(risk)

        # Assess external dependency risks
        external_risks = self._assess_external_risks(task)
        for risk in external_risks:
            assessment.add_factor(risk)

        # Assess data requirement risks
        data_risks = self._assess_data_risks(task)
        for risk in data_risks:
            assessment.add_factor(risk)

        # Assess time-related risks
        time_risks = self._assess_time_risks(task)
        for risk in time_risks:
            assessment.add_factor(risk)

        # Generate domain fallbacks
        if domains:
            fallbacks = self._get_domain_fallbacks(domains)
            assessment.fallback_domains.update(fallbacks)

        # Generate safety measures based on risks
        assessment.recommended_safety_measures = self._generate_safety_measures(assessment)

        logger.info(f"Risk assessment complete: {assessment.overall_risk_score:.2f}")

        return assessment

    def _assess_tool_availability_risks(self, task: str, domains: List[Domain], available_tools: List[str]) -> List[RiskFactor]:
        """Assess risks related to tool availability.

        Args:
            task: Task description
            domains: Domains involved
            available_tools: Available tool names

        Returns:
            List of tool availability risk factors
        """
        risks = []
        task_lower = task.lower()

        # Check if task mentions specific tool requirements
        requirement_keywords = self.risk_indicators["tool_availability"]
        requires_specific_tools = False

        for keyword in requirement_keywords:
            if keyword in task_lower:
                requires_specific_tools = True
                break

        # Check domain tool requirements vs available
        if domains:
            missing_required_tools = []
            for domain in domains:
                domain_required = domain.required_tools
                missing = [tool for tool in domain_required if tool.lower() not in [t.lower() for t in available_tools]]
                if missing:
                    missing_required_tools.extend(missing)

            if missing_required_tools:
                risk = RiskFactor(
                    category="tool_availability",
                    probability=0.8,
                    impact="high",
                    mitigation=f"Ensure access to required tools: {', '.join(missing_required_tools)}",
                )
                risks.append(risk)
            elif requires_specific_tools:
                risk = RiskFactor(
                    category="tool_availability",
                    probability=0.5,
                    impact="medium",
                    mitigation="Verify required tools are available and functional",
                )
                risks.append(risk)

        return risks

    def _assess_domain_risks(self, domains: List[Domain]) -> List[RiskFactor]:
        """Assess risks related to domain expertise.

        Args:
            domains: Domains involved

        Returns:
            List of domain risk factors
        """
        risks = []

        # Multi-domain risk
        if len(domains) > 2:
            risk = RiskFactor(
                category="domain_gap",
                probability=0.6,
                impact="medium",
                mitigation="Cross-domain synthesis may have gaps; validate intermediate results",
            )
            risks.append(risk)

        # Unknown domain risk
        unknown_domains = [d for d in domains if not d.specialties]
        if unknown_domains:
            risk = RiskFactor(
                category="domain_gap",
                probability=0.7,
                impact="high",
                mitigation=f"Limited domain expertise for: {', '.join(d.name for d in unknown_domains)}",
            )
            risks.append(risk)

        return risks

    def _assess_complexity_risks(self, complexity: Any) -> List[RiskFactor]:
        """Assess risks related to task complexity.

        Args:
            complexity: Complexity analysis

        Returns:
            List of complexity risk factors
        """
        risks = []

        # High complexity risk
        if complexity.score > 8:
            risk = RiskFactor(
                category="complexity",
                probability=0.8,
                impact="high",
                mitigation="Consider breaking down further or applying iterative refinement",
            )
            risks.append(risk)
        elif complexity.score > 6:
            risk = RiskFactor(
                category="complexity",
                probability=0.5,
                impact="medium",
                mitigation="Plan for extended reasoning and validation steps",
            )
            risks.append(risk)

        # Iteration risk
        if complexity.requires_iteration:
            risk = RiskFactor(
                category="complexity",
                probability=0.7,
                impact="medium",
                mitigation="Allow for iterative refinement loops",
            )
            risks.append(risk)

        # Multi-subtask risk
        if complexity.subtask_count > 10:
            risk = RiskFactor(
                category="complexity",
                probability=0.6,
                impact="medium",
                mitigation="Complex dependency management required",
            )
            risks.append(risk)

        return risks

    def _assess_external_risks(self, task: str) -> List[RiskFactor]:
        """Assess risks related to external dependencies.

        Args:
            task: Task description

        Returns:
            List of external risk factors
        """
        risks = []
        task_lower = task.lower()

        # Check for external dependency indicators
        external_keywords = self.risk_indicators["external_dependency"]
        ext_dep_score = sum(1 for keyword in external_keywords if keyword in task_lower)

        if ext_dep_score >= 2:
            risk = RiskFactor(
                category="external_dependency",
                probability=0.9,
                impact="medium",
                mitigation="Verify external services are accessible and stable",
            )
            risks.append(risk)
        elif ext_dep_score >= 1:
            risk = RiskFactor(
                category="external_dependency",
                probability=0.6,
                impact="low",
                mitigation="Check network connectivity and external service status",
            )
            risks.append(risk)

        # Real-time requirement risk
        time_keywords = self.risk_indicators["time_sensitive"]
        if any(keyword in task_lower for keyword in time_keywords):
            risk = RiskFactor(
                category="external_dependency",
                probability=0.7,
                impact="high",
                mitigation="Real-time requirements add execution pressure",
            )
            risks.append(risk)

        return risks

    def _assess_data_risks(self, task: str) -> List[RiskFactor]:
        """Assess risks related to data requirements.

        Args:
            task: Task description

        Returns:
            List of data risk factors
        """
        risks = []
        task_lower = task.lower()

        # Check for data requirement indicators
        data_keywords = self.risk_indicators["data_requirement"]
        data_mentions = [keyword for keyword in data_keywords if keyword in task_lower]

        if data_mentions:
            risk = RiskFactor(
                category="data_requirement",
                probability=0.6,
                impact="medium",
                mitigation=f"Ensure access to required data sources: mentioned {len(data_mentions)} times",
            )
            risks.append(risk)

        # Proprietary data risk
        if "proprietary" in task_lower or "private" in task_lower:
            risk = RiskFactor(
                category="data_requirement",
                probability=0.8,
                impact="high",
                mitigation="Proprietary data may have access restrictions",
            )
            risks.append(risk)

        return risks

    def _assess_time_risks(self, task: str) -> List[RiskFactor]:
        """Assess risks related to time constraints.

        Args:
            task: Task description

        Returns:
            List of time risk factors
        """
        risks = []
        task_lower = task.lower()

        # Check for urgency indicators
        urgency_keywords = ["urgent", "asap", "immediate", "quickly", "fast", "real-time"]
        urgency_score = sum(1 for keyword in urgency_keywords if keyword in task_lower)

        if urgency_score > 2:
            risk = RiskFactor(
                category="time_sensitive",
                probability=0.8,
                impact="high",
                mitigation="Time pressure increases error likelihood; plan for rapid execution",
            )
            risks.append(risk)
        elif urgency_score > 0:
            risk = RiskFactor(
                category="time_sensitive",
                probability=0.4,
                impact="medium",
                mitigation="Prioritize critical path tasks",
            )
            risks.append(risk)

        return risks

    def _get_domain_fallbacks(self, domains: List[Domain]) -> Dict[str, List[str]]:
        """Get fallback domains for each primary domain.

        Args:
            domains: Domains involved

        Returns:
            Dictionary mapping domains to fallback options
        """
        fallbacks = {}
        for domain in domains:
            fallback_list = self.DOMAIN_FALLBACKS.get(domain.name, [])
            if fallback_list:
                fallbacks[domain.name] = fallback_list
        return fallbacks

    def _generate_safety_measures(self, assessment: RiskAssessment) -> List[str]:
        """Generate safety measures based on identified risks.

        Args:
            assessment: Risk assessment

        Returns:
            List of recommended safety measures
        """
        measures = []

        # High-risk specific measures
        if assessment.overall_risk_score > 0.7:
            measures.append("Implement step-by-step validation")
            measures.append("Enable detailed logging for debugging")
            measures.append("Plan for multiple attempts")
            measures.append("Consider fallback strategies")

        # Tool availability measures
        tool_risks = [r for r in assessment.factors if r.category == "tool_availability"]
        if tool_risks:
            measures.append("Verify all required tools before starting")
            measures.append("Have alternative tools ready")

        # Domain gap measures
        domain_risks = [r for r in assessment.factors if r.category == "domain_gap"]
        if domain_risks:
            measures.append("Use conservative approaches in unfamiliar domains")
            measures.append("Validate assumptions frequently")
            measures.append("Cross-check with domain references")

        # External dependency measures
        external_risks = [r for r in assessment.factors if r.category == "external_dependency"]
        if external_risks:
            measures.append("Add retry logic for external calls")
            measures.append("Implement timeout handling")
            measures.append("Cache results when possible")

        # Complexity measures
        complexity_risks = [r for r in assessment.factors if r.category == "complexity"]
        if complexity_risks:
            measures.append("Break down complex steps further")
            measures.append("Implement progress tracking")
            measures.append("Allow for iteration and refinement")

        # Data requirement measures
        data_risks = [r for r in assessment.factors if r.category == "data_requirement"]
        if data_risks:
            measures.append("Verify data access before execution")
            measures.append("Have backup data sources ready")

        # Default measure if nothing specific
        if not measures:
            measures.append("Execute with standard precautions")

        return measures

    def validate_risk_assessment(self, assessment: RiskAssessment) -> tuple[bool, list[str]]:
        """Validate risk assessment for consistency.

        Args:
            assessment: Risk assessment to validate

        Returns:
            Tuple of (is_valid, list_of_warnings)
        """
        warnings = []

        # Check risk score consistency
        if assessment.factors and assessment.overall_risk_score == 0.0:
            warnings.append("Risk score is 0.0 but factors exist")

        # Check factor consistency
        for factor in assessment.factors:
            if factor.severity > 1.0:
                warnings.append(f"Risk factor severity {factor.severity} > 1.0 for {factor.category}")
            if not (0.0 <= factor.probability <= 1.0):
                warnings.append(f"Risk factor probability {factor.probability} out of bounds for {factor.category}")

        return len(warnings) == 0, warnings

    def summarize_risks(self, assessment: RiskAssessment, top_n: int = 3) -> str:
        """Summarize top risks for display.

        Args:
            assessment: Risk assessment
            top_n: Number of top risks to show

        Returns:
            Human-readable risk summary
        """
        if not assessment.factors:
            return "No significant risks identified"

        top_factors = sorted(assessment.factors, key=lambda f: f.severity, reverse=True)[:top_n]

        lines = [f"Overall Risk: {assessment.overall_risk_score:.2f}/1.00"]
        for i, factor in enumerate(top_factors, 1):
            lines.append(f"{i}. {factor.category}")
            lines.append(f"   Impact: {factor.impact}, Probability: {factor.probability:.2f}")
            lines.append(f"   Mitigation: {factor.mitigation}")

        return "\n".join(lines)


def create_risk_assessor() -> RiskAssessor:
    """Factory function for RiskAssessor.

    Returns:
        Configured RiskAssessor instance
    """
    return RiskAssessor()