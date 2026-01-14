"""Cross-domain knowledge synthesis for Ultra agents."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.domain.registry import Domain
from app.llm import LLM
from app.logger import logger

import json


@dataclass
class DomainInsight:
    """Insight from a specific domain.

    Attributes:
        domain: Domain that produced this insight
        content: The insight or finding
        confidence: Confidence in this insight (0.0-1.0)
        evidence: Supporting information for this insight
        dependencies: Other insights this depends on
    """

    domain: Domain
    content: str
    confidence: float = 0.5
    evidence: str = ""
    dependencies: List[str] = field(default_factory=list)


@dataclass
class SynthesizedResult:
    """Result of synthesizing across multiple domains.

    Attributes:
        primary_insight: Main synthesized conclusion
        supporting_insights: List of domain insights that support primary
        conflicts: Contradictions or disagreements between domains
        recommendations: Actionable recommendations based on synthesis
        confidence: Overall confidence in synthesis
        reasoning: Explanation of synthesis process
        requires_followup: Whether additional investigation is needed
    """

    primary_insight: str
    supporting_insights: List[DomainInsight]
    conflicts: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    confidence: float = 0.5
    reasoning: str = ""
    requires_followup: bool = False


class Synthesizer:
    """Synthesizes knowledge across multiple domains.

    The synthesizer:
    - Combines insights from different domains
    - Identifies patterns and relationships
    - Resolves conflicts between domain perspectives
    - Generates coherent, actionable conclusions

    Attributes:
        llm: LLM instance for synthesis
        verbose: Whether to log detailed synthesis process
    """

    def __init__(self, llm: LLM, verbose: bool = False):
        self.llm = llm
        self.verbose = verbose

    async def synthesize(
        self,
        task: str,
        insights: List[DomainInsight],
        context: Optional[str] = None,
    ) -> SynthesizedResult:
        """Synthesize insights from multiple domains.

        Args:
            task: Original task being addressed
            insights: Insights from various domains
            context: Optional additional context

        Returns:
            SynthesizedResult with combined conclusions
        """
        if not insights:
            return self._empty_synthesis(task)

        logger.info(f"Synthesizing {len(insights)} domain insights for: {task}")

        if len(insights) == 1:
            return self._single_domain_synthesis(task, insights[0], context)

        return await self._multi_domain_synthesis(task, insights, context)

    async def _multi_domain_synthesis(
        self,
        task: str,
        insights: List[DomainInsight],
        context: Optional[str],
    ) -> SynthesizedResult:
        """Synthesize when multiple domains provide insights.

        Args:
            task: Original task
            insights: Insights from multiple domains
            context: Optional additional context

        Returns:
            SynthesizedResult with combined insights
        """
        insights_text = self._format_insights(insights)
        context_info = f"\n\nContext: {context}\n" if context else ""

        prompt = f"""You are synthesizing insights from multiple domains to address a task.

Task: {task}{context_info}

Domain Insights:
{insights_text}

Analyze and synthesize these insights:
1. Identify common themes and patterns across domains
2. Note any contradictions or disagreements
3. Determine which insights are most relevant to the task
4. Form a coherent primary conclusion
5. Generate actionable recommendations
6. Assess overall confidence based on domain confidences

Respond as JSON:
{{
  "primary_insight": "Main synthesized conclusion",
  "supporting_insights": [
    {{"domain": "domain_name", "content": "insight", "relevance": 0.0-1.0}}
  ],
  "conflicts": ["conflict1", "conflict2"],
  "recommendations": ["recommendation1", "recommendation2"],
  "confidence": 0.0-1.0,
  "reasoning": "Explanation of synthesis process",
  "requires_followup": true/false
}}

Return ONLY JSON."""

        try:
            response = await self.llm.ask(
                messages=[{"role": "user", "content": prompt}],
                system_msgs=[
                    {
                        "role": "system",
                        "content": "You are a knowledge synthesis expert. Combine insights from multiple domains into coherent conclusions.",
                    }
                ],
            )

            if not response or not response.content:
                logger.warning("No valid synthesis response, creating fallback")
                return self._fallback_synthesis(task, insights)

            import json

            synthesis_data = json.loads(response.content)
            return self._parse_synthesis_data(synthesis_data)

        except Exception as e:
            logger.error(f"Multi-domain synthesis failed: {e}, using fallback")
            return self._fallback_synthesis(task, insights)

    def _single_domain_synthesis(
        self,
        task: str,
        insight: DomainInsight,
        context: Optional[str],
    ) -> SynthesizedResult:
        """Handle synthesis when only one domain provided insight.

        Args:
            task: Original task
            insight: Single domain insight
            context: Optional additional context

        Returns:
            SynthesizedResult with single domain insight
        """
        context_info = f"\n\nContext: {context}\n" if context else ""

        prompt = f"""Task: {task}{context_info}

Domain Insight:
Domain: {insight.domain.name}
Content: {insight.content}
Confidence: {insight.confidence}
Evidence: {insight.evidence}

Format this insight with:
1. A clear primary insight
2. Supporting details from the evidence
3. Applicable recommendations
4. Assessment of confidence

Respond as JSON:
{{
  "primary_insight": "insight",
  "supporting_insights": [],
  "conflicts": [],
  "recommendations": ["rec1", "rec2"],
  "confidence": 0.0-1.0,
  "reasoning": "explanation",
  "requires_followup": true/false
}}

Return ONLY JSON."""

        try:
            response = self.llm.ask(
                messages=[{"role": "user", "content": prompt}],
                system_msgs=[
                    {
                        "role": "system",
                        "content": "You are an expert at organizing and presenting insights clearly.",
                    }
                ],
            )

            if response and response.content:
                import json

                synthesis_data = json.loads(response.content)
                return self._parse_synthesis_data(synthesis_data)

        except Exception as e:
            logger.warning(f"Single domain synthesis formatting failed: {e}")

        return SynthesizedResult(
            primary_insight=insight.content,
            supporting_insights=[insight],
            recommendations=[],
            confidence=insight.confidence,
            reasoning=f"Insight from {insight.domain.name} domain",
            requires_followup=insight.confidence < 0.7,
        )

    def _parse_synthesis_data(self, data: Dict) -> SynthesizedResult:
        """Parse LLM synthesis response.

        Args:
            data: Parsed JSON from LLM

        Returns:
            Structured SynthesizedResult
        """
        supporting = data.get("supporting_insights", [])
        supporting_insights = []

        for item in supporting:
            if isinstance(item, dict):
                supporting_insights.append(
                    DomainInsight(
                        domain=item.get("domain", "Unknown"),
                        content=item.get("content", ""),
                        confidence=item.get("relevance", 0.5),
                    )
                )

        return SynthesizedResult(
            primary_insight=data.get("primary_insight", ""),
            supporting_insights=supporting_insights,
            conflicts=data.get("conflicts", []),
            recommendations=data.get("recommendations", []),
            confidence=data.get("confidence", 0.5),
            reasoning=data.get("reasoning", ""),
            requires_followup=data.get("requires_followup", False),
        )

    def _fallback_synthesis(
        self, task: str, insights: List[DomainInsight]
    ) -> SynthesizedResult:
        """Create fallback synthesis when LLM fails.

        Args:
            task: Original task
            insights: Available domain insights

        Returns:
            Simple SynthesizedResult
        """
        sorted_insights = sorted(
            insights, key=lambda i: i.confidence, reverse=True
        )

        primary = sorted_insights[0] if sorted_insights else insights[0]

        return SynthesizedResult(
            primary_insight=primary.content,
            supporting_insights=sorted_insights[1:],
            conflicts=[],
            recommendations=[],
            confidence=primary.confidence,
            reasoning=f"Fallback synthesis using {len(insights)} insights",
            requires_followup=True,
        )

    def _empty_synthesis(self, task: str) -> SynthesizedResult:
        """Handle case when no insights are provided.

        Args:
            task: Original task

        Returns:
            SynthesizedResult indicating need for more information
        """
        return SynthesizedResult(
            primary_insight=f"No insights available for task: {task}",
            supporting_insights=[],
            conflicts=[],
            recommendations=["Gather more information before proceeding"],
            confidence=0.0,
            reasoning="No domain insights provided for synthesis",
            requires_followup=True,
        )

    def _format_insights(self, insights: List[DomainInsight]) -> str:
        """Format insights for LLM prompt.

        Args:
            insights: List of domain insights

        Returns:
            Formatted string representation
        """
        lines = []
        for i, insight in enumerate(insights, 1):
            lines.append(
                f"{i}. Domain: {insight.domain.name}\n"
                f"   Content: {insight.content}\n"
                f"   Confidence: {insight.confidence:.2f}\n"
                f"   Evidence: {insight.evidence or 'None'}\n"
            )

            if insight.dependencies:
                lines.append(f"   Depends on: {', '.join(insight.dependencies)}\n")

        return "\n".join(lines)

    async def detect_conflicts(
        self, insights: List[DomainInsight]
    ) -> List[Dict[str, Any]]:
        """Detect conflicts between domain insights.

        Args:
            insights: List of insights to check

        Returns:
            List of conflict descriptions
        """
        if len(insights) < 2:
            return []

        insights_text = "\n".join(
            f"- {i.domain.name}: {i.content}"
            for i in insights
        )

        prompt = f"""Analyze these domain insights for conflicts or contradictions:

{insights_text}

Identify:
1. Direct contradictions between insights
2. Areas where domains disagree
3. Potential incompatibilities

Respond as JSON:
{{
  "conflicts": [
    {{"domains": ["domain1", "domain2"], "issue": "description of conflict"}}
  ]
}}

Return ONLY JSON."""

        try:
            response = await self.llm.ask(
                messages=[{"role": "user", "content": prompt}],
                system_msgs=[
                    {
                        "role": "system",
                        "content": "You are an expert at identifying logical inconsistencies.",
                    }
                ],
            )

            if response and response.content:
                import json

                data = json.loads(response.content)
                return data.get("conflicts", [])

        except Exception as e:
            logger.warning(f"Conflict detection failed: {e}")

        return []

    async def integrate_new_insight(
        self,
        existing_result: SynthesizedResult,
        new_insight: DomainInsight,
    ) -> SynthesizedResult:
        """Integrate a new insight into existing synthesis.

        Args:
            existing_result: Current synthesis result
            new_insight: New insight to integrate

        Returns:
            Updated SynthesizedResult
        """
        prompt = f"""Integrate a new insight into existing synthesis.

Existing Synthesis:
Primary Insight: {existing_result.primary_insight}
Confidence: {existing_result.confidence}
Recommendations: {', '.join(existing_result.recommendations)}

New Insight:
Domain: {new_insight.domain.name}
Content: {new_insight.content}
Confidence: {new_insight.confidence}

Update the synthesis to:
1. Incorporate new insight appropriately
2. Adjust primary insight if needed
3. Update recommendations
4. Recalculate overall confidence
5. Note any new conflicts

Respond as JSON (same format as before):
{{
  "primary_insight": "...",
  "supporting_insights": [],
  "conflicts": [],
  "recommendations": [],
  "confidence": 0.0-1.0,
  "reasoning": "...",
  "requires_followup": true/false
}}

Return ONLY JSON."""

        try:
            response = await self.llm.ask(
                messages=[{"role": "user", "content": prompt}],
                system_msgs=[
                    {
                        "role": "system",
                        "content": "You are an expert at evolving conclusions with new information.",
                    }
                ],
            )

            if response and response.content:
                import json

                synthesis_data = json.loads(response.content)
                return self._parse_synthesis_data(synthesis_data)

        except Exception as e:
            logger.warning(f"Insight integration failed: {e}")

        existing_result.supporting_insights.append(new_insight)

        if new_insight.confidence > existing_result.confidence:
            new_result = existing_result.copy(
                update={
                    "primary_insight": new_insight.content,
                    "confidence": (
                        existing_result.confidence + new_insight.confidence
                    )
                    / 2,
                }
            )
            return new_result

        return existing_result
