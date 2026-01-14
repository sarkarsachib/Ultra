"""Context-aware reasoning with domain knowledge for Ultra agents."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.domain.registry import Domain
from app.llm import LLM
from app.logger import logger

import json


@dataclass
class ReasoningContext:
    """Context for a reasoning operation.

    Attributes:
        task: Current task or question
        domain: Active domain for reasoning
        previous_steps: List of previous reasoning steps
        available_tools: Tools that can be used
        constraints: Any constraints or limitations
        goal: Specific goal for this reasoning step
    """

    task: str
    domain: Optional[Domain]
    previous_steps: List[str] = None
    available_tools: List[str] = None
    constraints: List[str] = None
    goal: Optional[str] = None

    def __post_init__(self):
        if self.previous_steps is None:
            self.previous_steps = []
        if self.available_tools is None:
            self.available_tools = []
        if self.constraints is None:
            self.constraints = []


@dataclass
class ReasoningStep:
    """Represents a single reasoning step.

    Attributes:
        thought: The reasoning thought
        action: Action to take based on thought
        tools_needed: Tools required for this step
        confidence: Confidence in this reasoning
        domain_influence: How domain knowledge influenced this step
    """

    thought: str
    action: str
    tools_needed: List[str] = None
    confidence: float = 0.5
    domain_influence: str = ""

    def __post_init__(self):
        if self.tools_needed is None:
            self.tools_needed = []


@dataclass
class ReasoningResult:
    """Result of a reasoning operation.

    Attributes:
        steps: List of reasoning steps taken
        final_action: Action to execute
        selected_tools: Tools selected for execution
        confidence: Overall confidence in reasoning
        explanation: Explanation of reasoning process
        requires_planning: Whether complex task requires formal planning
    """

    steps: List[ReasoningStep]
    final_action: str
    selected_tools: List[str]
    confidence: float
    explanation: str
    requires_planning: bool = False


class Reasoner:
    """Performs context-aware reasoning with domain knowledge.

    The reasoner:
    - Applies domain-specific reasoning patterns
    - Considers task context and history
    - Selects appropriate tools for the situation
    - Adapts reasoning based on available resources

    Attributes:
        llm: LLM instance for reasoning
        verbose: Whether to log detailed reasoning process
    """

    def __init__(self, llm: LLM, verbose: bool = False):
        self.llm = llm
        self.verbose = verbose

    async def reason(
        self,
        context: ReasoningContext,
        domain: Optional[Domain] = None,
    ) -> ReasoningResult:
        """Perform reasoning on the given context.

        Args:
            context: Reasoning context with task and constraints
            domain: Optional domain to guide reasoning

        Returns:
            ReasoningResult with selected action and tools
        """
        logger.info(f"Reasoning on task: {context.task}")

        if domain:
            return await self._reason_with_domain(context, domain)
        return await self._reason_general(context)

    async def _reason_with_domain(
        self, context: ReasoningContext, domain: Domain
    ) -> ReasoningResult:
        """Reason with domain-specific knowledge.

        Args:
            context: Reasoning context
            domain: Domain to apply reasoning pattern

        Returns:
            Domain-influenced reasoning result
        """
        pattern_instructions = self._get_pattern_instructions(domain)

        previous_context = ""
        if context.previous_steps:
            previous_context = (
                "\n\nPrevious steps taken:\n"
                + "\n".join(f"- {step}" for step in context.previous_steps)
            )

        tools_context = ""
        if context.available_tools:
            tools_context = f"\n\nAvailable tools: {', '.join(context.available_tools)}"

        constraints_context = ""
        if context.constraints:
            constraints_context = (
                "\n\nConstraints:\n" + "\n".join(f"- {c}" for c in context.constraints)
            )

        goal_context = f"\n\nGoal: {context.goal}" if context.goal else ""

        prompt = f"""You are reasoning about a task in the {domain.name} domain.

{pattern_instructions}

Task: {context.task}{goal_context}{previous_context}{tools_context}{constraints_context}

Provide your reasoning as a JSON object:
{{
  "thoughts": [
    {{
      "thought": "Your reasoning",
      "action": "what to do next",
      "tools_needed": ["tool1", "tool2"],
      "confidence": 0.0-1.0,
      "domain_influence": "how domain knowledge influenced this"
    }}
  ],
  "final_action": "primary action to take",
  "selected_tools": ["tool1", "tool2"],
  "confidence": 0.0-1.0,
  "explanation": "summary of your reasoning",
  "requires_planning": true/false
}}

Return ONLY the JSON, no other text."""

        try:
            response = await self.llm.ask(
                messages=[{"role": "user", "content": prompt}],
                system_msgs=[
                    {
                        "role": "system",
                        "content": f"You are an expert in {domain.description}. Provide clear, structured reasoning.",
                    }
                ],
            )

            if not response or not response.content:
                return self._fallback_reasoning(context)

            import json

            reasoning_data = json.loads(response.content)
            return self._parse_reasoning_data(reasoning_data)

        except Exception as e:
            logger.error(f"Domain reasoning failed: {e}, using fallback")
            return self._fallback_reasoning(context)

    async def _reason_general(
        self, context: ReasoningContext
    ) -> ReasoningResult:
        """Reason without specific domain guidance.

        Args:
            context: Reasoning context

        Returns:
            General reasoning result
        """
        previous_context = ""
        if context.previous_steps:
            previous_context = (
                "\n\nPrevious steps:\n"
                + "\n".join(f"- {step}" for step in context.previous_steps)
            )

        tools_context = ""
        if context.available_tools:
            tools_context = (
                "\n\nAvailable tools: " + ", ".join(context.available_tools)
            )

        prompt = f"""Task: {context.task}{previous_context}{tools_context}

Provide your reasoning as JSON:
{{
  "thoughts": [
    {{
      "thought": "your reasoning",
      "action": "next action",
      "tools_needed": [],
      "confidence": 0.0-1.0,
      "domain_influence": "general reasoning"
    }}
  ],
  "final_action": "action to take",
  "selected_tools": [],
  "confidence": 0.0-1.0,
  "explanation": "summary",
  "requires_planning": false
}}

Return ONLY JSON."""

        try:
            response = await self.llm.ask(
                messages=[{"role": "user", "content": prompt}],
                system_msgs=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant. Provide clear, structured reasoning.",
                    }
                ],
            )

            if response and response.content:
                import json

                reasoning_data = json.loads(response.content)
                return self._parse_reasoning_data(reasoning_data)

        except Exception as e:
            logger.error(f"General reasoning failed: {e}")

        return self._fallback_reasoning(context)

    def _parse_reasoning_data(self, data: Dict) -> ReasoningResult:
        """Parse LLM reasoning response.

        Args:
            data: Parsed JSON from LLM

        Returns:
            Structured ReasoningResult
        """
        steps_data = data.get("thoughts", [])
        steps = []

        for step_data in steps_data:
            step = ReasoningStep(
                thought=step_data.get("thought", ""),
                action=step_data.get("action", ""),
                tools_needed=step_data.get("tools_needed", []),
                confidence=step_data.get("confidence", 0.5),
                domain_influence=step_data.get("domain_influence", ""),
            )
            steps.append(step)

        return ReasoningResult(
            steps=steps,
            final_action=data.get("final_action", ""),
            selected_tools=data.get("selected_tools", []),
            confidence=data.get("confidence", 0.5),
            explanation=data.get("explanation", ""),
            requires_planning=data.get("requires_planning", False),
        )

    def _fallback_reasoning(self, context: ReasoningContext) -> ReasoningResult:
        """Provide simple fallback reasoning when LLM fails.

        Args:
            context: Original reasoning context

        Returns:
            Simple ReasoningResult
        """
        step = ReasoningStep(
            thought=f"Need to complete task: {context.task}",
            action="execute_task",
            confidence=0.4,
            domain_influence="fallback reasoning",
        )

        return ReasoningResult(
            steps=[step],
            final_action="proceed with task",
            selected_tools=[],
            confidence=0.4,
            explanation="Fallback reasoning due to LLM failure",
            requires_planning=False,
        )

    def _get_pattern_instructions(self, domain: Domain) -> str:
        """Get reasoning pattern instructions for a domain.

        Args:
            domain: Domain to get pattern for

        Returns:
            Instructions string for the domain's reasoning pattern
        """
        patterns = {
            "structured_planning": "Plan your approach systematically before executing. Break down complex problems and consider multiple solutions.",
            "exploratory": "Explore the data iteratively. Form hypotheses and test them. Look for patterns and insights.",
            "iterative_exploration": "Gather information iteratively. Refine your understanding as you learn more. Consider multiple perspectives.",
            "action_sequence": "Think in terms of concrete actions to take. Plan the sequence of interactions carefully.",
            "hierarchical_decomposition": "Break down the task hierarchically. Start with high-level structure, then dive into details.",
            "react": "Think clearly about the immediate situation. Respond appropriately and adapt based on feedback.",
        }

        return patterns.get(
            domain.reasoning_pattern,
            "Think clearly and systematically about the task at hand.",
        )

    async def evaluate_alternative(
        self,
        context: ReasoningContext,
        proposed_action: str,
        alternatives: List[str],
    ) -> Dict[str, float]:
        """Evaluate alternative actions and score them.

        Args:
            context: Reasoning context
            proposed_action: Currently considered action
            alternatives: List of alternative actions

        Returns:
            Dict mapping action to confidence score
        """
        prompt = f"""Evaluate the following actions for this task:

Task: {context.task}
Proposed Action: {proposed_action}
Alternatives:
{chr(10).join(f'- {alt}' for alt in alternatives)}

Score each action from 0.0 to 1.0 based on:
- Appropriateness for the task
- Likelihood of success
- Efficiency
- Risk

Respond as JSON: {{"action": score}}"""

        try:
            response = await self.llm.ask(
                messages=[{"role": "user", "content": prompt}],
                system_msgs=[
                    {"role": "system", "content": "You are an evaluator. Always respond with valid JSON."}
                ],
            )

            if response and response.content:
                import json

                scores = json.loads(response.content)
                return scores

        except Exception as e:
            logger.warning(f"Action evaluation failed: {e}")

        fallback_scores = {proposed_action: 0.5}
        fallback_scores.update({alt: 0.4 for alt in alternatives})
        return fallback_scores
