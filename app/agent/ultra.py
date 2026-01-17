"""Ultra Agent - Generalist multi-domain reasoning engine."""

import asyncio
from typing import Any, Dict, List, Optional

from pydantic import Field, model_validator

from app.agent.base import BaseAgent
from app.domain import (
    CODE_DEVELOPMENT,
    DATA_ANALYSIS,
    PLANNING,
    PREDEFINED_DOMAINS,
    RESEARCH,
    WEB_SCRAPING,
    DomainDetector,
    DomainRegistry,
)
from app.domain.registry import Domain
from app.reasoning import Executor, Planner, Reasoner, Synthesizer
from app.reasoning.planner import ExecutionPlan
from app.reasoning.schema import Plan
from app.reasoning.reasoner import ReasoningContext, ReasoningResult
from app.schema import AgentState, Message
from app.tool import ToolCollection
from app.tool.dynamic_selector import DynamicSelector


class UltraAgent(BaseAgent):
    """Generalist multi-domain reasoning agent with adaptive tool selection.

    The UltraAgent:
    - Automatically detects task domains
    - Uses layered reasoning (Plan → Reason → Execute → Synthesize)
    - Dynamically selects tools based on domain and context
    - Synthesizes knowledge across domains for complex tasks
    - Adapts reasoning strategy per domain
    - Handles execution with error recovery

    Attributes:
        name: Agent identifier
        description: Agent description
        domain_registry: Registry of available domains
        domain_detector: Detects domains for tasks
        planner: Creates execution plans
        reasoner: Performs domain-aware reasoning
        executor: Executes tools with error handling
        synthesizer: Combines cross-domain insights
        tool_selector: Intelligently selects tools
        available_tools: Tools available to the agent
        primary_domain: Currently active primary domain
        secondary_domains: Additional active domains
        current_plan: Execution plan if in progress
        verbose: Whether to log detailed operations
    """

    name: str = "Ultra"
    description: str = (
        "Generalist multi-domain reasoning engine with adaptive tool selection "
        "and layered reasoning capabilities"
    )

    domain_registry: DomainRegistry = Field(default_factory=DomainRegistry)
    domain_detector: Optional[DomainDetector] = None
    planner: Optional[Planner] = None
    reasoner: Optional[Reasoner] = None
    executor: Optional[Executor] = None
    synthesizer: Optional[Synthesizer] = None
    tool_selector: Optional[DynamicSelector] = None

    available_tools: ToolCollection = Field(default_factory=ToolCollection)
    primary_domain: Optional[Domain] = None
    secondary_domains: List[Domain] = Field(default_factory=list)
    current_plan: Optional[ExecutionPlan] = None
    enhanced_plan: Optional[Plan] = None
    execution_strategy: str = "balanced"

    verbose: bool = False
    max_steps: int = 20

    system_prompt: Optional[str] = Field(
        None,
        description="System prompt for Ultra agent reasoning",
    )
    default_system_prompt: str = """You are Ultra, a generalist multi-domain reasoning agent.

Your capabilities:
- Analyze tasks and detect relevant domains automatically
- Apply appropriate reasoning patterns for each domain
- Select and use tools intelligently based on domain requirements
- Combine insights from multiple domains when beneficial
- Adapt your approach based on task complexity and context

Available reasoning patterns:
- Structured planning: For complex, multi-step tasks
- Exploratory analysis: For data-driven tasks
- Iterative exploration: For research tasks
- Action sequences: For web/browser automation
- Hierarchical decomposition: For planning tasks
- Reactive: For general assistance

Always:
1. Understand the task thoroughly before acting
2. Use the most appropriate tools for the domain
3. Provide clear reasoning for your decisions
4. Synthesize findings when multiple domains contribute
5. Handle errors gracefully with recovery strategies"""

    @model_validator(mode="after")
    def initialize_components(self) -> "UltraAgent":
        """Initialize all Ultra agent components."""
        if not self.llm:
            raise ValueError("LLM instance is required")

        self.domain_registry.register_multiple(*PREDEFINED_DOMAINS)

        self.domain_detector = DomainDetector(
            registry=self.domain_registry, llm=self.llm, use_llm_detection=True
        )
        self.planner = Planner(llm=self.llm, verbose=self.verbose)
        self.reasoner = Reasoner(llm=self.llm, verbose=self.verbose)
        self.executor = Executor(
            tools=self.available_tools, max_retries=2, verbose=self.verbose
        )
        self.synthesizer = Synthesizer(llm=self.llm, verbose=self.verbose)
        self.tool_selector = DynamicSelector(
            tools=self.available_tools, verbose=self.verbose
        )

        if not self.system_prompt:
            self.system_prompt = self.default_system_prompt

        return self

    async def run(self, request: Optional[str] = None) -> str:
        """Run Ultra agent with layered reasoning.

        Args:
            request: Optional initial user request

        Returns:
            String summarizing execution results
        """
        if self.state != AgentState.IDLE:
            raise RuntimeError(f"Cannot run agent from state: {self.state}")

        if request:
            self.update_memory("user", request)

        results: List[str] = []

        async with self.state_context(AgentState.RUNNING):
            await self._initialize_run()

            while self.current_step < self.max_steps and self.state != AgentState.FINISHED:
                self.current_step += 1

                if self.verbose:
                    self.update_memory(
                        "system",
                        f"Ultra agent - Step {self.current_step}/{self.max_steps}",
                    )

                step_result = await self.step()
                results.append(f"Step {self.current_step}: {step_result}")

                if self.is_stuck():
                    self.handle_stuck_state()

            if self.current_step >= self.max_steps:
                results.append(f"Terminated: Reached max steps ({self.max_steps})")

        final_result = await self._synthesize_final_result()
        results.append(f"\nFinal Result:\n{final_result}")

        self.current_step = 0
        self.state = AgentState.IDLE

        return "\n".join(results)

    def _initialize_run(self) -> None:
        """Initialize execution run with domain detection and simple setup."""
        if not self.memory.messages:
            return

        last_user_msg = next(
            (msg for msg in reversed(self.memory.messages) if msg.role == "user"),
            None,
        )

        if not last_user_msg:
            return

        task = last_user_msg.content

        if self.verbose:
            self.update_memory(
                "system", f"Analyzing task for domain detection: {task[:100]}..."
            )

        import asyncio
        loop = asyncio.get_event_loop()
        detected = loop.run_until_complete(
            self.domain_detector.detect(
                task,
                available_tools=self.tool_selector.get_all_tool_names(),
            )
        )

        if detected:
            self.primary_domain = detected[0][0] if len(detected) > 0 else None
            self.secondary_domains = [d for d, _ in detected[1:5]]

            if self.verbose:
                domains_str = ", ".join(
                    [f"{d[0].name} ({d[1]:.2f})" for d in detected[:3]]
                )
                self.update_memory(
                    "system", f"Detected domains: {domains_str}"
                )

    async def _create_enhanced_plan(self) -> None:
        """Create enhanced plan for task execution."""
        if not self.memory.messages:
            return

        last_user_msg = next(
            (msg for msg in reversed(self.memory.messages) if msg.role == "user"),
            None,
        )

        if not last_user_msg:
            return

        task = last_user_msg.content

        if self.verbose:
            self.update_memory(
                "system", f"Generating enhanced plan for task: {task[:100]}..."
            )

        try:
            # Generate enhanced plan with all new capabilities
            self.enhanced_plan = await self.planner.plan_task(
                task=task,
                primary_domain=self.primary_domain,
                available_tools=self.tool_selector.get_all_tool_names()
            )

            # Apply the enhanced planning results
            self.max_steps = self.enhanced_plan.recommended_steps
            self.execution_strategy = self.enhanced_plan.execution_strategy.value

            # Inject knowledge context into system memory
            if self.enhanced_plan.knowledge_context:
                self.update_memory("system", self.enhanced_plan.knowledge_context)

            # Log plan details
            if self.verbose:
                self.update_memory("system", f"\n{self.enhanced_plan.summary()}")

                # Warn about risks
                if self.enhanced_plan.risks.overall_risk_score > 0.5:
                    risk_warning = f"⚠️ Risk Assessment:\n{self.enhanced_plan.risks.summary()}"
                    self.update_memory("system", risk_warning)

                # Set execution strategy
                strategy_msg = f"Execution Strategy: {self.execution_strategy.upper()}"
                self.update_memory("system", strategy_msg)

        except Exception as e:
            logger.warning(f"Enhanced planning failed: {e}, falling back to simple planning")
            
            # Fallback to legacy planning
            self.current_plan = await self.planner.create_plan(
                task, self.primary_domain
            )

            if self.verbose:
                self.update_memory("system", f"\n{self.current_plan.get_summary()}")

    async def step(self) -> str:
        """Execute a single reasoning step."""
        current_task = self._get_current_task()

        if not current_task:
            return "No task to process"

        reasoning_context = ReasoningContext(
            task=current_task,
            domain=self.primary_domain,
            available_tools=self.tool_selector.get_all_tool_names(),
            previous_steps=self._get_previous_thoughts(),
        )

        reasoning_result = await self.reasoner.reason(reasoning_context, self.primary_domain)

        # Use enhanced plan if available
        if self.enhanced_plan and not self.current_plan:
            # Create legacy plan from enhanced plan for backward compatibility
            self.current_plan = ExecutionPlan(
                task=self.enhanced_plan.original_task,
                steps=[
                    PlanStep(
                        step_id=f"step_{i+1}",
                        description=step.description,
                        action=step.action,
                        parameters=step.parameters,
                        dependencies=step.dependencies,
                        domain=self.primary_domain,
                        estimated_difficulty=step.estimated_difficulty,
                    )
                    for i, step in enumerate(self.enhanced_plan.subtasks)
                ],
                primary_domain=self.primary_domain,
                reasoning=self.enhanced_plan.complexity.reasoning_type,
            )

        selected_tool = await self.tool_selector.select(
            current_task, self.primary_domain
        )

        execution_result = await self.executor.execute(
            tool_name=selected_tool.tool_name,
            parameters=reasoning_result.selected_tools[0] if reasoning_result.selected_tools else {},
            action_description=reasoning_result.final_action,
        )

        tool_output = str(execution_result.output) if execution_result.success else str(execution_result.error)

        if self.secondary_domains and execution_result.success:
            await self._synthesize_cross_domain(insight=tool_output)

        if self.current_plan:
            self._update_plan_status(execution_result)

        return tool_output

    async def _synthesize_cross_domain(self, insight: str) -> None:
        """Synthesize insight across multiple domains.

        Args:
            insight: Output from primary domain execution
        """
        from app.reasoning.synthesizer import DomainInsight

        insights = []

        if self.primary_domain:
            insights.append(
                DomainInsight(
                    domain=self.primary_domain,
                    content=insight,
                    confidence=0.7,
                    evidence="Primary domain analysis",
                )
            )

        for domain in self.secondary_domains[:2]:
            insights.append(
                DomainInsight(
                    domain=domain,
                    content=f"Secondary domain {domain.name} context available",
                    confidence=0.3,
                    evidence="Secondary domain perspective",
                )
            )

        if len(insights) > 1:
            synthesis_result = await self.synthesizer.synthesize(
                task=self._get_current_task(), insights=insights
            )

            if synthesis_result.confidence > 0.5:
                if self.verbose:
                    self.update_memory(
                        "system",
                        f"Cross-domain synthesis: {synthesis_result.primary_insight}",
                    )

    def _update_plan_status(self, execution_result) -> None:
        """Update execution plan based on result.

        Args:
            execution_result: Result from executing an action
        """
        if not self.current_plan:
            return

        ready_steps = self.current_plan.get_ready_steps(
            completed=self._get_completed_steps()
        )

        for step in ready_steps[:1]:
            if execution_result.success:
                step.mark_complete(execution_result.output)
            else:
                step.mark_failed(str(execution_result.error))

        if self.current_plan.is_complete():
            if self.verbose:
                self.update_memory("system", "Execution plan completed successfully")
            self.state = AgentState.FINISHED

        elif self.current_plan.has_failed():
            if self.verbose:
                self.update_memory(
                    "system",
                    f"Plan step failed, considering refinement: {execution_result.error}",
                )

            failed_step = next(
                (
                    s
                    for s in self.current_plan.steps
                    if s.status == "failed"
                ),
                None,
            )

            if failed_step:
                import asyncio
                loop = asyncio.get_event_loop()
                self.current_plan = loop.run_until_complete(
                    self.planner.refine_plan(
                        self.current_plan, str(execution_result.error), failed_step
                    )
                )

    async def _synthesize_final_result(self) -> str:
        """Synthesize final result from execution.

        Returns:
            String with final synthesized result
        """
        assistant_messages = [
            msg for msg in self.memory.messages if msg.role == "assistant"
        ]

        if not assistant_messages:
            return "No results generated"

        last_assistant = assistant_messages[-1]

        if self.secondary_domains:
            from app.reasoning.synthesizer import DomainInsight

            insights = [
                DomainInsight(
                    domain=self.primary_domain or PREDEFINED_DOMAINS[-1],
                    content=last_assistant.content,
                    confidence=0.8,
                )
            ]

            synthesis = await self.synthesizer.synthesize(
                task=self._get_current_task(), insights=insights
            )

            if synthesis.confidence > 0.6 and synthesis.recommendations:
                return f"{last_assistant.content}\n\nRecommendations:\n{chr(10).join(f'- {r}' for r in synthesis.recommendations)}"

        return last_assistant.content

    def _get_current_task(self) -> str:
        """Get the current task from memory.

        Returns:
            String representation of current task
        """
        user_messages = [
            msg for msg in self.memory.messages if msg.role == "user"
        ]

        if not user_messages:
            return ""

        return user_messages[-1].content

    def _get_previous_thoughts(self) -> List[str]:
        """Get previous reasoning thoughts from memory.

        Returns:
            List of reasoning thoughts
        """
        thoughts = []

        for msg in self.memory.messages[-5:]:
            if msg.role == "assistant" and msg.content:
                thoughts.append(msg.content)

        return thoughts

    def _get_completed_steps(self) -> set:
        """Get set of completed step IDs from current plan.

        Returns:
            Set of step IDs that are completed
        """
        if not self.current_plan:
            return set()

        return {
            step.step_id for step in self.current_plan.steps if step.status == "completed"
        }

    async def cleanup(self) -> None:
        """Clean up Ultra agent resources."""
        if self.verbose:
            self.update_memory("system", "Cleaning up Ultra agent resources...")

        if self.executor:
            stats = self.executor.get_stats()
            if stats:
                self.update_memory(
                    "system",
                    f"Execution statistics: {stats}",
                )

    def set_domains(
        self, primary: Optional[Domain], *secondary: Domain
    ) -> None:
        """Manually set active domains.

        Useful for overriding auto-detection or testing.

        Args:
            primary: Primary domain to use
            *secondary: Optional secondary domains
        """
        self.primary_domain = primary
        self.secondary_domains = list(secondary)

        if self.verbose:
            domains_str = primary.name if primary else "None"
            if secondary:
                domains_str += f", {[d.name for d in secondary]}"
            self.update_memory(
                "system", f"Domains set to: {domains_str}"
            )

    def add_tool(self, tool_name: str) -> bool:
        """Add a tool to the agent's tool collection.

        Args:
            tool_name: Name of tool to add

        Returns:
            True if tool was added, False otherwise
        """
        if tool_name in self.available_tools.tool_map:
            if self.verbose:
                self.update_memory("system", f"Tool {tool_name} already available")
            return False

        if tool_name in self.tool_selector.tool_metadata:
            self.tool_selector.add_tool(tool_name, self.tool_selector.get_metadata(tool_name))
            return True

        return False

    def get_active_domains(self) -> List[Domain]:
        """Get currently active domains.

        Returns:
            List of active domains including primary and secondary
        """
        domains = []

        if self.primary_domain:
            domains.append(self.primary_domain)

        domains.extend(self.secondary_domains)

        return domains

    async def analyze_task_complexity(self, task: str) -> Dict[str, Any]:
        """Analyze task complexity to inform strategy.

        Args:
            task: Task description to analyze

        Returns:
            Dict with complexity metrics
        """
        prompt = f"""Analyze the complexity of this task:

Task: {task}

Provide a JSON response with:
{{
  "complexity_level": 1-5,
  "estimated_steps": number,
  "requires_multiple_domains": true/false,
  "primary_domain_guess": "domain_name",
  "reasoning": "explanation"
}}

Return ONLY JSON."""

        try:
            response = await self.llm.ask(
                messages=[{"role": "user", "content": prompt}],
                system_msgs=[
                    {"role": "system", "content": "You are a task analysis expert."}
                ],
            )

            if response and response.content:
                import json

                return json.loads(response.content)

        except Exception as e:
            if self.verbose:
                self.update_memory("system", f"Complexity analysis failed: {e}")

            return {
                "complexity_level": 3,
                "estimated_steps": 5,
                "requires_multiple_domains": False,
                "primary_domain_guess": "GENERAL",
                "reasoning": "Default complexity estimate",
            }
