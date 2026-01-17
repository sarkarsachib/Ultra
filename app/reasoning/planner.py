"""Multi-step task planning and decomposition for Ultra agents."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.domain.registry import Domain
from app.logger import logger
from app.llm import LLM
from app.schema import Message
from app.reasoning.schema import (
    Plan,
    ExecutionStrategy,
    ComplexityAnalysis,
    RiskAssessment,
    TaskNode,
    SubtaskDecomposition,
)
from app.reasoning.dependency_analyzer import DependencyAnalyzer
from app.reasoning.complexity_analyzer import ComplexityAnalyzer
from app.reasoning.step_budgeter import StepBudgeter
from app.reasoning.risk_assessor import RiskAssessor
from app.reasoning.context_injector import ContextInjector

import json


@dataclass
class PlanStep:
    """Represents a single step in an execution plan.

    Attributes:
        step_id: Unique identifier for this step
        description: Human-readable description of the step
        action: Type of action to perform (e.g., "execute_tool", "analyze")
        parameters: Parameters needed for this step
        dependencies: List of step_ids this step depends on
        domain: Domain this step primarily operates in
        estimated_difficulty: Subjective difficulty rating (1-5)
        confidence: Confidence score for this step (0.0-1.0)
        status: Current status of the step
        result: Output/result from executing this step
    """

    step_id: str
    description: str
    action: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    domain: Optional[Domain] = None
    estimated_difficulty: int = 3
    confidence: float = 0.5
    status: str = "pending"
    result: Optional[Any] = None

    def is_ready(self, completed_steps: set) -> bool:
        """Check if this step can be executed.

        Args:
            completed_steps: Set of step_ids that have been completed

        Returns:
            True if all dependencies are satisfied
        """
        return all(dep in completed_steps for dep in self.dependencies)

    def mark_complete(self, result: Any = None) -> None:
        """Mark this step as completed.

        Args:
            result: Optional result from executing the step
        """
        self.status = "completed"
        self.result = result

    def mark_failed(self, error: str = None) -> None:
        """Mark this step as failed.

        Args:
            error: Optional error message
        """
        self.status = "failed"
        self.result = error


@dataclass
class ExecutionPlan:
    """Represents a complete execution plan for a task.

    Attributes:
        task: Original task description
        steps: List of PlanStep objects
        primary_domain: Main domain for the task
        secondary_domains: Additional domains involved
        estimated_steps: Total number of steps
        estimated_difficulty: Overall difficulty estimate (1-5)
        reasoning: Explanation of why this plan was chosen
    """

    task: str
    steps: List[PlanStep]
    primary_domain: Optional[Domain] = None
    secondary_domains: List[Domain] = field(default_factory=list)
    estimated_steps: int = 0
    estimated_difficulty: int = 3
    reasoning: str = ""

    def __post_init__(self):
        self.estimated_steps = len(self.steps)
        if self.steps:
            self.estimated_difficulty = (
                sum(s.estimated_difficulty for s in self.steps) / len(self.steps)
            )

    def get_ready_steps(self, completed: set) -> List[PlanStep]:
        """Get steps that are ready to execute.

        Args:
            completed: Set of completed step_ids

        Returns:
            List of PlanStep objects with satisfied dependencies
        """
        return [step for step in self.steps if step.is_ready(completed)]

    def get_step_by_id(self, step_id: str) -> Optional[PlanStep]:
        """Retrieve a specific step by ID.

        Args:
            step_id: Step identifier to find

        Returns:
            PlanStep if found, None otherwise
        """
        for step in self.steps:
            if step.step_id == step_id:
                return step
        return None

    def is_complete(self) -> bool:
        """Check if all steps are completed.

        Returns:
            True if all steps have status "completed"
        """
        return all(step.status == "completed" for step in self.steps)

    def has_failed(self) -> bool:
        """Check if any step has failed.

        Returns:
            True if any step has status "failed"
        """
        return any(step.status == "failed" for step in self.steps)

    def get_summary(self) -> str:
        """Generate a human-readable summary of the plan.

        Returns:
            String describing the plan structure
        """
        lines = [
            f"Plan for: {self.task}",
            f"Primary Domain: {self.primary_domain.name if self.primary_domain else 'None'}",
            f"Total Steps: {self.estimated_steps}",
            f"Estimated Difficulty: {self.estimated_difficulty:.1f}/5.0",
            "\nSteps:",
        ]

        for i, step in enumerate(self.steps, 1):
            domain_name = step.domain.name if step.domain else "General"
            lines.append(
                f"  {i}. [{step.status}] {step.description} "
                f"(Domain: {domain_name}, Difficulty: {step.estimated_difficulty})"
            )

            if step.dependencies:
                lines.append(f"     Depends on: {', '.join(step.dependencies)}")

        return "\n".join(lines)


class Planner:
    """Creates and manages execution plans for complex tasks.

    The planner uses LLM-based reasoning to:
    - Decompose complex tasks into subtasks
    - Identify dependencies between steps
    - Estimate difficulty and required domains
    - Create structured, executable plans

    Attributes:
        llm: LLM instance for planning
        verbose: Whether to log detailed planning process
        dependency_analyzer: Analyzes task dependencies
        complexity_analyzer: Analyzes task complexity
        step_budgeter: Calculates adaptive step budgets
        risk_assessor: Assesses execution risks
        context_injector: Injects domain knowledge context
    """

    def __init__(self, llm: LLM, verbose: bool = False):
        self.llm = llm
        self.verbose = verbose
        self.dependency_analyzer = DependencyAnalyzer()
        self.complexity_analyzer = ComplexityAnalyzer()
        self.step_budgeter = StepBudgeter()
        self.risk_assessor = RiskAssessor()
        self.context_injector = ContextInjector()

    async def plan_task(
        self,
        task: str,
        primary_domain: Optional[Domain] = None,
        available_tools: Optional[List[str]] = None,
        context: Optional[str] = None
    ) -> Plan:
        """Generate comprehensive plan with all enhancements.
        
        This is the main entry point for the enhanced planning system.
        It orchestrates all planning components to create a complete Plan.
        
        Args:
            task: The original task description
            primary_domain: Optional primary domain for the task
            available_tools: List of available tool names
            context: Optional additional context
            
        Returns:
            Complete Plan with all analysis components
        """
        logger.info(f"Generating enhanced plan for: {task[:100]}...")
        
        if self.verbose:
            logger.info("Enhanced planning initiated")
            
        # 1. Detect domains (if not provided)
        domains = []
        if primary_domain:
            domains.append(primary_domain)
            
        # Domain detection would go here - for now use provided domain
        # In future integration, this would use DomainDetector
        
        # 2. Create basic execution plan via existing method
        execution_plan = await self.create_plan(task, primary_domain, context)
        
        # 3. Convert PlanSteps to TaskNodes for dependency analysis
        task_nodes = []
        for i, step in enumerate(execution_plan.steps):
            node = TaskNode(
                id=step.step_id,
                description=step.description,
                domain=step.domain.name if step.domain else "General",
                dependencies=step.dependencies.copy(),
                estimated_steps=max(1, step.estimated_difficulty),
                priority=1,
                parallelizable=self._is_parallelizable(step)
            )
            task_nodes.append(node)
            
        # 4. Build dependency graph
        decomposition = SubtaskDecomposition(
            subtasks=execution_plan.steps,
            reasoning=execution_plan.reasoning,
            confidence=0.7  # Default confidence
        )
        dag = self.dependency_analyzer.infer_dependencies(task_nodes)
        
        # 5. Analyze complexity
        complexity = self.complexity_analyzer.analyze(
            task=task,
            subtasks=decomposition,
            domains=domains,
            dag_override=dag
        )
        
        # 6. Assess risks
        risks = self.risk_assessor.assess(
            task=task,
            domains=domains,
            complexity=complexity,
            dag_override=dag,
            available_tools=available_tools or []
        )
        
        # 7. Calculate step budget
        steps = self.step_budgeter.calculate_budget(
            complexity_score=complexity.score,
            domain_count=len(domains),
            subtask_count=decomposition.task_count,
            has_research=complexity.requires_research,
            has_iteration=complexity.requires_iteration,
            risk_score=risks.overall_risk_score,
            has_uncertainty=complexity.score > 7
        )
        
        # 8. Inject context
        knowledge_context = await self.context_injector.inject(
            task=task,
            domains=domains,
            decomposition=decomposition,
            risks=risks.factors
        )
        
        # 9. Select execution strategy
        execution_strategy = self._select_execution_strategy(complexity, risks)
        
        # 10. Create final enhanced plan
        enhanced_plan = Plan(
            original_task=task,
            domains=domains,
            subtasks=execution_plan.steps,
            dependencies=dag,
            complexity=complexity,
            risks=risks,
            recommended_steps=steps,
            knowledge_context=knowledge_context,
            execution_strategy=execution_strategy,
            confidence=complexity.score / 10.0  # Confidence inverse to complexity
        )
        
        if self.verbose:
            logger.info(f"Enhanced plan complete: {enhanced_plan.summary()}")
            logger.info(f"Steps: {steps}, Complexity: {complexity.score:.1f}, Risk: {risks.overall_risk_score:.2f}")
            
        return enhanced_plan
    
    def _is_parallelizable(self, step: PlanStep) -> bool:
        """Determine if a step can be parallelized.
        
        Args:
            step: Plan step to evaluate
            
        Returns:
            True if step can potentially run in parallel
        """
        # For now, simple heuristic: steps without dependencies and that are analysis-heavy
        has_no_deps = len(step.dependencies) == 0
        is_analysis = "analyze" in step.description.lower() or "research" in step.description.lower()
        return has_no_deps and is_analysis
    
    def _select_execution_strategy(
        self, complexity: ComplexityAnalysis, risks: RiskAssessment
    ) -> ExecutionStrategy:
        """Select execution strategy based on complexity and risks.
        
        High risk (>0.7) -> CONSERVATIVE
        Simple (<4 complexity) -> DIRECT  
        Everything else -> BALANCED
        
        Args:
            complexity: Complexity analysis
            risks: Risk assessment
            
        Returns:
            Selected execution strategy
        """
        if risks.overall_risk_score > 0.7:
            if self.verbose:
                logger.info("Selecting CONSERVATIVE strategy due to high risk")
            return ExecutionStrategy.CONSERVATIVE
        elif complexity.score < 4:
            if self.verbose:
                logger.info("Selecting DIRECT strategy for simple task")
            return ExecutionStrategy.DIRECT
        else:
            if self.verbose:
                logger.info("Selecting BALANCED strategy")
            return ExecutionStrategy.BALANCED

    async def create_plan(
        self,
        task: str,
        primary_domain: Optional[Domain] = None,
        context: Optional[str] = None,
    ) -> ExecutionPlan:
        """Create an execution plan for a task.

        Args:
            task: Task description to plan for
            primary_domain: Optional primary domain for the task
            context: Optional additional context or constraints

        Returns:
            ExecutionPlan with decomposed steps
        """
        logger.info(f"Creating plan for task: {task}")

        domain_info = (
            f"Primary Domain: {primary_domain.name}\n"
            f"Domain Expertise: {', '.join(primary_domain.specialties[:3])}\n"
            if primary_domain
            else "No specific domain specified\n"
        )

        context_info = f"\nContext: {context}\n" if context else ""

        prompt = f"""You are an expert task planner. Create a detailed execution plan for the following task.

{domain_info}Task: {task}
{context_info}

Create a plan with these guidelines:
1. Break down the task into clear, sequential steps
2. Each step should be specific and actionable
3. Identify dependencies between steps
4. Consider what tools or actions each step requires
5. Estimate difficulty (1=very easy, 5=very hard) for each step
6. Provide a confidence score (0.0-1.0) for each step
7. Include a brief reasoning for the plan structure

Respond with a JSON object in this format:
{{
  "reasoning": "Explanation of your planning approach",
  "steps": [
    {{
      "description": "Step description",
      "action": "execute_tool|analyze|research|plan",
      "parameters": {{}},
      "dependencies": ["step_id1", "step_id2"],
      "estimated_difficulty": 1-5,
      "confidence": 0.0-1.0
    }}
  ]
}}

Important:
- The first step(s) should have no dependencies
- Steps can depend on multiple previous steps
- Dependencies should reference step descriptions or IDs
- Be realistic about what can be accomplished in each step
- Return ONLY the JSON, no other text"""

        try:
            response = await self.llm.ask(
                messages=[{"role": "user", "content": prompt}],
                system_msgs=[
                    {
                        "role": "system",
                        "content": "You are a structured task planner. Always respond with valid JSON only.",
                    }
                ],
            )

            if not response or not response.content:
                logger.warning("No valid response from planner, creating fallback plan")
                return self._create_fallback_plan(task, primary_domain)

            import json

            plan_data = json.loads(response.content)
            return self._parse_plan_data(plan_data, task, primary_domain)

        except Exception as e:
            logger.error(f"Plan creation failed: {e}, using fallback")
            return self._create_fallback_plan(task, primary_domain)

    def _parse_plan_data(
        self, plan_data: Dict, task: str, primary_domain: Optional[Domain]
    ) -> ExecutionPlan:
        """Parse LLM response into ExecutionPlan object.

        Args:
            plan_data: Parsed JSON from LLM
            task: Original task description
            primary_domain: Primary domain for the task

        Returns:
            Structured ExecutionPlan object
        """
        steps_data = plan_data.get("steps", [])
        reasoning = plan_data.get("reasoning", "")

        steps = []
        step_counter = 0

        for step_data in steps_data:
            step_counter += 1
            step_id = f"step_{step_counter}"

            dependencies = step_data.get("dependencies", [])

            if dependencies and isinstance(dependencies[0], int):
                dependencies = [f"step_{dep}" for dep in dependencies]

            step = PlanStep(
                step_id=step_id,
                description=step_data.get("description", f"Step {step_counter}"),
                action=step_data.get("action", "execute_tool"),
                parameters=step_data.get("parameters", {}),
                dependencies=dependencies,
                domain=primary_domain,
                estimated_difficulty=step_data.get("estimated_difficulty", 3),
                confidence=step_data.get("confidence", 0.5),
            )
            steps.append(step)

        if self.verbose:
            logger.info(f"Created plan with {len(steps)} steps")

        return ExecutionPlan(
            task=task,
            steps=steps,
            primary_domain=primary_domain,
            reasoning=reasoning,
        )

    def _create_fallback_plan(
        self, task: str, primary_domain: Optional[Domain]
    ) -> ExecutionPlan:
        """Create a simple fallback plan when LLM planning fails.

        Args:
            task: Task description
            primary_domain: Primary domain for the task

        Returns:
            Simple ExecutionPlan with single step
        """
        return ExecutionPlan(
            task=task,
            steps=[
                PlanStep(
                    step_id="step_1",
                    description=f"Complete the task: {task}",
                    action="execute_tool",
                    domain=primary_domain,
                    estimated_difficulty=3,
                    confidence=0.7,
                )
            ],
            primary_domain=primary_domain,
            reasoning="Fallback plan created due to planning failure",
        )

    async def refine_plan(
        self, plan: ExecutionPlan, feedback: str, failed_step: PlanStep
    ) -> ExecutionPlan:
        """Refine a plan based on execution feedback.

        Args:
            plan: Current execution plan
            feedback: Description of what went wrong
            failed_step: The step that failed

        Returns:
            Refined ExecutionPlan with updated steps
        """
        logger.info(f"Refining plan due to failure in step: {failed_step.step_id}")

        prompt = f"""A step in the execution plan has failed. Refine the plan.

Original Task: {plan.task}
Failed Step: {failed_step.step_id} - {failed_step.description}
Failure Reason: {feedback}

Current Plan Structure:
{plan.get_summary()}

Create a refined plan that:
1. Addresses the failure reason
2. May modify or replace the failed step
3. Maintains consistency with overall task
4. Preserves successful steps where possible

Respond with the same JSON format as before."""

        try:
            response = await self.llm.ask(
                messages=[{"role": "user", "content": prompt}],
                system_msgs=[
                    {
                        "role": "system",
                        "content": "You are a task planner. Always respond with valid JSON only.",
                    }
                ],
            )

            if response and response.content:
                import json

                plan_data = json.loads(response.content)
                return self._parse_plan_data(plan_data, plan.task, plan.primary_domain)

        except Exception as e:
            logger.warning(f"Plan refinement failed: {e}")

        plan_copy = ExecutionPlan(
            task=plan.task,
            steps=[
                PlanStep(
                    step_id=s.step_id,
                    description=s.description,
                    action=s.action,
                    parameters=s.parameters.copy(),
                    dependencies=s.dependencies.copy(),
                    domain=s.domain,
                    estimated_difficulty=s.estimated_difficulty,
                    confidence=max(s.confidence - 0.2, 0.1),
                )
                for s in plan.steps
                if s.step_id != failed_step.step_id
            ],
            primary_domain=plan.primary_domain,
            reasoning=f"Refined plan (removed failed step {failed_step.step_id})",
        )

        new_step = PlanStep(
            step_id=f"retry_{failed_step.step_id}",
            description=f"Alternative approach to: {failed_step.description}",
            action="execute_tool",
            domain=failed_step.domain,
            estimated_difficulty=min(failed_step.estimated_difficulty + 1, 5),
            confidence=0.6,
        )

        plan_copy.steps.append(new_step)
        return plan_copy
