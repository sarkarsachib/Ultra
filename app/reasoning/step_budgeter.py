"""Dynamic step budgeting based on task complexity and context."""

from typing import Optional

from app.reasoning.schema import ComplexityAnalysis
from app.logger import logger


class StepBudgeter:
    """Calculates adaptive step budgets based on various factors."""

    def __init__(self):
        # Base budget ranges by complexity tier
        self.base_budgets = {
            "SIMPLE": (5, 15),
            "MODERATE": (10, 30),
            "COMPLEX": (20, 50),
            "EXPERT": (40, 100),
        }

        # Multipliers for different factors
        self.domain_multiplier = 1.5  # Per additional domain
        self.research_multiplier = 1.5  # If research needed
        self.iteration_multiplier = 1.3  # If iteration expected
        self.risk_multiplier = 1.2  # Per 0.1 risk increase above threshold
        self.uncertainty_multiplier = 1.2  # If high uncertainty

        # Safety boundaries
        self.min_steps = 5
        self.max_steps = 100
        self.emergency_max = 150  # Absolute maximum

    def calculate_budget(
        self,
        complexity_score: float,
        domain_count: int,
        subtask_count: int,
        has_research: bool = False,
        has_iteration: bool = False,
        risk_score: float = 0.0,
        has_uncertainty: bool = False,
        base_budget: Optional[int] = None,
    ) -> int:
        """Calculate adaptive step budget for a task.

        Args:
            complexity_score: Overall complexity score (1-10)
            domain_count: Number of domains involved
            subtask_count: Number of subtasks in decomposition
            has_research: Whether research is required
            has_iteration: Whether iteration is expected
            risk_score: Overall risk score (0-1)
            has_uncertainty: Whether high uncertainty exists
            base_budget: Optional override for base budget

        Returns:
            Recommended step budget (capped for safety)
        """
        logger.info(
            f"Calculating step budget: complexity={complexity_score}, "
            f"domains={domain_count}, subtasks={subtask_count}"
        )

        # Determine base budget
        if base_budget is None:
            base_budget = self._get_base_budget(complexity_score)
            logger.debug(f"Base budget selected: {base_budget}")

        # Base: 1 step per subtask + overhead for synthesis
        base_value = subtask_count * 2 + 5
        adjusted_budget = max(base_budget, base_value)

        logger.debug(f"After base calculation: {adjusted_budget}")

        # Apply complexity multiplier (default 10 score = 2x multiplier)
        base_multiplier = complexity_score / 5.0  # 1.0 at score 5, varies from 0.2 to 2.0
        adjusted_budget = int(adjusted_budget * base_multiplier)

        logger.debug(f"After complexity multiplier ({base_multiplier:.2f}x): {adjusted_budget}")

        # Apply domain crossing overhead
        if domain_count > 1:
            domain_overhead = (domain_count - 1) * 3
            adjusted_budget += domain_overhead
            logger.debug(f"After domain overhead: {adjusted_budget} (+{domain_overhead})")

        # Apply research overhead
        if has_research:
            research_overhead = 10
            adjusted_budget += research_overhead
            logger.debug(f"After research overhead: {adjusted_budget} (+{research_overhead})")

        # Apply other factors
        adjusted_budget = self._apply_multipliers(
            adjusted_budget, has_research, has_iteration, risk_score, has_uncertainty, domain_count
        )

        # Apply final bounds
        final_budget = self._apply_bounds(adjusted_budget)

        logger.info(f"Final step budget: {final_budget} (from {adjusted_budget})")

        return final_budget

    def calculate_simple_budget(self, complexity_tier: str) -> int:
        """Simple budget calculation based on complexity tier.

        Args:
            complexity_tier: Complexity tier name

        Returns:
            Recommended step budget
        """
        min_budget, max_budget = self.base_budgets.get(complexity_tier, (10, 50))
        return min_budget

    def _get_base_budget(self, complexity_score: float) -> int:
        """Get base budget based on complexity score.

        Args:
            complexity_score: Complexity score (1-10)

        Returns:
            Base budget value
        """
        if complexity_score <= 3:  # SIMPLE
            return 10
        elif complexity_score <= 6:  # MODERATE
            return 20
        elif complexity_score <= 9:  # COMPLEX
            return 35
        else:  # EXPERT
            return 50

    def _apply_multipliers(
        self,
        budget: int,
        has_research: bool,
        has_iteration: bool,
        risk_score: float,
        has_uncertainty: bool,
        domain_count: int,
    ) -> int:
        """Apply various multipliers to the budget.

        Args:
            budget: Current budget value
            has_research: Whether research is required
            has_iteration: Whether iteration is expected
            risk_score: Overall risk score
            has_uncertainty: Whether high uncertainty exists
            domain_count: Number of domains

        Returns:
            Adjusted budget
        """
        original_budget = budget

        # Research multiplier
        if has_research:
            budget = int(budget * self.research_multiplier)
            logger.debug(f"Research multiplier ({self.research_multiplier}x): {budget}")

        # Iteration multiplier
        if has_iteration:
            budget = int(budget * self.iteration_multiplier)
            logger.debug(f"Iteration multiplier ({self.iteration_multiplier}x): {budget}")

        # Risk multiplier
        if risk_score > 0.3:
            risk_mult = 1.0 + (risk_score - 0.3) * (self.risk_multiplier - 1.0)
            budget = int(budget * risk_mult)
            logger.debug(f"Risk multiplier ({risk_mult:.2f}x): {budget}")

        # Uncertainty multiplier
        if has_uncertainty:
            budget = int(budget * self.uncertainty_multiplier)
            logger.debug(f"Uncertainty multiplier ({self.uncertainty_multiplier}x): {budget}")

        # Domain multiplier (exponential for many domains)
        if domain_count > 1:
            # Exponential growth: 2 domains = 1.5x, 3 domains = 2.25x, etc.
            domain_factor = self.domain_multiplier ** (domain_count - 1)
            budget = int(budget * domain_factor)
            logger.debug(f"Domain multiplier ({domain_factor:.2f}x): {budget}")

        growth = budget / original_budget if original_budget > 0 else 1.0
        logger.debug(f"Total multiplier effect: {growth:.2f}x from {original_budget} to {budget}")

        return budget

    def _apply_bounds(self, budget: int) -> int:
        """Apply safety bounds to the budget.

        Args:
            budget: Calculated budget

        Returns:
            Bounded budget value
        """
        # Apply minimum
        if budget < self.min_steps:
            logger.debug(f"Clamping budget to minimum: {budget} -> {self.min_steps}")
            return self.min_steps

        # Apply maximum
        if budget > self.max_steps:
            if budget > self.emergency_max:
                logger.warning(
                    f"Budget {budget} exceeds emergency maximum {self.emergency_max}, "
                    f"clamping to emergency max"
                )
                return self.emergency_max
            else:
                logger.debug(f"Clamping budget to maximum: {budget} -> {self.max_steps}")
                return self.max_steps

        logger.debug(f"Budget within bounds: {budget}")
        return budget

    def adjust_for_partial_completion(
        self,
        original_budget: int,
        completed_steps: int,
        progress_ratio: float,
        complexity_remaining: float,
    ) -> int:
        """Adjust budget based on partial completion progress.

        Args:
            original_budget: Original step budget
            completed_steps: Number of steps already completed
            progress_ratio: Fraction of task completed (0-1)
            complexity_remaining: Estimated complexity of remaining work (1-10)

        Returns:
            Adjusted step budget for remaining work
        """
        if completed_steps >= original_budget:
            # Already at budget, assess if extension needed
            if progress_ratio < 0.5:
                # Made little progress, likely need more steps
                extension = self._get_base_budget(complexity_remaining) // 2
                logger.info(f"Extending budget by {extension} due to low progress")
                return original_budget + extension
            else:
                # Decent progress, add small buffer
                logger.info("Adding small completion buffer to budget")
                return original_budget + 5

        # Calculate remaining steps
        remaining_budget = original_budget - completed_steps

        # Adjust based on complexity of remaining work
        complexity_factor = complexity_remaining / 5.0  # 1.0 at moderate complexity
        adjusted_remaining = int(remaining_budget * complexity_factor)

        logger.info(
            f"Adjusting remaining budget: {remaining_budget} -> "
            f"{adjusted_remaining} based on complexity {complexity_remaining:.1f}"
        )

        return completed_steps + adjusted_remaining

    def calculate_monitoring_threshold(self, budget: int) -> int:
        """Calculate when to start monitoring for completion.

        Args:
            budget: Total step budget

        Returns:
            Step number when monitoring should begin
        """
        # Start monitoring at 75% of budget
        return int(budget * 0.75)

    def get_budget_breakdown(self, budget: int, complexity: ComplexityAnalysis) -> dict:
        """Get detailed breakdown of budget allocation.

        Args:
            budget: Calculated budget
            complexity: Complexity analysis

        Returns:
            Dictionary with budget breakdown
        """
        breakdown = {
            "total": budget,
            "base_execution": int(budget * 0.6),  # 60% for basic execution
            "synthesis_analysis": int(budget * 0.2),  # 20% for synthesis and analysis
            "error_handling": int(budget * 0.1),  # 10% for error handling
            "contingency": int(budget * 0.1),  # 10% contingency buffer
        }

        # Adjust for complexity factors
        if complexity.requires_research:
            breakdown["research"] = int(budget * 0.15)
            breakdown["base_execution"] -= int(budget * 0.05)

        if complexity.domain_count > 1:
            breakdown["domain_coordination"] = int(budget * 0.1)
            breakdown["base_execution"] -= int(budget * 0.05)
            breakdown["synthesis_analysis"] -= int(budget * 0.05)

        return breakdown

    def validate_budget(self, budget: int, complexity: ComplexityAnalysis) -> tuple[bool, list[str]]:
        """Validate that budget is appropriate for complexity.

        Args:
            budget: Proposed budget
            complexity: Complexity analysis

        Returns:
            Tuple of (is_valid, list_of_warnings)
        """
        warnings = []

        # Check minimum for complexity
        min_required = self._get_base_budget(complexity.score)
        if budget < min_required:
            warnings.append(f"Budget {budget} may be insufficient (min {min_required} for complexity {complexity.score:.1f})")

        # Check if too high for simple tasks
        if complexity.score < 3 and budget > 30:
            warnings.append(f"Budget {budget} may be excessive for simple task (score {complexity.score:.1f})")

        # Check research tasks
        if complexity.requires_research and budget < 15:
            warnings.append(f"Research task may need more than {budget} steps")

        # Check multi-domain tasks
        if complexity.domain_count > 2 and budget < 25:
            warnings.append(f"Multi-domain task ({complexity.domain_count} domains) may need more than {budget} steps")

        return len(warnings) == 0, warnings