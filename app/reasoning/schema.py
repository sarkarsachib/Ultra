"""Shared data models for the enhanced planning system."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from app.domain.registry import Domain


class TaskStatus(Enum):
    """Status of a task in the execution plan."""
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"


class ExecutionStrategy(Enum):
    """Execution strategy based on complexity and risk."""
    DIRECT = "direct"  # Fast path for simple tasks
    BALANCED = "balanced"  # Standard balanced approach
    CONSERVATIVE = "conservative"  # More validation, safer choices


class ComplexityTier(Enum):
    """Complexity tiers for tasks."""
    SIMPLE = (1, 3)
    MODERATE = (4, 6)
    COMPLEX = (7, 9)
    EXPERT = (10, 10)

    def __init__(self, min_score: int, max_score: int):
        self.min_score = min_score
        self.max_score = max_score

    @classmethod
    def from_score(cls, score: float) -> "ComplexityTier":
        """Get complexity tier from score."""
        for tier in cls:
            if tier.min_score <= score <= tier.max_score:
                return tier
        return cls.EXPERT if score > 10 else cls.SIMPLE


@dataclass
class TaskNode:
    """Represents a node in the task dependency graph."""
    id: str
    description: str
    domain: str
    dependencies: List[str] = field(default_factory=list)  # Task IDs this depends on
    estimated_steps: int = 1
    priority: int = 1
    parallelizable: bool = False
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[Any] = None
    error: Optional[str] = None

    def is_ready(self, completed_ids: set) -> bool:
        """Check if this task is ready to execute."""
        return all(dep in completed_ids for dep in self.dependencies)

    def mark_running(self) -> None:
        """Mark this task as running."""
        self.status = TaskStatus.RUNNING

    def mark_completed(self, result: Any = None) -> None:
        """Mark this task as completed."""
        self.status = TaskStatus.COMPLETED
        self.result = result

    def mark_failed(self, error: str) -> None:
        """Mark this task as failed."""
        self.status = TaskStatus.FAILED
        self.error = error


@dataclass
class TaskDAG:
    """Directed Acyclic Graph of task dependencies."""
    nodes: Dict[str, TaskNode] = field(default_factory=dict)
    edges: List[Tuple[str, str]] = field(default_factory=list)  # (source, target)
    critical_path: List[str] = field(default_factory=list)
    parallelizable_groups: List[List[str]] = field(default_factory=list)

    def get_execution_order(self) -> List[str]:
        """Get topological sort order for task execution."""
        # Kahn's algorithm for topological sorting
        in_degree = {node_id: 0 for node_id in self.nodes}
        
        # Calculate in-degrees
        for source, target in self.edges:
            in_degree[target] += 1
        
        # Initialize queue with nodes having zero in-degree
        queue = [node_id for node_id, degree in in_degree.items() if degree == 0]
        result = []
        
        while queue:
            current = queue.pop(0)
            result.append(current)
            
            # Reduce in-degree of neighbors
            for source, target in self.edges:
                if source == current:
                    in_degree[target] -= 1
                    if in_degree[target] == 0:
                        queue.append(target)
        
        if len(result) != len(self.nodes):
            # Graph has cycles
            raise ValueError("Task graph contains cycles")
        
        return result

    def identify_bottlenecks(self) -> List[str]:
        """Identify bottleneck tasks (high dependency count, critical path)."""
        execution_order = self.get_execution_order()
        bottleneck_scores = {}
        
        for node_id in self.nodes:
            # Count how many other tasks depend on this
            dependent_count = sum(1 for _, target in self.edges if target == node_id)
            # Position in execution order (earlier = more critical)
            position = execution_order.index(node_id) if node_id in execution_order else 0
            
            bottleneck_scores[node_id] = dependent_count + (len(execution_order) - position)
        
        # Sort by bottleneck score
        return sorted(bottleneck_scores.keys(), key=lambda x: bottleneck_scores[x], reverse=True)

    def get_parallelizable_chunks(self) -> List[List[str]]:
        """Identify groups of tasks that can run in parallel."""
        execution_order = self.get_execution_order()
        chunks = []
        current_chunk = []
        
        for node_id in execution_order:
            node = self.nodes[node_id]
            if node.parallelizable and not node.dependencies:
                # Can parallelize if no dependencies and marked parallelizable
                current_chunk.append(node_id)
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = []
                chunks.append([node_id])
        
        if current_chunk:
            chunks.append(current_chunk)
        
        self.parallelizable_groups = chunks
        return chunks


@dataclass
class RiskFactor:
    """Represents a risk factor in task execution."""
    category: str  # "domain_gap", "tool_availability", "complexity", "external_dependency"
    probability: float  # 0-1
    impact: str  # "low", "medium", "high"
    mitigation: str  # Suggested recovery strategy
    severity: float = 0.0  # Computed as probability * impact_score

    def __post_init__(self):
        """Calculate severity based on impact."""
        impact_scores = {"low": 0.3, "medium": 0.6, "high": 1.0}
        self.severity = self.probability * impact_scores.get(self.impact, 0.5)


@dataclass
class RiskAssessment:
    """Risk assessment for task execution."""
    overall_risk_score: float  # 0-1
    factors: List[RiskFactor] = field(default_factory=list)
    recommended_safety_measures: List[str] = field(default_factory=list)
    fallback_domains: Dict[str, List[str]] = field(default_factory=dict)  # Domain -> fallback domain list

    def add_factor(self, factor: RiskFactor) -> None:
        """Add a risk factor."""
        self.factors.append(factor)
        self.overall_risk_score = max(self.overall_risk_score, factor.severity)

    def get_highest_risk_factors(self, limit: int = 3) -> List[RiskFactor]:
        """Get the top N highest risk factors."""
        return sorted(self.factors, key=lambda f: f.severity, reverse=True)[:limit]

    def summary(self) -> str:
        """Get human-readable risk summary."""
        if not self.factors:
            return "No significant risks identified"
        
        lines = [f"Overall Risk: {self.overall_risk_score:.2f}/1.00"]
        for factor in self.get_highest_risk_factors():
            lines.append(f"- {factor.category}: {factor.impact} impact ({factor.probability:.2f} probability)")
        
        return "\n".join(lines)


@dataclass
class ComplexityAnalysis:
    """Complexity analysis for a task."""
    score: float  # 1.0-10.0
    tier: ComplexityTier = field(init=False)
    domain_count: int = 1
    subtask_count: int = 1
    requires_research: bool = False
    requires_iteration: bool = False
    reasoning_type: str = "straightforward"  # "iterative", "synthesis", "creative"
    external_dependencies: List[str] = field(default_factory=list)
    keyword_matches: List[str] = field(default_factory=list)
    difficulty_multiplier: float = 1.0

    def __post_init__(self):
        """Compute complexity tier from score."""
        self.tier = ComplexityTier.from_score(self.score)

    def adjust_score(self, adjustment: float) -> None:
        """Adjust complexity score by given amount."""
        self.score = max(1.0, min(10.0, self.score + adjustment))
        self.tier = ComplexityTier.from_score(self.score)


@dataclass
class Plan:
    """Enhanced plan with all planning components."""
    original_task: str
    domains: List[Domain]
    subtasks: List[PlanStep]  # Original PlanStep type
    dependencies: TaskDAG
    complexity: ComplexityAnalysis
    risks: RiskAssessment
    recommended_steps: int
    knowledge_context: Optional[str] = None
    execution_strategy: ExecutionStrategy = ExecutionStrategy.BALANCED
    confidence: float = 0.5

    def summary(self) -> str:
        """Generate human-readable plan summary."""
        lines = [
            f"Task: {self.original_task[:100]}...",
            f"Domains: {[d.name for d in self.domains]}",
            f"Complexity: {self.complexity.score:.1f} ({self.complexity.tier.name})",
            f"Est. Steps: {self.recommended_steps}",
            f"Strategy: {self.execution_strategy.value}",
            f"Risk Score: {self.risks.overall_risk_score:.2f}",
        ]
        
        return "\n".join(lines)


@dataclass
class SubtaskDecomposition:
    """Result of task decomposition."""
    subtasks: List[PlanStep]
    reasoning: str
    confidence: float
    parallelization_opportunities: List[List[str]] = field(default_factory=list)

    @property
    def task_count(self) -> int:
        """Get total number of subtasks."""
        return len(self.subtasks)
