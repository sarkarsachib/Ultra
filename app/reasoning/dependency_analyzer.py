"""Dependency analysis for task decomposition and parallelization."""

import re
from typing import Dict, List, Optional, Set, Tuple

from app.reasoning.schema import TaskDAG, TaskNode
from app.logger import logger


class DependencyAnalyzer:
    """Analyzes task dependencies and builds execution graphs."""

    def __init__(self):
        self.domain_keywords = {
            "CODE_DEVELOPMENT": ["code", "implement", "develop", "program", "function"],
            "DATA_ANALYSIS": ["data", "analyze", "statistics", "plot", "visualize"],
            "RESEARCH": ["research", "investigate", "explore", "find", "study"],
            "WEB_SCRAPING": ["scrape", "extract", "website", "web", "browser"],
            "PLANNING": ["plan", "organize", "structure", "design", "layout"],
        }

    def build_dag(self, subtasks: List[TaskNode]) -> TaskDAG:
        """Build a dependency graph from subtasks.
        
        Args:
            subtasks: List of TaskNode objects
            
        Returns:
            TaskDAG with dependencies and parallelization info
        """
        dag = TaskDAG()
        
        # Build node index
        for node in subtasks:
            dag.nodes[node.id] = node
            
        # Build edges based on dependencies
        for node in subtasks:
            for dep_id in node.dependencies:
                dag.edges.append((dep_id, node.id))
                
        # Calculate critical path
        dag.critical_path = self._calculate_critical_path(dag)
        
        # Identify parallelizable groups
        dag.parallelizable_groups = dag.get_parallelizable_chunks()
        
        return dag

    def infer_dependencies(self, subtasks: List[TaskNode]) -> TaskDAG:
        """Infer dependencies between subtasks based on keywords and sequencing.
        
        Args:
            subtasks: List of TaskNode objects without explicit dependencies
            
        Returns:
            TaskDAG with inferred dependencies
        """
        dag = TaskDAG()
        
        # Add nodes
        for task in subtasks:
            dag.nodes[task.id] = task
            
        # Infer dependencies based on content analysis
        for i, current_task in enumerate(subtasks):
            # Check previous tasks for dependencies
            for j in range(i):
                prev_task = subtasks[j]
                if self._tasks_are_dependent(prev_task, current_task):
                    if current_task.id not in current_task.dependencies:
                        current_task.dependencies.append(prev_task.id)
                        dag.edges.append((prev_task.id, current_task.id))
                        
        # Calculate critical path and parallelization
        dag.critical_path = self._calculate_critical_path(dag)
        dag.parallelizable_groups = dag.get_parallelizable_chunks()
        
        return dag

    def _tasks_are_dependent(self, task_a: TaskNode, task_b: TaskNode) -> bool:
        """Check if task_b depends on task_a based on content analysis.
        
        Args:
            task_a: Potential dependency
            task_b: Task to check
            
        Returns:
            True if task_b likely depends on task_a
        """
        a_desc = task_a.description.lower()
        b_desc = task_b.description.lower()
        
        # Check for explicit references
        if any(ref in b_desc for ref in [task_a.id, f"step {task_a.id}", f"task {task_a.id}"]):
            return True
            
        # Check for data dependencies using its results
        result_keywords = ["result", "output", "data", "information", "findings"]
        if any(keyword in b_desc for keyword in result_keywords) and self._shares_domain(task_a, task_b):
            return True
            
        # Check for sequencing keywords
        sequence_keywords = ["then", "after", "next", "following", "subsequently"]
        if any(keyword in b_desc for keyword in sequence_keywords):
            return True
            
        return False

    def _shares_domain(self, task_a: TaskNode, task_b: TaskNode) -> bool:
        """Check if two tasks share the same domain.
        
        Args:
            task_a: First task
            task_b: Second task
            
        Returns:
            True if tasks share domain
        """
        return task_a.domain == task_b.domain

    def _calculate_critical_path(self, dag: TaskDAG) -> List[str]:
        """Calculate the critical path through the DAG.
        
        Args:
            dag: Task dependency graph
            
        Returns:
            List of node IDs representing critical path
        """
        try:
            execution_order = dag.get_execution_order()
        except ValueError:
            logger.warning("Cannot calculate critical path for graph with cycles")
            return []
            
        # Calculate longest path based on estimated steps
        longest_path = []
        max_length = 0
        
        for i, node_id in enumerate(execution_order):
            current_path = [node_id]
            current_length = dag.nodes[node_id].estimated_steps
            
            # Find the longest chain from this node
            for j in range(i + 1, len(execution_order)):
                next_node_id = execution_order[j]
                # Check if there's a dependency
                has_dependency = any(
                    source == current_path[-1] and target == next_node_id
                    for source, target in dag.edges
                )
                
                if has_dependency:
                    current_path.append(next_node_id)
                    current_length += dag.nodes[next_node_id].estimated_steps
                else:
                    break
            
            if current_length > max_length:
                max_length = current_length
                longest_path = current_path
                
        return longest_path

    def find_parallelization_opportunities(self, dag: TaskDAG) -> List[List[str]]:
        """Identify opportunities for parallel execution.
        
        Args:
            dag: Task dependency graph
            
        Returns:
            List of task groups that can run in parallel
        """
        execution_order = dag.get_execution_order()
        parallel_groups = []
        current_group = []
        
        # Group independent tasks that appear consecutively
        for i, node_id in enumerate(execution_order):
            node = dag.nodes[node_id]
            
            # Check if this task can be parallelized
            if not node.dependencies and node.parallelizable:
                current_group.append(node_id)
            else:
                if current_group:
                    parallel_groups.append(current_group)
                    current_group = []
                parallel_groups.append([node_id])
        
        if current_group:
            parallel_groups.append(current_group)
            
        return parallel_groups

    def validate_dag(self, dag: TaskDAG) -> Tuple[bool, List[str]]:
        """Validate the DAG for cycles and consistency.
        
        Args:
            dag: Task dependency graph to validate
            
        Returns:
            Tuple of (is_valid, list_of_errors)
        """
        errors = []
        
        # Check for missing nodes
        referenced_nodes = set()
        for source, target in dag.edges:
            referenced_nodes.add(source)
            referenced_nodes.add(target)
            
        missing_nodes = referenced_nodes - set(dag.nodes.keys())
        if missing_nodes:
            errors.append(f"Missing nodes referenced in dependencies: {missing_nodes}")
        
        # Check for cycles by attempting topological sort
        try:
            dag.get_execution_order()
        except ValueError as e:
            errors.append(f"Cycle detected in dependency graph: {e}")
        
        # Check for orphaned nodes (no dependencies and no dependents)
        all_deps = set(dep for deps in [node.dependencies for node in dag.nodes.values()] for dep in deps)
        all_targets = set(target for _, target in dag.edges)
        all_sources = set(source for source, _ in dag.edges)
        
        isolated_nodes = set(dag.nodes.keys()) - all_deps - all_targets - all_sources
        if len(dag.nodes) > 1 and isolated_nodes:
            errors.append(f"Potentially orphaned nodes: {isolated_nodes}")
            
        return len(errors) == 0, errors

    def get_execution_stats(self, dag: TaskDAG) -> Dict[str, Any]:
        """Get execution statistics for the DAG.
        
        Args:
            dag: Task dependency graph
            
        Returns:
            Dictionary with execution statistics
        """
        total_tasks = len(dag.nodes)
        parallelizable_tasks = sum(
            1 for node in dag.nodes.values() if node.parallelizable and not node.dependencies
        )
        
        try:
            critical_path_length = sum(
                dag.nodes[node_id].estimated_steps for node_id in dag.critical_path
            )
            total_steps = sum(node.estimated_steps for node in dag.nodes.values())
            
            return {
                "total_tasks": total_tasks,
                "parallelizable_tasks": parallelizable_tasks,
                "critical_path_length": critical_path_length,
                "total_steps": total_steps,
                "parallelization_ratio": parallelizable_tasks / total_tasks if total_tasks > 0 else 0,
                "estimated_efficiency": critical_path_length / total_steps if total_steps > 0 else 0,
            }
        except Exception as e:
            logger.warning(f"Could not calculate execution stats: {e}")
            return {
                "total_tasks": total_tasks,
                "parallelizable_tasks": parallelizable_tasks,
                "critical_path_length": 0,
                "total_steps": 0,
                "parallelization_ratio": 0,
                "estimated_efficiency": 0,
            }

    def suggest_dependency_resolutions(self, errors: List[str]) -> List[str]:
        """Suggest resolutions for dependency validation errors.
        
        Args:
            errors: List of validation errors
            
        Returns:
            List of suggested resolutions
        """
        suggestions = []
        
        for error in errors:
            if "Missing nodes" in error:
                suggestions.append("Add missing tasks or remove dangling dependencies")
            elif "Cycle detected" in error:
                suggestions.append("Review task flow and remove circular dependencies")
            elif "orphaned nodes" in error:
                suggestions.append("Connect isolated tasks to the main workflow or remove them")
            else:
                suggestions.append("Review task structure and dependencies")
                
        return suggestions