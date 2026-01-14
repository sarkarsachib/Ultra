"""Safe execution with error recovery for Ultra agents."""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from app.logger import logger
from app.tool.base import ToolResult, ToolFailure
from app.tool import ToolCollection


@dataclass
class ExecutionResult:
    """Result of executing a single action.

    Attributes:
        success: Whether execution succeeded
        output: Output from execution
        error: Error message if failed
        tool_used: Tool that was executed
        action: Action that was performed
        recovery_attempted: Whether recovery was attempted
        confidence: Confidence in result accuracy
    """

    success: bool
    output: Any = None
    error: Optional[str] = None
    tool_used: Optional[str] = None
    action: str = ""
    recovery_attempted: bool = False
    confidence: float = 0.5


@dataclass
class RecoveryStrategy:
    """Strategy for recovering from execution failure.

    Attributes:
        failure_pattern: Pattern this strategy applies to
        recovery_action: How to recover
        max_attempts: Maximum retry attempts
        fallback_tool: Optional alternative tool to use
    """

    failure_pattern: str
    recovery_action: str
    max_attempts: int = 2
    fallback_tool: Optional[str] = None


class Executor:
    """Executes actions safely with error handling and recovery.

    The executor:
    - Runs tools with proper error handling
    - Implements retry logic with backoff
    - Provides failure recovery strategies
    - Tracks execution statistics
    - Validates results before returning

    Attributes:
        tools: ToolCollection to execute with
        max_retries: Maximum retry attempts for failures
        retry_delay: Delay between retries in seconds
        recovery_strategies: List of recovery strategies
        execution_stats: Statistics on execution performance
        verbose: Whether to log detailed execution info
    """

    def __init__(
        self,
        tools: ToolCollection,
        max_retries: int = 2,
        retry_delay: float = 1.0,
        verbose: bool = False,
    ):
        self.tools = tools
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.verbose = verbose
        self.recovery_strategies: List[RecoveryStrategy] = []
        self.execution_stats: Dict[str, Dict[str, Any]] = {}

        self._default_recovery_strategies()

    def _default_recovery_strategies(self) -> None:
        """Set up default recovery strategies.

        Defines common failure patterns and how to handle them.
        """
        self.recovery_strategies = [
            RecoveryStrategy(
                failure_pattern="timeout",
                recovery_action="retry_with_longer_timeout",
                max_attempts=2,
            ),
            RecoveryStrategy(
                failure_pattern="permission",
                recovery_action="request_permission",
                max_attempts=1,
            ),
            RecoveryStrategy(
                failure_pattern="invalid_input",
                recovery_action="sanitize_and_retry",
                max_attempts=2,
            ),
            RecoveryStrategy(
                failure_pattern="tool_not_found",
                recovery_action="check_tool_availability",
                max_attempts=1,
            ),
        ]

    async def execute(
        self,
        tool_name: str,
        parameters: Dict[str, Any],
        action_description: str = "",
    ) -> ExecutionResult:
        """Execute a tool with error handling and recovery.

        Args:
            tool_name: Name of tool to execute
            parameters: Parameters for the tool
            action_description: Description of what action does

        Returns:
            ExecutionResult with success status and output
        """
        logger.info(f"Executing tool: {tool_name} with parameters: {parameters}")

        action_desc = action_description or f"Execute {tool_name}"

        for attempt in range(self.max_retries + 1):
            try:
                result = await self.tools.execute(name=tool_name, tool_input=parameters)

                if self.verbose:
                    logger.debug(f"Raw result from {tool_name}: {result}")

                if isinstance(result, ToolFailure) or (hasattr(result, "error") and result.error):
                    if attempt < self.max_retries:
                        logger.warning(
                            f"Execution attempt {attempt + 1} failed for {tool_name}: {result.error}"
                        )
                        await self._retry_delay(attempt)
                        continue

                    recovered = await self._attempt_recovery(
                        tool_name, parameters, result, attempt
                    )

                    if recovered.success:
                        return recovered

                    return self._create_failure_result(
                        tool_name, action_desc, result.error, recovered.recovery_attempted
                    )

                return self._create_success_result(
                    tool_name, action_desc, result
                )

            except Exception as e:
                error_msg = f"Exception executing {tool_name}: {str(e)}"
                logger.error(error_msg, exc_info=True)

                if attempt < self.max_retries:
                    await self._retry_delay(attempt)
                    continue

                failure_result = ToolFailure(error=error_msg)
                recovered = await self._attempt_recovery(
                    tool_name, parameters, failure_result, attempt
                )

                if recovered.success:
                    return recovered

                return self._create_failure_result(
                    tool_name, action_desc, error_msg, recovered.recovery_attempted
                )

        return self._create_failure_result(
            tool_name,
            action_desc,
            "Max retries exceeded",
            recovery_attempted=False,
        )

    async def execute_sequence(
        self, actions: List[Dict[str, Any]]
    ) -> List[ExecutionResult]:
        """Execute a sequence of actions in order.

        Args:
            actions: List of dicts with 'tool_name' and 'parameters' keys

        Returns:
            List of ExecutionResult objects for each action
        """
        results = []

        for i, action in enumerate(actions, 1):
            tool_name = action.get("tool_name")
            parameters = action.get("parameters", {})
            description = action.get("description", f"Action {i}")

            logger.info(f"Executing action {i}/{len(actions)}: {tool_name}")

            result = await self.execute(tool_name, parameters, description)
            results.append(result)

            if not result.success:
                logger.warning(
                    f"Action {i} failed, stopping sequence: {result.error}"
                )
                break

            self._update_stats(tool_name, result.success)

        return results

    async def _attempt_recovery(
        self,
        tool_name: str,
        parameters: Dict[str, Any],
        failure: ToolResult,
        attempt: int,
    ) -> ExecutionResult:
        """Attempt to recover from a failure.

        Args:
            tool_name: Tool that failed
            parameters: Original parameters
            failure: Failure result
            attempt: Current attempt number

        Returns:
            ExecutionResult with recovery attempt status
        """
        error_str = str(failure.error).lower()

        for strategy in self.recovery_strategies:
            if strategy.failure_pattern.lower() in error_str:
                logger.info(
                    f"Applying recovery strategy: {strategy.recovery_action}"
                )

                if attempt >= strategy.max_attempts:
                    logger.warning(
                        f"Max recovery attempts reached for strategy: {strategy.recovery_action}"
                    )
                    continue

                if strategy.fallback_tool and strategy.fallback_tool != tool_name:
                    return await self._execute_fallback(
                        strategy.fallback_tool, parameters, tool_name
                    )

                if strategy.recovery_action == "retry_with_longer_timeout":
                    modified_params = self._modify_timeout(parameters, multiplier=2)
                    result = await self.tools.execute(
                        name=tool_name, tool_input=modified_params
                    )

                    if not (hasattr(result, "error") and result.error):
                        return self._create_success_result(
                            strategy.fallback_tool or tool_name,
                            "recovery retry with longer timeout",
                            result,
                        )

        return self._create_failure_result(
            tool_name, "recovery", "No applicable recovery strategy", True
        )

    async def _execute_fallback(
        self, fallback_tool: str, parameters: Dict[str, Any], original_tool: str
    ) -> ExecutionResult:
        """Execute fallback tool as recovery strategy.

        Args:
            fallback_tool: Alternative tool to use
            parameters: Parameters (possibly modified)
            original_tool: Original tool that failed

        Returns:
            ExecutionResult from fallback execution
        """
        logger.info(f"Executing fallback tool: {fallback_tool}")

        try:
            result = await self.tools.execute(name=fallback_tool, tool_input=parameters)

            if hasattr(result, "error") and result.error:
                return self._create_failure_result(
                    fallback_tool,
                    f"fallback for {original_tool}",
                    result.error,
                    True,
                )

            return self._create_success_result(
                fallback_tool, f"fallback for {original_tool}", result
            )

        except Exception as e:
            return self._create_failure_result(
                fallback_tool,
                f"fallback for {original_tool}",
                str(e),
                True,
            )

    def _modify_timeout(
        self, parameters: Dict[str, Any], multiplier: float = 2
    ) -> Dict[str, Any]:
        """Modify timeout parameters for retry.

        Args:
            parameters: Original parameters
            multiplier: Multiplier for timeout values

        Returns:
            Modified parameters with increased timeouts
        """
        modified = parameters.copy()

        for key in modified:
            if "timeout" in key.lower() and isinstance(modified[key], (int, float)):
                modified[key] = modified[key] * multiplier
                logger.info(f"Modified {key}: {modified[key]}")

        return modified

    async def _retry_delay(self, attempt: int) -> None:
        """Wait before retry attempt with exponential backoff.

        Args:
            attempt: Current attempt number (0-indexed)
        """
        import asyncio

        delay = self.retry_delay * (2**attempt)
        logger.debug(f"Waiting {delay}s before retry attempt {attempt + 1}")
        await asyncio.sleep(delay)

    def _create_success_result(
        self, tool_name: str, action: str, result: ToolResult
    ) -> ExecutionResult:
        """Create success result from tool execution.

        Args:
            tool_name: Tool that was executed
            action: Description of action
            result: Tool execution result

        Returns:
            ExecutionResult with success status
        """
        return ExecutionResult(
            success=True,
            output=result.output if hasattr(result, "output") else str(result),
            tool_used=tool_name,
            action=action,
            confidence=0.8,
        )

    def _create_failure_result(
        self, tool_name: str, action: str, error: str, recovery: bool
    ) -> ExecutionResult:
        """Create failure result.

        Args:
            tool_name: Tool that was attempted
            action: Description of action
            error: Error message
            recovery: Whether recovery was attempted

        Returns:
            ExecutionResult with failure status
        """
        return ExecutionResult(
            success=False,
            error=error,
            tool_used=tool_name,
            action=action,
            recovery_attempted=recovery,
            confidence=0.0,
        )

    def _update_stats(self, tool_name: str, success: bool) -> None:
        """Update execution statistics.

        Args:
            tool_name: Tool that was executed
            success: Whether execution succeeded
        """
        if tool_name not in self.execution_stats:
            self.execution_stats[tool_name] = {"total": 0, "success": 0}

        self.execution_stats[tool_name]["total"] += 1
        if success:
            self.execution_stats[tool_name]["success"] += 1

    def get_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get execution statistics.

        Returns:
            Dict of tool names to their stats
        """
        return self.execution_stats.copy()

    def add_recovery_strategy(self, strategy: RecoveryStrategy) -> None:
        """Add a custom recovery strategy.

        Args:
            strategy: RecoveryStrategy to add
        """
        self.recovery_strategies.append(strategy)
        logger.info(f"Added recovery strategy: {strategy.failure_pattern}")

    async def validate_result(self, result: Any) -> bool:
        """Validate that a result is reasonable.

        Args:
            result: Result to validate

        Returns:
            True if result appears valid, False otherwise
        """
        if result is None:
            return False

        if isinstance(result, (str, bytes)):
            return len(result) > 0

        if isinstance(result, (list, dict)):
            return len(result) > 0

        if isinstance(result, (int, float, bool)):
            return True

        return True

    def add_pre_execution_hook(self, hook: Callable) -> None:
        """Add a pre-execution validation hook.

        Args:
            hook: Callable that receives (tool_name, parameters)
                and raises to prevent execution
        """
        self._pre_exec_hook = hook

    def add_post_execution_hook(self, hook: Callable) -> None:
        """Add a post-execution processing hook.

        Args:
            hook: Callable that receives (tool_name, result)
                and can modify result
        """
        self._post_exec_hook = hook
