# Ultra Architecture - Phase 1 Implementation

## Overview

Ultra is a generalist multi-domain reasoning engine that extends the Manus framework with adaptive domain detection, layered reasoning, and intelligent tool selection.

## Architecture Components

### 1. Domain Registry System (`app/domain/`)

The domain registry provides centralized management of knowledge domains with their associated tools and reasoning patterns.

#### Core Classes:

- **`Domain`**: Dataclass representing a knowledge domain
  - `name`: Unique identifier (e.g., "CODE_DEVELOPMENT")
  - `description`: Human-readable description
  - `keywords`: List of keywords indicating this domain
  - `required_tools`: Tools that must be available
  - `optional_tools`: Tools that enhance domain capabilities
  - `reasoning_pattern`: Strategy for reasoning in this domain
  - `max_steps`: Default step limit
  - `system_prompt`: Domain-specific instructions
  - `specialties`: Areas of expertise
  - `confidence_threshold`: Minimum confidence to apply domain

- **`DomainRegistry`**: Manages available domains
  - Register/unregister domains
  - Query domains by keywords, tools, or name
  - Calculate comprehensive relevance scores
  - Support domain-tool mapping

- **`DomainDetector`**: Detects applicable domains for tasks
  - Hybrid approach: keyword matching + optional LLM analysis
  - Multi-domain detection
  - Domain overlap analysis
  - LLM-based domain classification

#### Pre-defined Domains:

1. **CODE_DEVELOPMENT**: Programming, debugging, refactoring
2. **DATA_ANALYSIS**: Data processing, visualization, statistics
3. **RESEARCH**: Information gathering, literature review, synthesis
4. **WEB_SCRAPING**: Web scraping, browser automation, content extraction
5. **PLANNING**: Task decomposition, strategy, workflow design
6. **GENERAL**: General-purpose assistance without specialization

### 2. Layered Reasoning System (`app/reasoning/`)

A structured reasoning pipeline that replaces simple ReAct loops with domain-aware processing.

#### Core Components:

- **`Planner`**: Multi-step task decomposition
  - Creates `ExecutionPlan` with `PlanStep` objects
  - Identifies dependencies between steps
  - Estimates difficulty and confidence
  - Plan refinement based on execution feedback
  - Fallback to single-step plans when LLM fails

- **`Reasoner`**: Context-aware reasoning with domain knowledge
  - `ReasoningContext`: Task, domain, available tools, constraints
  - `ReasoningStep`: Individual reasoning steps with domain influence
  - `ReasoningResult`: Selected action, tools, explanation
  - Applies domain-specific reasoning patterns
  - Evaluates alternative actions

- **`Executor`**: Safe execution with error recovery
  - `ExecutionResult`: Success/failure status with confidence
  - `RecoveryStrategy`: Patterns for handling failures (timeout, permission, invalid input)
  - Exponential backoff retry logic
  - Fallback tool execution
  - Performance metric tracking
  - Pre/post execution hooks

- **`Synthesizer`**: Cross-domain knowledge synthesis
  - `DomainInsight`: Insight from a specific domain with evidence
  - `SynthesizedResult`: Combined conclusion from multiple domains
  - Conflict detection between domain insights
  - Insight integration for incremental synthesis
  - Coherent conclusion generation

#### Reasoning Flow:

```
Task → Domain Detection → Planning (if complex) → Reasoning → Execution → Synthesis (if multi-domain)
```

### 3. Enhanced Tool System

#### Updated BaseTool:

Added metadata fields to `app/tool/base.py`:
- `domains`: List of domains this tool serves
- `complexity_level`: Tool complexity (1-5)
- `success_metrics`: Metrics for success evaluation
- `required_permissions`: Required capabilities

#### Dynamic Tool Selector (`app/tool/dynamic_selector.py`):

Intelligent tool selection based on:
- Domain requirements and preferences
- Task complexity matching
- Name/description similarity scoring
- Historical performance metrics
- Available permissions checking
- Weighted scoring system (name: 30%, domain: 35%, complexity: 20%, performance: 15%)

### 4. Ultra Agent (`app/agent/ultra.py`)

Generalist multi-domain reasoning engine that integrates all components.

#### Key Features:

- **Auto-Domain Detection**: Automatically detects task domains on task receipt
- **Layered Reasoning**:
  - Uses Planner for complex, multi-step tasks
  - Uses Reasoner for single-step decisions
  - Uses Executor for safe execution
  - Uses Synthesizer for multi-domain tasks
- **Dynamic Tool Selection**: Intelligently selects tools based on context
- **Cross-Domain Synthesis**: Combines insights from multiple domains
- **Error Recovery**: Multiple strategies with retry and fallback mechanisms
- **Plan Refinement**: Adapts plans based on execution failures

#### Execution Flow:

```
1. Receive task → Detect domains
2. Check task complexity → Decide: direct execution or planning
3. If planning → Create plan with dependencies
4. Execute steps with domain-aware reasoning
5. If multiple domains active → Synthesize results
6. Return final result
```

#### Integration:

- Inherits from `BaseAgent` for backward compatibility
- Uses existing `LLM` and `ToolCollection` infrastructure
- Can coexist with existing `Manus`, `ToolCallAgent`, `ReActAgent`
- Domain-aware but works with tools that lack metadata

## Usage Example

```python
from app.agent import UltraAgent
from app.llm import LLM
from app.tool import ToolCollection, StrReplaceEditor, PythonExecute, WebSearch

# Create Ultra agent with tools
ultra = UltraAgent(
    llm=LLM(),
    available_tools=ToolCollection(
        StrReplaceEditor(),
        PythonExecute(),
        WebSearch(),
    ),
    verbose=True,
)

# Run with a task
result = await ultra.run("Write Python code to analyze CSV data and create visualizations")
print(result)
```

## Key Improvements Over Manus

1. **Domain Awareness**: Understands what kind of task it's working on
2. **Adaptive Reasoning**: Chooses appropriate reasoning strategy per domain
3. **Multi-Domain Tasks**: Can handle tasks spanning multiple domains
4. **Better Tool Selection**: Considers domain alignment, not just names
5. **Error Resilience**: Multiple recovery strategies instead of simple retry
6. **Structured Planning**: Decomposes complex tasks before execution
7. **Knowledge Synthesis**: Combines insights from different domains

## Testing

Basic test suite in `tests/test_ultra_architecture.py`:
- Domain registry functionality
- Dynamic tool selection
- Reasoning component initialization
- Ultra agent initialization

Run with: `python3 tests/test_ultra_architecture.py`

## Future Enhancements (Phase 2+)

- [ ] Performance-based tool selection optimization
- [ ] Learning from execution history
- [ ] More sophisticated LLM-based domain detection
- [ ] Parallel step execution when no dependencies
- [ ] Human-in-the-loop for complex task refinement
- [ ] Specialized agents directory with domain-specific implementations
- [ ] Integration with planning tools (PlanningTool)
- [ ] Domain-specific prompt optimization

## Notes

- All existing Manus agents remain functional and can coexist with Ultra
- Tool metadata is backward compatible - tools without metadata work but get default values
- Domain detection can be disabled for simple keyword-based matching only
- The architecture is designed for extensibility - new domains can be added easily
