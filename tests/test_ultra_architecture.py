"""Tests for Ultra architecture components."""

import asyncio
import sys
from pathlib import Path

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.domain.configs import DomainRegistry, PREDEFINED_DOMAINS
from app.tool import ToolCollection, StrReplaceEditor, Terminate


def test_domain_registry():
    """Test basic domain registry functionality."""
    print("Testing Domain Registry...")

    registry = DomainRegistry()

    # Register predefined domains
    registry.register_multiple(*PREDEFINED_DOMAINS)

    assert len(registry) == 6, f"Expected 6 domains, got {len(registry)}"

    # Test retrieval
    code_domain = registry.get("CODE_DEVELOPMENT")
    assert code_domain is not None, "CODE_DEVELOPMENT domain not found"
    assert code_domain.name == "CODE_DEVELOPMENT"
    assert len(code_domain.keywords) > 0

    # Test keyword search
    results = registry.find_by_keywords("write python code to analyze data")
    assert len(results) > 0, "No domains found for keywords"
    assert results[0][0].name == "CODE_DEVELOPMENT"

    # Test domain confidence thresholds
    general_domain = registry.get("GENERAL")
    assert general_domain.confidence_threshold == 0.2

    print("✓ Domain registry tests passed")


def test_dynamic_selector():
    """Test dynamic tool selection."""
    print("\nTesting Dynamic Selector...")

    tools = ToolCollection(StrReplaceEditor(), Terminate())
    from app.tool import DynamicSelector

    selector = DynamicSelector(tools=tools, verbose=True)

    # Test tool selection
    selection = asyncio.run(selector.select(
        "edit a python file",
        domain=PREDEFINED_DOMAINS[0],  # CODE_DEVELOPMENT
    ))

    assert selection.tool_name == "str_replace_editor", "Wrong tool selected"
    assert selection.confidence > 0.5, "Confidence too low"

    # Test multiple tool selection
    ranking = asyncio.run(selector.select_multiple("analyze data with charts", num_tools=2))

    assert len(ranking.rankings) == 2, "Wrong number of tools"

    # Test tool metadata
    tool_metadata = selector.get_metadata("str_replace_editor")
    assert tool_metadata is not None, "Tool metadata not found"
    assert "name" in tool_metadata, "Missing tool name"

    print("✓ Dynamic selector tests passed")


def test_reasoning_components():
    """Test reasoning layer components."""
    print("\nTesting Reasoning Components...")

    from app.llm import LLM
    from app.reasoning import Executor, Planner

    # Test executor
    tools = ToolCollection(StrReplaceEditor())
    executor = Executor(tools=tools, verbose=True)

    # Test execution (this will fail without proper setup)
    # Just testing initialization
    assert executor.max_retries == 2
    assert executor.retry_delay == 1.0
    assert len(executor.recovery_strategies) > 0

    print("✓ Executor tests passed")

    # Test planner (requires LLM, so just check initialization)
    llm = LLM(config_name="test")
    planner = Planner(llm=llm, verbose=True)

    assert planner.llm is not None
    assert planner.verbose is True

    print("✓ Planner tests passed (initialization)")


def test_ultra_agent_init():
    """Test Ultra agent initialization."""
    print("\nTesting Ultra Agent Initialization...")

    from app.llm import LLM
    from app.agent import UltraAgent

    llm = LLM(config_name="test")
    agent = UltraAgent(llm=llm, verbose=True)

    # Check initialization
    assert agent.name == "Ultra"
    assert agent.domain_registry is not None
    assert agent.domain_detector is not None
    assert agent.planner is not None
    assert agent.reasoner is not None
    assert agent.executor is not None
    assert agent.synthesizer is not None
    assert agent.tool_selector is not None

    # Check domain registration
    assert len(agent.domain_registry) == 6

    # Check tool metadata index built
    assert len(agent.tool_selector.tool_metadata) > 0

    print("✓ Ultra agent initialization tests passed")


def run_all_tests():
    """Run all tests."""
    print("=" * 50)
    print("Ultra Architecture Tests")
    print("=" * 50)

    test_domain_registry()
    test_dynamic_selector()
    test_reasoning_components()
    test_ultra_agent_init()

    print("\n" + "=" * 50)
    print("All tests passed! ✓")
    print("=" * 50)


if __name__ == "__main__":
    run_all_tests()
