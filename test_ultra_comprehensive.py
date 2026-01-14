#!/usr/bin/env python3
"""Quick test for Ultra architecture Phase 1."""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def test_imports():
    """Test that all key components can be imported."""
    print("=" * 60)
    print("Ultra Architecture Phase 1 - Component Import Test")
    print("=" * 60)

    tests = [
        ("Domain Registry", lambda: _test_domain_imports()),
        ("Reasoning Components", lambda: _test_reasoning_imports()),
        ("Enhanced Tool System", lambda: _test_tool_imports()),
        ("Ultra Agent", lambda: _test_ultra_import()),
    ]

    results = []
    for name, test_func in tests:
        try:
            test_func()
            print(f"  ✓ {name}")
            results.append(True)
        except Exception as e:
            print(f"  ✗ {name}: {e}")
            results.append(False)

    print("\n" + "-" * 60)
    print(f"Results: {sum(results)}/{len(results)} tests passed")
    print("-" * 60)

    if all(results):
        print("SUCCESS: All Ultra components are properly implemented and importable!")
        return 0
    else:
        print("FAILED: Some components have issues. Check the errors above.")
        return 1


def _test_domain_imports():
    """Test domain registry imports."""
    from app.domain.registry import Domain, DomainRegistry
    from app.domain.configs import (
        CODE_DEVELOPMENT,
        DATA_ANALYSIS,
        RESEARCH,
        WEB_SCRAPING,
        PLANNING,
        GENERAL,
        PREDEFINED_DOMAINS,
    )

    # Test that all domains are defined
    assert len(PREDEFINED_DOMAINS) >= 6, "Expected at least 6 predefined domains"
    assert all(d is not None for d in PREDEFINED_DOMAINS), "All predefined domains should be defined"

    # Test registry creation
    registry = DomainRegistry()
    assert len(registry) == 0, "New registry should be empty"

    # Test domain registration
    registry.register_multiple(*PREDEFINED_DOMAINS)
    assert len(registry) == 6, f"Expected 6 domains, got {len(registry)}"

    # Test retrieval
    code_domain = registry.get("CODE_DEVELOPMENT")
    assert code_domain is not None, "CODE_DEVELOPMENT not found"
    assert code_domain.name == "CODE_DEVELOPMENT"

    # Test keyword search
    results = registry.find_by_keywords("write python code")
    assert len(results) > 0, "No domains found for keywords"
    assert results[0][0].name == "CODE_DEVELOPMENT"


def _test_reasoning_imports():
    """Test reasoning component imports."""
    from app.reasoning import Planner, Reasoner, Executor, Synthesizer
    from app.llm import LLM

    # Test basic imports
    planner = Planner(llm=LLM())
    assert planner.llm is not None
    assert planner.verbose is False

    reasoner = Reasoner(llm=LLM())
    assert reasoner.llm is not None

    # Test executor (requires tool collection)
    from app.tool import ToolCollection
    tools = ToolCollection()
    executor = Executor(tools=tools, max_retries=2)
    assert executor.max_retries == 2
    assert executor.retry_delay == 1.0

    # Test synthesizer
    synthesizer = Synthesizer(llm=LLM())
    assert synthesizer.llm is not None

    print("  ✓ All reasoning components imported successfully")


def _test_tool_imports():
    """Test enhanced tool system imports."""
    from app.tool import BaseTool, DynamicSelector

    # Test BaseTool has new fields
    # We can't instantiate it directly without parameters
    assert hasattr(BaseTool, '__annotations__'), "BaseTool should exist"
    annotations = BaseTool.__annotations__

    expected_fields = ['name', 'description', 'parameters', 'domains', 'complexity_level', 'success_metrics', 'required_permissions']
    for field in expected_fields:
        assert field in annotations, f"BaseTool should have {field} field"

    # Test DynamicSelector
    from app.tool import ToolCollection
    tools = ToolCollection()
    selector = DynamicSelector(tools=tools, verbose=True)
    assert selector.tools is not None
    assert len(selector.tool_metadata) == 0, "New selector should have empty metadata"

    print("  ✓ All tool components imported successfully")


def _test_ultra_imports():
    """Test Ultra agent imports."""
    try:
        from app.agent import UltraAgent
        print("  ✓ UltraAgent imported successfully")
    except Exception as e:
        print(f"  ✗ UltraAgent import failed: {e}")
        raise


if __name__ == "__main__":
    sys.exit(test_imports())
