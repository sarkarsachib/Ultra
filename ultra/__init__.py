"""Ultra — a universal, event-sourced agent runtime.

    from ultra.bootstrap import Settings, build_agent
    agent = build_agent(Settings.load())
    result = await agent.run("fix the failing test")
"""

from ultra.agent import RunResult, UltraAgent
from ultra.core import Budget, EventLog, SessionKey, Usage
from ultra.domains import DomainPack, Router, TypedDecision, load_domains
from ultra.graph import Flow, FuncNode, HumanNode, Node, SubgraphNode
from ultra.models import ModelReply, OpenAICompatModel, ScriptedModel
from ultra.policy import Action, Decision, TrustGate
from ultra.ports import ToolOutcome, ToolSpec, all_tools, register, tool

__all__ = [
    "UltraAgent",
    "RunResult",
    "Budget",
    "EventLog",
    "SessionKey",
    "Usage",
    "DomainPack",
    "Router",
    "TypedDecision",
    "load_domains",
    "Flow",
    "FuncNode",
    "HumanNode",
    "Node",
    "SubgraphNode",
    "ModelReply",
    "OpenAICompatModel",
    "ScriptedModel",
    "Action",
    "Decision",
    "TrustGate",
    "ToolOutcome",
    "ToolSpec",
    "all_tools",
    "register",
    "tool",
]

__version__ = "2.0.0a1"
