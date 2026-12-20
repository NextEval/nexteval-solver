"""Public package interface for the NextEval Solver.

Benchmark and example code must use only this root surface: the solver entry
point, the option/result types, the task runners, and the model clients.
"""

from .agent import (
    ModelConfigurationError,
    ModelRequest,
    ModelResponse,
)
from .agent.contracts import (
    ModelToolCall,
    TextModel,
    TokenUsage,
    ToolSpec,
)
from .agent.memory import AgentMemoryStore, MemoryBudget
from .agent.task_runner import NativeToolRunner
from .agent.task_runner import NativeToolRunner as ToolCallingTaskRunner
from .agent.task_runner import build_task_messages
from .agent.task_session import (
    IDLE_CORRECTION_TEXT,
    IDLE_REPLY_POLICY,
    IDLE_STOP,
    TASK_SESSION_CONTRACT,
    ExecutedCalls,
    IdleCorrectionPolicy,
    TurnBoundaries,
    session_deadline_s,
    session_report,
)
from .agent.tool_export import (
    check_tool_registration,
    portable_tool_specs,
    tool_schema_fingerprint,
)
from .agent.task_tools import TASK_CONTRACT_VERSION, task_tool_specs
from .api import minimize, solve
from .catalog import ToolCatalog, toolset_catalog
from .engine.episode import AgentRunner, ToolGateway
from .engine.autopilot import AutopilotRunner, FallbackRunner
from .interop.claude_task import ClaudeCodeTaskRunner
from .autonomy import Autonomy, ResolvedAutonomy, RunnerCapabilities, resolve_autonomy
from .interop.codex_task import CodexTaskRunner
from .interop.codex_workspace import CodexWorkspaceRunner
from .models import (
    AnthropicCompatClient,
    AzureOpenAICompatClient,
    FakeTextModel,
    OpenAICompatClient,
    ProviderConfigurationError,
    ProviderRequestError,
)
from .options import SolverOptions
from .result import DFOResult
from .tools import DEFAULT_TOOLSET, resolve_toolset
from .trace.config import TraceConfig

__all__ = [
    "AgentMemoryStore",
    "AnthropicCompatClient",
    "AzureOpenAICompatClient",
    "AgentRunner",
    "AutopilotRunner",
    "FallbackRunner",
    "MemoryBudget",
    "ModelToolCall",
    "NativeToolRunner",
    "ToolCallingTaskRunner",
    "ClaudeCodeTaskRunner",
    "Autonomy",
    "CodexTaskRunner",
    "CodexWorkspaceRunner",
    "ResolvedAutonomy",
    "RunnerCapabilities",
    "resolve_autonomy",
    "build_task_messages",
    "portable_tool_specs",
    "check_tool_registration",
    "tool_schema_fingerprint",
    "TASK_SESSION_CONTRACT",
    "IDLE_CORRECTION_TEXT",
    "IDLE_REPLY_POLICY",
    "IDLE_STOP",
    "IdleCorrectionPolicy",
    "TurnBoundaries",
    "ExecutedCalls",
    "session_deadline_s",
    "session_report",
    "TASK_CONTRACT_VERSION",
    "ToolGateway",
    "ToolSpec",
    "task_tool_specs",
    "DFOResult",
    "DEFAULT_TOOLSET",
    "FakeTextModel",
    "ModelConfigurationError",
    "ModelRequest",
    "ModelResponse",
    "OpenAICompatClient",
    "ProviderConfigurationError",
    "ProviderRequestError",
    "SolverOptions",
    "ToolCatalog",
    "toolset_catalog",
    "resolve_toolset",
    "minimize",
    "TraceConfig",
    "solve",
    "TextModel",
    "TokenUsage",
]
__version__ = "1.1.0"
