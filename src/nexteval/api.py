from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from nexteval.agent.contracts import TextModel
from nexteval.options import SolverOptions
from nexteval.result import DFOResult
from nexteval.tools import DEFAULT_TOOLSET, resolve_toolset


def solve(
    fun: Callable[..., float],
    x0: np.ndarray,
    options: Mapping[str, Any] | SolverOptions | None = None,
) -> DFOResult:
    """Optimize an opaque objective with an agent; no scripted default.

    The defaults are the paper configuration: toolset ``nexteval.toolset/1`` (the shared
    decision space), prompt ``task-shared/1``, and the built-in task runner
    wrapped in :class:`~nexteval.FallbackRunner`, so the deterministic
    autopilot spends what an agent session leaves when it errors, times out or
    stops without ``finalize``.

    Set ``model`` to a client, a provider specification, or ``'env'`` for an
    Anthropic-compatible client configured from the environment. A missing
    provider configuration is an error, never a deterministic substitute.

    ``maxfev`` is the objective-call budget, not a model-call budget. For an
    external agent runtime, use :func:`minimize` with ``runner``. Every path
    uses the same protected evaluation ledger.
    """
    return minimize(fun, x0, options=options)


def _resolve_model(spec: Any) -> TextModel:
    """Resolve a provider without exposing credentials to the environment."""
    if spec is None or (isinstance(spec, str) and spec == "env"):
        from nexteval.models import AnthropicCompatClient

        return AnthropicCompatClient()
    if isinstance(spec, Mapping):
        from nexteval.models.spec import build_model

        model = build_model(spec)
        if model is None:
            raise ValueError("model specification names no provider")
        return model
    if callable(getattr(spec, "complete", None)) and callable(getattr(spec, "describe", None)):
        return spec
    raise TypeError("model must be 'env', a provider specification, or a TextModel with callable complete and describe")


def _default_task_runner(runner_options: Mapping[str, Any] | None) -> Any:
    """The built-in task runner of the paper configuration.

    ``FallbackRunner(NativeToolRunner(...))``: prompt ``task-shared/1``, and
    the textbook-default autopilot spends what a failed session leaves.
    """
    from nexteval.agent.task_runner import NativeToolRunner
    from nexteval.engine.autopilot import FallbackRunner

    return FallbackRunner(NativeToolRunner(**dict(runner_options or {})))


def minimize(
    fun: Callable[..., float],
    x0: np.ndarray,
    args: tuple[Any, ...] = (),
    *,
    model: TextModel | Mapping[str, Any] | str | None = None,
    toolset: str | None = None,
    runner: Any | None = None,
    autonomy: str | None = None,
    options: Mapping[str, Any] | SolverOptions | None = None,
) -> DFOResult:
    """Minimize a scalar objective using agent-based derivative-free optimization.

    The numerical signature follows the familiar ``fun, x0, args, options``
    convention. One task runner owns the complete solve and its conversation.

    No supplied ``runner`` means the built-in model-driven task runner, with
    prompt ``task-shared/1`` and wrapped in ``FallbackRunner``. A supplied
    runner is used exactly as given (wrap it in ``FallbackRunner`` yourself for
    the paper wiring). External runners may manage their own authenticated
    model transport. ``toolset`` is ``"nexteval.toolset/1"`` (the default and only
    toolset).

    A decision is not a function evaluation: one method call can evaluate
    multiple points and observation tools evaluate none. Conflicting
    selections fail before evaluating ``fun``.
    """
    if not callable(fun):
        raise TypeError("fun must be callable")
    point = np.asarray(x0, dtype=float)
    if point.ndim != 1 or len(point) == 0 or not np.all(np.isfinite(point)):
        raise ValueError("x0 must be a nonempty one-dimensional array of finite values")
    if not isinstance(args, tuple):
        args = tuple(args)
    parsed = options if isinstance(options, SolverOptions) else SolverOptions.from_mapping(options)
    parsed.validate()
    if runner is not None and parsed.runner_options is not None:
        raise ValueError("Configure the supplied runner directly; runner_options would be ignored")
    if getattr(runner, "uses_external_model", False):
        if model is not None or parsed.model is not None:
            raise ValueError("Configure the external runner's model; minimize(model=...) would be ignored")
        if parsed.model_call_limit is not None or parsed.model_token_limit is not None:
            raise ValueError("External SDK runners cannot enforce in-process model call/token limits; "
                             "configure runner limits instead")
    if model is not None and parsed.model is not None:
        raise ValueError("Specify model= or options['model'], not both")
    if parsed.model is not None:
        model = _resolve_model(parsed.model)
    elif model is not None:
        model = _resolve_model(model)
    if parsed.toolset is not None:
        if toolset is not None and toolset != parsed.toolset:
            raise ValueError("toolset= conflicts with options['toolset']")
        toolset = parsed.toolset

    from nexteval.agent.task_runner import NativeToolRunner

    default_runner = runner is None
    if (default_runner or isinstance(getattr(runner, "wrapped_runner", runner), NativeToolRunner)) \
            and model is None:
        model = _resolve_model(None)
    if toolset is None:
        toolset = DEFAULT_TOOLSET
    if not isinstance(toolset, str):
        raise TypeError("toolset must be a toolset name")
    registry = resolve_toolset(toolset).with_analysis_helpers(parsed.analysis_helpers)
    if default_runner:
        runner = _default_task_runner(parsed.runner_options)

    # Resolve Solver 2.0 autonomy tier BEFORE any objective evaluation.
    from nexteval.autonomy import resolve_autonomy, runner_capabilities, runner_model_id

    if autonomy is not None:
        if "autonomy" in parsed._explicit_fields and parsed.autonomy != autonomy:
            raise ValueError("autonomy= conflicts with options['autonomy']")
        requested_autonomy = autonomy
    else:
        requested_autonomy = parsed.autonomy
    resolved_autonomy = resolve_autonomy(
        requested_autonomy,  # type: ignore[arg-type]
        capabilities=runner_capabilities(runner),
        model_id=runner_model_id(runner, model),
    )
    parsed = parsed.with_effective(toolset=toolset, autonomy=requested_autonomy)

    if resolved_autonomy.effective in ("hybrid", "full"):
        from nexteval.engine.workspace_episode import run_workspace_episode

        result = run_workspace_episode(
            fun,
            point,
            args,
            runner=runner,
            options=parsed,
            resolved_autonomy=resolved_autonomy,
            toolset_source=toolset,
        )
        result.option_schema = "nexteval.options/2"
        return result

    # Guided tier: if runner is a workspace runner, delegate cleanly to its guided harness
    guided_fn = getattr(runner, "guided_delegate", None)
    effective_runner = guided_fn() if callable(guided_fn) else runner

    from nexteval.engine.episode import run_task_episode

    result = run_task_episode(fun, point, args, runner=effective_runner, options=parsed,
                              registry=registry, text_model=model, toolset_source=toolset)
    result.option_schema = "nexteval.options/2"
    result.autonomy = resolved_autonomy.to_dict()
    return result
