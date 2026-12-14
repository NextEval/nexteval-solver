from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nexteval.api import minimize
from nexteval.result import DFOResult


def scipy_method(
    fun: Callable[..., float],
    x0: Any,
    args: tuple[Any, ...] = (),
    callback: Callable[[DFOResult], Any] | None = None,
    **options: Any,
) -> DFOResult:
    """Callable-method adapter for ``scipy.optimize.minimize`` wrappers.

    A model must be configured in options or the provider environment, just
    as for :func:`nexteval.minimize`. ``callback`` is accepted because SciPy
    always passes it, but a task episode has no per-iteration hook: a
    callback other than ``None`` is refused.
    """

    if callback is not None:
        raise ValueError("callback is not supported: a task episode has no per-iteration hook")
    ignored = {"jac", "hess", "hessp", "bounds", "constraints", "tol"}
    solver_options = {key: value for key, value in options.items() if key not in ignored}
    return minimize(fun, x0, args=args, options=solver_options)
