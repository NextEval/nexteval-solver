"""Python campaign facade for ``hybrid`` autonomy mode (Solver 2.0).

Executes stateful trusted kernel campaigns on the exact same shared ledger
and budget as raw ``fun(x)`` calls.
"""
from __future__ import annotations

from typing import Any

from nexteval.runtime.client import BridgeClient
from nexteval.runtime.telemetry import record_call


class Campaigns:
    """Thin client facade forwarding campaign calls over the AF_UNIX bridge."""

    def __init__(self, client: BridgeClient) -> None:
        self._client = client

    def trust_region(self, *, max_evaluations: int = 12, continuation: str = "auto", **kwargs: Any) -> dict[str, Any]:
        record_call("campaigns.trust_region")
        return self._client.run_campaign(
            "run_trust_region",
            {"max_evaluations": int(max_evaluations), "continuation": str(continuation), **kwargs},
        )

    def line_search(self, *, max_evaluations: int = 8, **kwargs: Any) -> dict[str, Any]:
        record_call("campaigns.line_search")
        return self._client.run_campaign(
            "run_line_search",
            {"max_evaluations": int(max_evaluations), **kwargs},
        )

    def poll_sweep(self, *, max_evaluations: int = 8, **kwargs: Any) -> dict[str, Any]:
        record_call("campaigns.poll_sweep")
        return self._client.run_campaign(
            "run_poll_sweep",
            {"max_evaluations": int(max_evaluations), **kwargs},
        )

    def coordinate_search(self, *, max_evaluations: int = 8, **kwargs: Any) -> dict[str, Any]:
        record_call("campaigns.coordinate_search")
        return self._client.run_campaign(
            "run_coordinate_search",
            {"max_evaluations": int(max_evaluations), **kwargs},
        )

    def geometry_rebuild(self, *, max_evaluations: int = 6, **kwargs: Any) -> dict[str, Any]:
        record_call("campaigns.geometry_rebuild")
        return self._client.run_campaign(
            "run_geometry_rebuild",
            {"max_evaluations": int(max_evaluations), **kwargs},
        )

    def newton_jump(self, **kwargs: Any) -> dict[str, Any]:
        record_call("campaigns.newton_jump")
        return self._client.run_campaign("newton_jump", dict(kwargs))
