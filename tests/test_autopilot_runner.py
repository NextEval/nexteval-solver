"""The model-free autopilot's strategy loop against a scripted gateway.

Offline and deterministic; the gateway is a fake that answers each call from
a script, so these tests pin the runner's decisions, not the kernel's.
"""
from __future__ import annotations

import unittest

from nexteval.engine.autopilot import AutopilotRunner


class ScriptedGateway:
    """Campaigns spend what ``spend(name, arguments, gateway)`` returns."""

    def __init__(self, spend, *, budget: int = 60, f_best: float = 1.0,
                 reads: int | None = None) -> None:
        self.spend = spend
        self.remaining = budget
        self.f_best = f_best
        self.calls: list[tuple[str, dict]] = []
        self.finalized = False
        self.reads_left = reads
        self.refused_reads = 0

    @property
    def done(self) -> bool:
        return self.finalized or self.remaining <= 0

    def begin_turn(self) -> None:
        pass

    def call(self, name, arguments=None):
        arguments = dict(arguments or {})
        if name == "get_situation":
            if self.reads_left is not None:
                if self.reads_left <= 0:
                    self.refused_reads += 1
                    return {"ok": False, "error": "read-result byte budget exhausted; acting "
                                                  "(execute_action/finalize) remains available"}
                self.reads_left -= 1
            return {"ok": True, "data": {"budget": {"remaining": self.remaining},
                                         "incumbent": {"f_best": self.f_best},
                                         "model": {}, "readiness": {}}}
        self.calls.append((name, arguments))
        if name == "finalize":
            self.finalized = True
            return {"ok": True, "terminated": True}
        spent, stop = self.spend(name, arguments, self)
        spent = min(spent, self.remaining)
        self.remaining -= spent
        return {"ok": True, "evaluations": spent, "stop_reason": stop,
                "remaining_objective_evaluations": self.remaining, "f_best_after": self.f_best}


def _campaigns(gateway):
    return [name if name != "execute_action" else arguments["tool"]
            for name, arguments in gateway.calls]


class EscalationLadder(unittest.TestCase):

    def test_finalizes_only_when_nothing_can_spend(self):
        gateway = ScriptedGateway(lambda name, arguments, gateway: (0, "stalled"), budget=40)
        AutopilotRunner().run({"dimension": 2}, gateway)
        names = _campaigns(gateway)
        self.assertEqual(names[-1], "finalize")
        self.assertLess(len(names), 20, names)
        self.assertEqual(gateway.remaining, 40)


class RefusedReads(unittest.TestCase):
    def test_exhausted_reads_do_not_end_the_run(self):
        # Many short campaigns exhaust the read budget; acting stays
        # available and the runner spends the budget on what the campaign
        # results report, reading nothing more.
        gateway = ScriptedGateway(lambda name, arguments, gateway: (3, "evaluation_cap"),
                                  budget=60, reads=4)
        AutopilotRunner().run({"dimension": 2}, gateway)
        self.assertEqual(gateway.remaining, 0)
        self.assertNotIn("finalize", _campaigns(gateway))
        self.assertEqual(gateway.refused_reads, 1)

    def test_a_first_refused_read_still_ends_the_run(self):
        gateway = ScriptedGateway(lambda name, arguments, gateway: (3, "evaluation_cap"),
                                  budget=60, reads=0)
        AutopilotRunner().run({"dimension": 2}, gateway)
        self.assertEqual(gateway.calls, [])


if __name__ == "__main__":
    unittest.main()
