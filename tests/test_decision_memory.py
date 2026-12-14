"""Bounded decision memory: separate from the ledger, queryable, safe.

The evaluation ledger is the mechanical (x, f, status, attribution) record;
the decision memory records what was DECIDED — including rejections — and is
exposed only as a bounded read (`decision_log` observation, also
servable through the session's diagnostic reads within its budgets).
"""
from __future__ import annotations

import unittest

import numpy as np



def _sphere(x):
    return float(np.asarray(x) @ np.asarray(x))


class DecisionMemoryTests(unittest.TestCase):
    def test_window_is_bounded(self) -> None:
        from nexteval.engine.decisions import DecisionMemory

        memory = DecisionMemory(maxlen=4)
        for index in range(9):
            memory.append(
                decision_id=index + 1, decided_by="task-agent", fallback_kind=None,
                tool="poll_set", parameters={}, purpose="", rationale="r" * 500,
                errors=[], eval_ids=[index + 1], cache_hits=0, improved=False,
                ratio=None, radius_reason="no_improvement", radius_after=0.1,
            )
        view = memory.view(count=10)
        self.assertEqual(view["total_decisions"], 9)
        self.assertEqual(view["window"], 4)
        self.assertTrue(all(len(r["rationale"]) <= 200 for r in view["recent"]))


if __name__ == "__main__":
    unittest.main()
