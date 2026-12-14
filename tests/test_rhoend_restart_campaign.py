"""A resolution restart must end the campaign that provoked it.

Observed in real traces: when the radius reaches rhoend and a restart is
available, the environment resets its radius and trust-region state and
the episode continues — but the ACTIVE method object keeps the delta, rho
and interpolation set it had at the floor. The very next step of the same
campaign is planned at the collapsed resolution (a geometry step annotated
delta = 1e-12 immediately after a restart to 0.414), the method writes
that stale state back over the freshly reset book when it finishes, and
the following campaign resumes from it. The restart buys nothing and the
evaluations after it are spent at a resolution the run has just declared
exhausted.

Contracts pinned here:
- a restart inside run_trust_region terminates that campaign, with a stop
  reason naming the restart;
- no step of that campaign is planned after the restart;
- the method's stale state does NOT reach the method book;
- the next campaign, under auto or reset, starts from the restored radius
  rather than the collapsed one;
- the budget and the ledger are untouched by the change: nfev equals the
  ledger length and the number of objective calls;
- a non-trust-region campaign that provokes a restart also ends, but only
  the trust region's book entry is forgotten: that entry IS the abandoned
  resolution (delta, rho, interpolation set), while a measured step scale
  or poll length stays meaningful across a radius reset.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nexteval import minimize


class Recorder:
    def __init__(self, calls) -> None:
        self.calls = list(calls)
        self.results: list[dict] = []
        self.gateway = None
        #: Every run writes its trace here, so nothing lands in the repo.
        #: The handle lives as long as the recorder, which the test keeps
        #: for the whole assertion phase.
        self.tempdir = tempfile.TemporaryDirectory(prefix="nexteval-test-")
        self.run_dir = self.tempdir.name

    def describe(self):
        return {"harness_id": "recorder", "harness_version": "1"}

    def run(self, task, gateway):
        self.gateway = gateway
        for name, arguments in self.calls:
            gateway.begin_turn()
            self.results.append(gateway.call(name, arguments))
            if gateway.done:
                break
        return {"calls": len(self.results)}


def _cusp(x):
    """A non-smooth valley floor: model steps keep failing, the kernel
    radius falls to rhoend and the run restarts INSIDE a campaign — the
    situation the contracts below are about."""

    x = np.asarray(x, dtype=float)
    return float(1.0 + abs(x[0]) ** 0.5 + 0.1 * x[1] * x[1])


def _run(calls, fn=_cusp, **options):
    runner = Recorder(calls)
    minimize(fn, np.array([1.0, -1.0]), runner=runner, toolset="nexteval.toolset/1",
             options={"maxfev": 120, "seed": 5, "trace": "trajectory",
                      "run_dir": runner.run_dir, "rhoend": 1e-2, "rhobeg": 0.1,
                      "rhoend_restarts": 2, **options})
    return runner


def _trace_events(episode):
    """Every trace event of this run, in the order it was written."""

    writer = getattr(episode, "_trace", None)
    directory = getattr(writer, "directory", None) or getattr(
        writer, "path", None)
    if directory is None:
        raise AssertionError("trace directory not reachable")
    events = Path(str(directory)) / "events.jsonl"
    if not events.exists():
        raise AssertionError(f"no events file at {events}")
    return [json.loads(line)
            for line in events.read_text().splitlines() if line]


def _episode(runner):
    for attribute in vars(runner.gateway).values():
        if hasattr(attribute, "_restarts_used") and hasattr(attribute, "_book"):
            return attribute
    raise AssertionError("episode not reachable")


class RestartOutsideACampaign(unittest.TestCase):
    """A restart reached outside a campaign, with state already saved.

    The campaign path is not the only way to reach a restart, and the
    interesting case is when the trust region HAS a saved entry: dropping
    it must work on a book that carries one, not only on the empty book a
    mid-campaign restart happens to present.
    """

    def test_forget_handles_a_populated_book(self) -> None:
        from nexteval.engine.method_book import MethodBook

        book = MethodBook()
        book.put("trust_region", {"delta": 1e-12, "rho": 1e-12,
                                  "y_ids": [1, 2, 3]})
        self.assertIsNotNone(book.get("trust_region"))
        book.forget("trust_region")            # must not raise
        self.assertIsNone(book.get("trust_region"))
        book.forget("trust_region")            # idempotent
        self.assertIsNone(book.get("trust_region"))

    def test_restart_drops_state_saved_by_an_earlier_campaign(self) -> None:
        # The book carries a real entry from a completed campaign; a later
        # restart must drop it even though no campaign is running.
        runner = _run([("run_trust_region", {"max_evaluations": 10})])
        self.addCleanup(runner.tempdir.cleanup)
        episode = _episode(runner)
        if episode._book.get("trust_region") is None:
            episode._book.put("trust_region",
                              {"delta": 1e-12, "rho": 1e-12, "y_ids": []})
        self.assertIsNotNone(episode._book.get("trust_region"))
        episode._state.radius = float(episode._options.rhoend) / 2.0
        before = episode._restarts_used
        status = episode._natural_status(False)
        self.assertIsNone(status, "a restart was available")
        self.assertEqual(episode._restarts_used, before + 1)
        self.assertIsNone(episode._book.get("trust_region"),
                          "the abandoned resolution survived the restart")


class RestartEndsTheCampaign(unittest.TestCase):
    SCRIPT = [("run_trust_region", {"max_evaluations": 60}),
              ("run_trust_region", {"max_evaluations": 20})]

    def _run_until_restart(self):
        runner = _run(self.SCRIPT)
        # The trace must outlive every assertion that reads it.
        self.addCleanup(runner.tempdir.cleanup)
        episode = _episode(runner)
        return runner, episode

    def test_restart_terminates_the_campaign_that_provoked_it(self) -> None:
        runner, episode = self._run_until_restart()
        self.assertGreater(episode._restarts_used, 0,
                           "fixture must provoke at least one restart")
        first = runner.results[0]
        self.assertTrue(first.get("ok"), first)
        self.assertEqual(first["stop_reason"], "rhoend_restart",
                         "the campaign must end when the run restarts")

    def test_no_step_is_planned_after_the_restart(self) -> None:
        runner, episode = self._run_until_restart()
        steps = runner.results[0].get("steps") or []
        radii = [step.get("radius_after") for step in steps
                 if step.get("radius_after") is not None]
        self.assertTrue(radii)
        # Once the radius is restored, the campaign is over: no step may
        # follow with a radius back at the floor.
        restored = max(radii)
        tail = radii[radii.index(restored) + 1:]
        self.assertFalse([r for r in tail if r < restored * 1e-3],
                         f"steps planned at the collapsed radius: {tail}")

    def test_the_provoking_campaign_reports_no_continuation(self) -> None:
        # Checked on the campaign that provoked the restart, not on the
        # book at the end of the run: a later campaign could otherwise
        # refill the entry and hide the overwrite.
        runner, _episode_ = self._run_until_restart()
        first = runner.results[0]
        self.assertEqual(first["stop_reason"], "rhoend_restart")
        self.assertIsNone(first.get("continuation"),
                          "the discarded resolution was written back")

    def test_no_decision_of_that_campaign_follows_the_restart(self) -> None:
        # Read in TRACE ORDER: after the restart transition, no decision
        # may carry the campaign id that was running.
        runner, episode = self._run_until_restart()
        events = _trace_events(episode)
        campaign_of = {}
        for event in events:
            if event["type"] == "transition":
                payload = event["payload"]
                campaign = (payload.get("campaign") or {}).get("id")
                if campaign is not None:
                    campaign_of[payload["decision_id"]] = campaign
        seen_restart = None
        offenders = []
        for event in events:
            payload = event["payload"]
            if event["type"] == "transition":
                reason = (payload.get("radius") or {}).get("reason")
                if reason == "rhoend_restart" and seen_restart is None:
                    seen_restart = campaign_of.get(payload["decision_id"])
                    continue
            if seen_restart is None:
                continue
            if event["type"] == "decision":
                campaign = (payload.get("campaign") or {}).get("id")
                if campaign == seen_restart:
                    offenders.append(payload.get("decision_id"))
        self.assertFalse(offenders,
                         f"campaign {seen_restart} planned after the "
                         f"restart at decisions {offenders}")

    def test_next_campaign_starts_from_the_restored_radius(self) -> None:
        runner, episode = self._run_until_restart()
        second = runner.results[1]
        if not second.get("ok"):
            self.skipTest("the second campaign did not run on this fixture")
        # The summary reports the campaign's FINAL delta, which may be at
        # the floor again; what must hold is that it WORKED above the
        # floor after the restart instead of resuming the collapsed state.
        steps = second.get("steps") or []
        radii = [float(step["radius_after"]) for step in steps
                 if step.get("radius_after") is not None]
        self.assertTrue(radii, "the second campaign planned no step")
        restored = float(episode._state.initial_radius)
        self.assertGreaterEqual(
            radii[0], restored * 0.9,
            "the next campaign did not start from the restored radius")
        self.assertGreater(radii[0], float(episode._options.rhoend),
                           "the next campaign started at the floor")

    def test_budget_ledger_and_campaign_counts_agree(self) -> None:
        calls = {"n": 0}

        def counted(x):
            calls["n"] += 1
            return _cusp(x)

        runner = Recorder(self.SCRIPT)
        self.addCleanup(runner.tempdir.cleanup)
        result = minimize(counted, np.array([1.0, -1.0]), runner=runner,
                          toolset="nexteval.toolset/1",
                          options={"maxfev": 120, "seed": 5,
                                   "trace": "trajectory",
                                   "run_dir": runner.run_dir,
                                   "rhoend": 1e-2, "rhoend_restarts": 2})
        episode = _episode(runner)
        ledger = len(episode._state.history)
        self.assertEqual(int(result.nfev), ledger)
        self.assertEqual(int(result.nfev), calls["n"])
        per_campaign = sum(int(r.get("evaluations") or 0)
                           for r in runner.results if r.get("ok"))
        fresh = len([v for v in episode._state.history.records if v.valid])
        self.assertLessEqual(per_campaign, ledger)
        self.assertLessEqual(fresh, ledger)
        json.dumps(runner.results[0], default=str)


if __name__ == "__main__":
    unittest.main()
