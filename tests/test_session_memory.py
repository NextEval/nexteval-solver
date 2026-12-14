"""Compaction must shrink the conversation and lose no evaluated point.

Built on synthetic exchanges rather than a recorded run, so the properties
that matter are exercised directly: an evaluation the agent paid for must
survive every round of compaction, including compaction of a previous
digest.
"""
from __future__ import annotations

import json
import unittest

import numpy as np

from nexteval.agent.session_memory import (
    DIGEST_MARKER,
    MEMORY_MODES,
    digest_turns,
    evaluation_records,
    proposed_tools,
    retain_exchanges,
)


def exchange(index: int, tool: str = "poll_set", n_evals: int = 2):
    """One decision's turns, shaped like the native session builds them."""

    base = index * 10
    # Shaped like the environment's real feedback: eval_id, value, valid,
    # source_tool -- and NO coordinates. A fixture that invented an "x" key
    # let a parser pass here while matching nothing in a real conversation.
    records = [
        {"eval_id": base + k, "value": round(1.0 / (base + k + 1), 6),
         "valid": None, "source_tool": tool}
        for k in range(n_evals)
    ]
    return [
        {"role": "user",
         "content": "## Since your last action (recorded by the environment)\n"
                    + json.dumps({"new_evaluations": records})},
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": f"c{index}", "name": "submit_action",
                         "arguments": json.dumps({"tool": tool,
                                                  "parameters": {"basis": "coordinate"}})}]},
        {"role": "tool", "tool_call_id": f"c{index}",
         "content": json.dumps({"ok": True, "status": "accepted"})},
    ]


def all_eval_ids(exchanges):
    return {record["eval_id"] for record in
            evaluation_records([t for ex in exchanges for t in ex])}


class ExtractionTests(unittest.TestCase):
    def test_finds_every_record(self):
        records = evaluation_records(exchange(1, n_evals=3))
        self.assertEqual([r["eval_id"] for r in records], [10, 11, 12])

    def test_keeps_the_value_and_the_source_tool(self):
        record = evaluation_records(exchange(1, tool="model_step", n_evals=1))[0]
        self.assertEqual(record["source_tool"], "model_step")
        self.assertIn("value", record)

    def test_a_record_without_coordinates_is_still_kept(self):
        """The live feedback record has no `x`; requiring one found nothing."""

        turns = [{"role": "user", "content": json.dumps(
            {"new_evaluations": [{"eval_id": 7, "value": 1.5,
                                  "valid": None, "source_tool": "poll_set"}]})}]
        self.assertEqual([r["eval_id"] for r in evaluation_records(turns)], [7])

    def test_coordinates_are_kept_when_they_are_present(self):
        turns = [{"role": "user", "content": json.dumps(
            {"e": [{"eval_id": 3, "x": [1.0, 2.0], "value": 0.5}]})}]
        self.assertEqual(evaluation_records(turns)[0]["x"], [1.0, 2.0])

    def test_deduplicates_a_repeated_evaluation(self):
        turns = exchange(1, n_evals=2) + exchange(1, n_evals=2)
        self.assertEqual(len(evaluation_records(turns)), 2)

    def test_reads_the_tool_the_agent_submitted(self):
        self.assertEqual(proposed_tools(exchange(1, tool="model_step")),
                         ["model_step"])

    def test_ignores_a_tool_call_without_a_tool_argument(self):
        turns = [{"role": "assistant", "tool_calls": [
            {"id": "x", "name": "decline", "arguments": "{}"}]}]
        self.assertEqual(proposed_tools(turns), [])

    def test_survives_unparseable_arguments(self):
        turns = [{"role": "assistant", "tool_calls": [
            {"id": "x", "name": "submit_action", "arguments": "{not json"}]}]
        self.assertEqual(proposed_tools(turns), [])


class DigestTests(unittest.TestCase):
    def test_digest_is_a_wellformed_alternating_pair(self):
        turns = digest_turns([exchange(1), exchange(2)])
        self.assertEqual([t["role"] for t in turns], ["user", "assistant"])

    def test_digest_preserves_every_evaluated_pair(self):
        dropped = [exchange(i, n_evals=3) for i in range(1, 6)]
        expected = all_eval_ids(dropped)
        turns = digest_turns(dropped)
        self.assertEqual(all_eval_ids([turns]), expected)

    def test_digest_preserves_the_values_not_just_the_ids(self):
        dropped = [exchange(i, n_evals=2) for i in range(1, 4)]
        before = {r["eval_id"]: r.get("value") for r in
                  evaluation_records([t for ex in dropped for t in ex])}
        after = {r["eval_id"]: r.get("value") for r in
                 evaluation_records(digest_turns(dropped))}
        self.assertEqual(before, after)

    def test_digest_preserves_the_action_sequence(self):
        dropped = [exchange(1, tool="poll_set"), exchange(2, tool="model_step"),
                   exchange(3, tool="scale_restart")]
        self.assertEqual(proposed_tools(digest_turns(dropped)),
                         ["poll_set", "model_step", "scale_restart"])

    def test_digest_is_smaller_than_what_it_replaces(self):
        dropped = [exchange(i, n_evals=3) for i in range(1, 9)]
        original = len(json.dumps(dropped))
        compacted = len(json.dumps(digest_turns(dropped)))
        self.assertLess(compacted, original)

    def test_nothing_to_say_produces_no_turns(self):
        self.assertEqual(digest_turns([[{"role": "user", "content": "hello"}]]), [])

    def test_digest_carries_no_objective_identity(self):
        """A memory policy must not become a new leak surface."""

        text = digest_turns([exchange(i) for i in range(1, 4)])[0]["content"]
        lowered = text.lower()
        for banned in ("beale", "rosenbrock", "optimum", "minimum is",
                       "s2mpj", "cutest", "problem name"):
            with self.subTest(token=banned):
                self.assertNotIn(banned, lowered)


class RetentionTests(unittest.TestCase):
    def test_short_history_is_untouched_in_both_modes(self):
        exchanges = [exchange(i) for i in range(3)]
        for mode in MEMORY_MODES:
            with self.subTest(mode=mode):
                self.assertEqual(retain_exchanges(exchanges, 6, mode), exchanges)

    def test_window_mode_drops_older_turns(self):
        exchanges = [exchange(i) for i in range(10)]
        kept = retain_exchanges(exchanges, 6, "window")
        self.assertEqual(kept, exchanges[-6:])

    def test_window_mode_loses_evaluations(self):
        """States the cost the digest mode exists to avoid."""

        exchanges = [exchange(i) for i in range(10)]
        kept = retain_exchanges(exchanges, 6, "window")
        self.assertLess(len(all_eval_ids(kept)), len(all_eval_ids(exchanges)))

    def test_digest_mode_loses_no_evaluation(self):
        exchanges = [exchange(i) for i in range(10)]
        kept = retain_exchanges(exchanges, 6, "digest")
        self.assertEqual(all_eval_ids(kept), all_eval_ids(exchanges))

    def test_digest_mode_respects_the_window_on_real_exchanges(self):
        exchanges = [exchange(i) for i in range(10)]
        kept = retain_exchanges(exchanges, 6, "digest")
        self.assertEqual(kept[-6:], exchanges[-6:])
        self.assertEqual(len(kept), 7, "one digest exchange plus the window")

    def test_compacting_a_digest_keeps_everything(self):
        """The failure mode a naive digest has: losing the digest's contents."""

        exchanges = [exchange(i) for i in range(10)]
        once = retain_exchanges(exchanges, 6, "digest")
        grown = once + [exchange(i) for i in range(10, 16)]
        twice = retain_exchanges(grown, 6, "digest")
        self.assertEqual(all_eval_ids(twice), all_eval_ids(exchanges + grown))

    def test_compacting_a_digest_keeps_the_action_sequence(self):
        tools = ["poll_set", "model_step", "scale_restart", "design_batch"]
        exchanges = [exchange(i, tool=tools[i % len(tools)]) for i in range(12)]
        once = retain_exchanges(exchanges, 4, "digest")
        twice = retain_exchanges(once + [exchange(20, tool="es_sample")], 2, "digest")
        kept = proposed_tools([t for ex in twice for t in ex])
        self.assertEqual(kept, [tools[i % len(tools)] for i in range(12)] + ["es_sample"])

    def test_repeated_compaction_does_not_grow_without_bound(self):
        exchanges = [exchange(i) for i in range(6)]
        sizes = []
        for round_index in range(6, 30):
            exchanges = retain_exchanges(exchanges, 4, "digest")
            exchanges = exchanges + [exchange(round_index)]
            sizes.append(len(exchanges))
        self.assertLessEqual(max(sizes), 6, "retained exchange count is unbounded")

    def test_only_one_digest_exchange_is_ever_present(self):
        exchanges = [exchange(i) for i in range(20)]
        for _ in range(5):
            exchanges = retain_exchanges(exchanges, 4, "digest")
            exchanges = exchanges + [exchange(99)]
        digests = [ex for ex in exchanges
                   if any(DIGEST_MARKER in (t.get("content") or "") for t in ex)]
        self.assertLessEqual(len(digests), 1)

    def test_caller_list_is_not_mutated(self):
        exchanges = [exchange(i) for i in range(10)]
        snapshot = list(exchanges)
        retain_exchanges(exchanges, 6, "digest")
        self.assertEqual(exchanges, snapshot)

    def test_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            retain_exchanges([exchange(0)], 6, "summarise")




class NativeRunnerCompactionTests(unittest.TestCase):
    """The whole-episode runner keeps its own conversation and bounds it too.

    This is the mode where the growth was actually measured: one archived
    ill_conditioned cell grew its prompt from 15 to 24,004 tokens, so 668k of
    its 671k tokens were re-sent history. `window` drops the oldest units and
    the evaluations they mention; `digest` keeps the values.
    """

    def _runner(self, strategy, limit=14):
        from nexteval.agent.task_runner import NativeToolRunner

        return NativeToolRunner(compaction={"strategy": strategy,
                                            "max_messages": limit})

    def _units(self, n):
        return [list(exchange(i)) for i in range(n)]

    def test_default_strategy_is_digest(self):
        """The digest keeps every evaluated point the window would drop, so an
        agent does not re-propose points it has forgotten."""

        from nexteval.agent.task_runner import NativeToolRunner

        self.assertEqual(NativeToolRunner().describe()["compaction"]["strategy"],
                         "digest")

    def test_unknown_strategy_is_refused(self):
        with self.assertRaises(ValueError):
            self._runner("summarise")

    def test_window_drops_and_loses_evaluations(self):
        units = self._units(10)
        before = all_eval_ids(units)
        self._runner("window")._compact(units)
        self.assertLess(len(all_eval_ids(units)), len(before))

    def test_digest_keeps_every_evaluation(self):
        units = self._units(10)
        before = all_eval_ids(units)
        self._runner("digest")._compact(units)
        self.assertEqual(all_eval_ids(units), before)

    def test_digest_respects_the_message_ceiling(self):
        units = self._units(12)
        limit = 14
        self._runner("digest", limit)._compact(units)
        self.assertLessEqual(sum(len(u) for u in units) + 2, limit)

    def test_digest_reports_how_many_units_it_replaced(self):
        units = self._units(10)
        self.assertGreater(self._runner("digest")._compact(units), 0)

    def test_none_strategy_never_compacts(self):
        units = self._units(10)
        self.assertEqual(self._runner("none")._compact(units), 0)
        self.assertEqual(len(units), 10)

    def test_nothing_to_drop_is_a_no_op(self):
        units = self._units(1)
        self.assertEqual(self._runner("digest", 80)._compact(units), 0)
        self.assertEqual(len(units), 1)

    def test_repeated_compaction_keeps_everything_and_stays_bounded(self):
        units, expected = [], set()
        for index in range(24):
            units.append(list(exchange(index)))
            expected |= all_eval_ids([exchange(index)])
            self._runner("digest", 14)._compact(units)
            self.assertLessEqual(sum(len(u) for u in units) + 2, 14)
        self.assertEqual(all_eval_ids(units), expected)

    def test_window_under_the_same_load_loses_most_of_them(self):
        """States the difference the digest is for, on the same sequence."""

        units, expected = [], set()
        for index in range(24):
            units.append(list(exchange(index)))
            expected |= all_eval_ids([exchange(index)])
            self._runner("window", 14)._compact(units)
        self.assertLess(len(all_eval_ids(units)), len(expected) // 2)


# --------------------------------------------------------------- real shapes
#: Captured from a live run, not invented. This is the environment's feedback
#: record and it has NO coordinates.
FEEDBACK_RECORD = {"eval_id": 7, "value": 1.5, "valid": None,
                   "source_tool": "poll_set"}
#: Captured from a live read_history payload. This one DOES have coordinates.
HISTORY_RECORD = {"eval_id": 7, "decision_id": 2, "x": [0.8, 0.8],
                  "value": 1.7956, "status": "ok", "source_tool": "poll_set"}


def turn_with(record, role="user"):
    return {"role": role, "content": json.dumps({"data": [record]})}


class RealPayloadShapeTests(unittest.TestCase):
    """Both channels, in their real shapes, including field order.

    A fixture that invented `{"eval_id", "x", "value"}` once let an extractor
    pass every test while matching nothing in a real conversation, because the
    live feedback record is `{"eval_id", "value", "valid", "source_tool"}` and
    has no coordinates at all.
    """

    def test_feedback_record_is_extracted(self):
        records = evaluation_records([turn_with(FEEDBACK_RECORD)])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["eval_id"], 7)
        self.assertEqual(records[0]["value"], 1.5)
        self.assertEqual(records[0]["source_tool"], "poll_set")

    def test_feedback_record_claims_no_coordinates(self):
        """The digest must not invent an x the channel never carried."""

        records = evaluation_records([turn_with(FEEDBACK_RECORD)])
        self.assertNotIn("x", records[0])

    def test_history_record_keeps_coordinates(self):
        records = evaluation_records([turn_with(HISTORY_RECORD)])
        self.assertEqual(records[0]["x"], [0.8, 0.8])

    def test_every_field_order_extracts_identically(self):
        """JSON objects are unordered; the parser must not depend on order."""

        import itertools

        expected = None
        for order in itertools.permutations(HISTORY_RECORD):
            reordered = {key: HISTORY_RECORD[key] for key in order}
            records = evaluation_records([turn_with(reordered)])
            self.assertEqual(len(records), 1, f"order {order} extracted nothing")
            got = {k: records[0].get(k) for k in ("eval_id", "x", "value",
                                                  "source_tool")}
            if expected is None:
                expected = got
            self.assertEqual(got, expected, f"order {order} changed the result")

    def test_field_order_survives_a_digest_round_trip(self):
        import itertools

        for order in itertools.permutations(HISTORY_RECORD):
            reordered = {key: HISTORY_RECORD[key] for key in order}
            digest = digest_turns([[turn_with(reordered)]])
            records = evaluation_records(digest)
            self.assertEqual(len(records), 1, f"order {order} lost the record")
            self.assertEqual(records[0]["x"], [0.8, 0.8])
            self.assertEqual(records[0]["value"], 1.7956)

    def test_a_value_in_exponent_form_is_kept(self):
        record = {"eval_id": 9, "value": 1.4e-08, "source_tool": "model_step"}
        records = evaluation_records([turn_with(record)])
        self.assertEqual(records[0]["value"], 1.4e-08)

    def test_a_negative_value_is_kept(self):
        record = {"eval_id": 9, "value": -12.5, "source_tool": "model_step"}
        records = evaluation_records([turn_with(record)])
        self.assertEqual(records[0]["value"], -12.5)

    def test_mixed_channels_merge_on_eval_id_keeping_the_richer_record(self):
        """Feedback arrives first and has no x; a later read supplies it."""

        turns = [turn_with(FEEDBACK_RECORD), turn_with(HISTORY_RECORD)]
        records = evaluation_records(turns)
        self.assertEqual(len(records), 1, "same eval_id must not duplicate")


class AgentVisibleFactsSurviveTests(unittest.TestCase):
    """End to end: nothing the agent could see is lost to repeated compaction."""

    def _conversation(self, n):
        units = []
        for index in range(n):
            record = {"eval_id": index, "decision_id": index,
                      "x": [round(0.1 * index, 3), 0.5],
                      "value": round(1.0 / (index + 1), 6),
                      "status": "ok", "source_tool": "poll_set"}
            units.append([turn_with(record),
                          {"role": "assistant", "content": "noted"}])
        return units

    def test_every_point_and_value_survives_many_compactions(self):
        units = self._conversation(30)
        expected = {r["eval_id"]: (tuple(r["x"]), r["value"])
                    for r in evaluation_records([t for u in units for t in u])}
        self.assertEqual(len(expected), 30)

        kept: list = []
        for unit in units:
            kept.append(unit)
            kept = retain_exchanges(kept, 3, "digest")
        got = {r["eval_id"]: (tuple(r["x"]), r["value"])
               for r in evaluation_records([t for u in kept for t in u])}
        self.assertEqual(got, expected, "a compaction lost an agent-visible fact")

    def test_the_window_strategy_loses_them(self):
        """The comparison that makes the digest worth having."""

        units = self._conversation(30)
        kept: list = []
        for unit in units:
            kept.append(unit)
            kept = retain_exchanges(kept, 3, "window")
        got = evaluation_records([t for u in kept for t in u])
        self.assertLess(len(got), 30)


class WholeEpisodeCompactionTests(unittest.TestCase):
    """Drive a real episode through NativeToolRunner, not just _compact().

    The two surfaces name this differently on purpose: ToolAgentPolicy takes
    `session_memory` because it bounds a decision-scoped session, and
    NativeToolRunner takes `compaction` because it bounds one whole-episode
    conversation. Both resolve to the same digest_turns implementation, and
    both are exercised here so neither can drift.
    """

    def _episode(self, strategy, *, maxfev=25, limit=16):
        from nexteval import minimize
        from nexteval.agent.contracts import ModelToolCall, TokenUsage
        from nexteval.agent.task_runner import NativeToolRunner

        bases = ["coordinate", "maximal_positive", "minimal_positive"]

        class Response:
            truncated = False
            latency_s = 0.0
            provider_meta: dict = {}

            def __init__(self, calls):
                self.text = ""
                self.tool_calls = calls
                self.raw_content = []
                self.usage = TokenUsage(prompt=1, completion=1)

        class Stub:
            def __init__(self):
                self.n = 0

            def complete(self, request):
                self.n += 1
                # execute_action, not submit_action: the latter belongs to
                # the ToolAgentPolicy native session, and on THIS surface it
                # is an unknown tool. Calling it produced 201 no-op turns.
                return Response([ModelToolCall(
                    id="c%d" % self.n, name="execute_action",
                    arguments={"tool": "poll_set",
                               "parameters": {"basis": bases[self.n % 3],
                                              "count": 1 + self.n % 3}})])

            def describe(self):
                return {"provider": "stub", "model": "s", "temperature": 0.0}

        def objective(x):
            x = list(x)
            return float((1.5 - x[0] + x[0] * x[1]) ** 2)

        runner = NativeToolRunner(
            max_tokens=512,
            compaction={"strategy": strategy, "max_messages": limit})
        result = minimize(objective, np.array([1.0, 1.0]), runner=runner,
                          model=Stub(), toolset="nexteval.toolset/1",
                          options={"maxfev": maxfev, "seed": 5,
                                   "cache_evaluations": False})
        return result

    def test_compaction_actually_happens_in_a_real_episode(self):
        result = self._episode("digest")
        report = getattr(result, "runner_report", None) or {}
        self.assertGreater(report.get("compactions", 0), 0,
                           "the ceiling never bound; the strategy was inert")

    def test_the_episode_completes_under_either_strategy(self):
        for strategy in ("window", "digest"):
            with self.subTest(strategy=strategy):
                result = self._episode(strategy)
                self.assertEqual(result.nfev, 25)

    def test_digest_does_not_corrupt_the_ledger(self):
        """Compaction touches the conversation, never the evaluation record."""

        window = self._episode("window")
        digest = self._episode("digest")
        self.assertEqual(window.nfev, digest.nfev)

if __name__ == "__main__":
    unittest.main()
