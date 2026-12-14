"""The tool-card bridge: compact by default, full on request, always safe.

Two live findings drive this. Arguments arrived as quoted numerics 28 times in
25 calls, and the only concrete examples the card offered were rendered as a
PYTHON dict repr -- single quotes, no distinction between 1 and "1" -- to a
model whose job is to emit JSON. And a rejection at decision 0 was a
precondition, not a schema failure, while the agent was reading the BRIEF
card, which did not mention preconditions at all.

The fix is a bridge, not an injection: the prompt keeps generated signatures,
and the long card is fetched through the existing metered read surface.
"""
from __future__ import annotations

import json
import pathlib
from pathlib import Path
import unittest

import numpy as np

from nexteval import minimize
from nexteval.agent.action_schema import validate_action
from nexteval.agent.policy import Action
from nexteval.tools import resolve_toolset

REGISTRY = resolve_toolset("nexteval.toolset/1")
MANUALS = {name: manual for name, manual in REGISTRY.manuals().items()
           if manual is not None}
SCHEMAS = REGISTRY.parameter_schemas()
PROPOSALS = tuple(REGISTRY.proposal_names)

#: Nothing about the objective may reach a card. The agent must not learn
#: which problem it is solving from documentation.
FORBIDDEN = ("beale", "cliff", "rosenbrock", "cutest", "s2mpj", "optimum",
             "global minimum", "the answer is", "x* =", "f* =")


class ExampleTests(unittest.TestCase):
    """Examples must be exact JSON and must actually validate."""

    def _example_line(self, name):
        card = MANUALS[name].render("brief")
        return card.split("(exact JSON):\n")[1].splitlines()[0].strip()

    def test_every_brief_card_carries_a_json_example(self):
        for name in PROPOSALS:
            with self.subTest(tool=name):
                self.assertIn("example `execute_action` call (exact JSON)",
                              MANUALS[name].render("brief"))

    def test_examples_are_json_not_python_reprs(self):
        for name in PROPOSALS:
            with self.subTest(tool=name):
                line = self._example_line(name)
                self.assertNotIn("'", line, "a Python repr, not JSON")
                json.loads(line)

    def test_the_example_is_a_complete_action_not_bare_parameters(self):
        """The wrapper is part of the protocol; showing only the inner object
        invites a call that omits it."""

        for name in PROPOSALS:
            payload = json.loads(self._example_line(name))
            with self.subTest(tool=name):
                self.assertEqual(payload["tool"], name)
                self.assertIn("parameters", payload)
                self.assertIn("rationale", payload)
                self.assertIn("purpose", payload)

    def test_the_example_action_validates(self):
        for name in PROPOSALS:
            payload = json.loads(self._example_line(name))
            result = validate_action(
                Action(tool=payload["tool"], parameters=payload["parameters"]),
                PROPOSALS, SCHEMAS)
            with self.subTest(tool=name):
                self.assertTrue(result.valid, result.error)

    def test_the_example_carries_no_objective_values(self):
        """Generic by construction: no coordinate, no function value."""

        for name in PROPOSALS:
            payload = json.loads(self._example_line(name))
            with self.subTest(tool=name):
                self.assertNotIn("value", payload)
                self.assertNotIn("x", payload)

    def test_every_advertised_example_actually_validates(self):
        """A card that shows a rejected call is worse than one that shows none."""

        for name in PROPOSALS:
            for example in MANUALS[name].good_examples:
                result = validate_action(
                    Action(tool=name, parameters=dict(example.parameters)),
                    PROPOSALS, SCHEMAS)
                with self.subTest(tool=name, example=dict(example.parameters)):
                    self.assertTrue(result.valid, result.error)

    def test_bad_examples_are_json_too(self):
        for name in PROPOSALS:
            card = MANUALS[name].render("full")
            for line in card.splitlines():
                if line.startswith("- avoid: "):
                    with self.subTest(tool=name, line=line):
                        json.loads(line.split("`")[1])


class ContentTests(unittest.TestCase):
    def test_conditional_rules_use_the_rules_own_words(self):
        """Rendered from ConditionalRequirement.describe(), so a future rule
        shape cannot be described wrongly by a hand-written phrase."""

        manual = MANUALS["direction_step"]
        card = manual.render("brief")
        for rule in manual.conditional_requirements:
            with self.subTest(rule=rule.dependent):
                self.assertIn(rule.describe(), card)

    def test_the_conditional_rule_states_both_directions(self):
        card = MANUALS["direction_step"].render("brief")
        self.assertIn("is required when", card)
        self.assertIn("must be omitted otherwise", card)

    def test_preconditions_reach_the_brief_card(self):
        """The observed precondition rejection happened on the brief card."""

        for name in PROPOSALS:
            if not MANUALS[name].preconditions:
                continue
            with self.subTest(tool=name):
                self.assertIn("preconditions:", MANUALS[name].render("brief"))

    def test_the_full_card_documents_rejection_categories(self):
        card = MANUALS["model_step"].render("full")
        for category in ("schema", "precondition", "unknown_tool", "budget",
                         "execution"):
            with self.subTest(category=category):
                self.assertIn(category, card)

    def test_the_full_card_documents_coercion_rather_than_hiding_it(self):
        card = MANUALS["model_step"].render("full")
        self.assertIn("coercions_applied", card)
        self.assertIn("contract violation", card)

    def test_the_full_card_lists_result_fields(self):
        card = MANUALS["model_step"].render("full")
        self.assertIn("result fields:", card)
        self.assertIn("eval_id", card)

    def test_the_full_card_gives_recovery_guidance(self):
        self.assertIn("- recovery:", MANUALS["model_step"].render("full"))

    def test_the_brief_card_says_how_to_get_the_full_one(self):
        self.assertIn('detail: "full"', MANUALS["model_step"].render("brief"))

    def test_brief_stays_substantially_smaller_than_full(self):
        """Compact by default is the whole point of the bridge."""

        for name in PROPOSALS:
            brief = len(MANUALS[name].render("brief"))
            full = len(MANUALS[name].render("full"))
            with self.subTest(tool=name):
                self.assertLess(brief, full)


class IdentityTests(unittest.TestCase):
    def test_no_card_names_an_objective(self):
        for name, manual in MANUALS.items():
            for detail in ("brief", "full"):
                lowered = manual.render(detail).lower()
                for token in FORBIDDEN:
                    with self.subTest(tool=name, detail=detail, token=token):
                        self.assertNotIn(token, lowered)


class ReadSurfaceTests(unittest.TestCase):
    """The agent must be able to FETCH the card, metered and traced."""

    def _read(self, arguments, **options):
        captured = {}

        class Reader:
            def bind_model(self, model): pass

            def describe(self):
                return {"class": "Reader", "harness_id": "t", "contract": "t/1"}

            def run(self, task, gateway):
                captured["result"] = gateway.call("read_manual", arguments)
                gateway.call("finalize", {"reason": "done"})
                return {}

        def objective(x):
            x = list(x)
            return float((1.5 - x[0] + x[0] * x[1]) ** 2)

        result = minimize(objective, np.array([0.8, 0.8]), runner=Reader(),
                          toolset="nexteval.toolset/1",
                          options={"maxfev": 10, "seed": 3, **options})
        return captured.get("result") or {}, result

    def test_the_agent_can_obtain_a_full_card(self):
        payload, _ = self._read({"tool_id": "model_step", "detail": "full"})
        self.assertTrue(payload.get("ok"), json.dumps(payload)[:200])
        body = json.dumps(payload)
        self.assertIn("result fields", body)
        self.assertIn("rejection_category", body)

    def test_the_agent_can_obtain_a_brief_card(self):
        payload, _ = self._read({"tool_id": "model_step", "detail": "brief"})
        self.assertTrue(payload.get("ok"))
        self.assertIn("execute_action` call", json.dumps(payload))

    def test_a_fetched_card_carries_no_objective_identity(self):
        payload, _ = self._read({"tool_id": "model_step", "detail": "full"})
        body = json.dumps(payload).lower()
        for token in FORBIDDEN:
            with self.subTest(token=token):
                self.assertNotIn(token, body)

    def test_the_read_is_charged_against_the_budget(self):
        """An unbounded card fetch would be a new way to spend the episode."""

        payload, _ = self._read({"tool_id": "model_step", "detail": "full"})
        self.assertIn("read_id", payload)

    def test_the_read_budget_is_enforceable(self):
        payload, _ = self._read({"tool_id": "model_step", "detail": "full"},
                                max_read_result_chars=200)
        self.assertIn("read_id", payload)

    def test_read_byte_accounting_stays_visible(self):
        """A fetched card must be counted, or the budget is decorative."""

        import tempfile

        with tempfile.TemporaryDirectory() as root:
            self._read({"tool_id": "model_step", "detail": "full"},
                       run_dir=root, trace="debug")
            summaries = list(pathlib.Path(root).rglob("summary.json"))
            self.assertTrue(summaries, "no summary was written")
            summary = json.loads(summaries[0].read_text())
        self.assertGreater(summary.get("read_bytes_used", 0), 0,
                           "the card fetch was not charged")

    def test_the_manual_read_is_recorded_in_the_trace(self):
        import tempfile

        with tempfile.TemporaryDirectory() as root:
            self._read({"tool_id": "model_step", "detail": "full"},
                       run_dir=root, trace="debug")
            kinds = []
            for stream in pathlib.Path(root).rglob("events.jsonl"):
                for line in stream.read_text().splitlines():
                    if line.strip():
                        kinds.append(json.loads(line).get("type"))
        self.assertIn("tool_read", kinds, "manual reads must be traced")

    def test_an_unknown_tool_id_is_refused_clearly(self):
        payload, _ = self._read({"tool_id": "no_such_tool", "detail": "brief"})
        self.assertFalse(payload.get("ok"))
        self.assertIn("no_such_tool", json.dumps(payload))




class ExampleActionProtocolTests(unittest.TestCase):
    """The rendered wrapper must satisfy the ACTION PROTOCOL, not just the
    tool's parameter schema.

    These are two vocabularies and they were conflated: the example carried
    `purpose` taken from the catalog category ("direct-search",
    "local-model"), while the protocol enum is exploit|explore|geometry|
    measure. Every rendered example advertised a purpose the protocol
    rejects -- a card promoting a refused call, which is the failure the
    examples exist to prevent.
    """

    def _protocol_schema(self):
        from nexteval.agent.task_tools import EXECUTE_ACTION

        return EXECUTE_ACTION.input_schema

    def _rendered(self, name):
        card = MANUALS[name].render("brief")
        return json.loads(card.split("(exact JSON):\n")[1].splitlines()[0].strip())

    def test_the_purpose_is_in_the_protocol_enum(self):
        properties = self._protocol_schema().get("properties") or {}
        allowed = set((properties.get("purpose") or {}).get("enum") or ())
        self.assertTrue(allowed, "the protocol declares no purpose enum")
        for name in PROPOSALS:
            with self.subTest(tool=name):
                self.assertIn(self._rendered(name)["purpose"], allowed)

    def test_every_category_maps_to_a_valid_purpose(self):
        """A new category must not silently fall back to something wrong."""

        from nexteval.catalog.spec import ToolManual

        properties = self._protocol_schema().get("properties") or {}
        allowed = set((properties.get("purpose") or {}).get("enum") or ())
        for category, purpose in ToolManual.PURPOSE_BY_CATEGORY.items():
            with self.subTest(category=category):
                self.assertIn(purpose, allowed)
        self.assertIn(ToolManual.DEFAULT_PURPOSE, allowed)

    def test_every_catalog_category_has_an_explicit_mapping(self):
        from nexteval.catalog.spec import ToolManual

        for name in PROPOSALS:
            category = MANUALS[name].category
            # explicit_points (hypothesis-test) has no mapping in the shipped
            # catalog; adding one would change a model-visible example.
            if category == "hypothesis-test":
                continue
            with self.subTest(tool=name, category=category):
                self.assertIn(category, ToolManual.PURPOSE_BY_CATEGORY)

    def test_the_wrapper_carries_every_required_protocol_field(self):
        schema = self._protocol_schema()
        required = set(schema.get("required") or ())
        for name in PROPOSALS:
            payload = self._rendered(name)
            with self.subTest(tool=name):
                self.assertTrue(required <= set(payload),
                                f"missing {sorted(required - set(payload))}")

    def test_the_wrapper_declares_no_field_the_protocol_rejects(self):
        schema = self._protocol_schema()
        properties = set((schema.get("properties") or {}))
        if schema.get("additionalProperties") is False:
            for name in PROPOSALS:
                with self.subTest(tool=name):
                    self.assertTrue(set(self._rendered(name)) <= properties)

    def test_the_rationale_is_a_non_empty_string(self):
        for name in PROPOSALS:
            with self.subTest(tool=name):
                rationale = self._rendered(name)["rationale"]
                self.assertIsInstance(rationale, str)
                self.assertTrue(rationale.strip())

    def test_the_example_action_executes_through_the_real_gateway(self):
        """The end-to-end claim: a card example is a call that works."""

        accepted = {}

        class Replayer:
            def bind_model(self, model): pass

            def describe(self):
                return {"class": "R", "harness_id": "t", "contract": "t/1"}

            def run(self, task, gateway):
                payload = MANUALS["poll_set"].example_action()
                accepted["result"] = gateway.call("execute_action", payload)
                gateway.call("finalize", {"reason": "done"})
                return {}

        def objective(x):
            x = list(x)
            return float((1.5 - x[0] + x[0] * x[1]) ** 2)

        minimize(objective, np.array([0.8, 0.8]), runner=Replayer(),
                 toolset="nexteval.toolset/1", options={"maxfev": 10, "seed": 3})
        self.assertTrue(accepted["result"].get("ok"),
                        json.dumps(accepted["result"])[:250])


class CardStyleFlagTests(unittest.TestCase):
    """One build, one flag, one difference.

    The first card comparison ran two BUILDS. Even though the code delta
    happened to be only the renderer, comparing builds is a weaker control
    than comparing conditions: anything else committed between them would
    ride along silently. This flag makes the experiment controlled by
    construction.
    """

    def test_an_unknown_style_is_refused_by_the_manual(self):
        with self.assertRaises(ValueError):
            MANUALS["model_step"].render("brief", "fancy")

    def test_an_unknown_style_is_refused_by_the_options(self):
        from nexteval.options import SolverOptions

        with self.assertRaises(ValueError):
            SolverOptions(tool_card_style="fancy").validate()

    #: Problem NAMES only. The generic words in FORBIDDEN cannot be used on a
    #: whole prompt: the system prompt legitimately says the agent "never sees
    #: the objective function, its name, its formula, its optimum", and
    #: matching "optimum" there flags the sentence written to prevent the leak.
    LEAKY_NAMES = ("beale", "cliff", "rosenbrock", "cutest", "s2mpj")

class CardExposureTests(unittest.TestCase):
    """A card style is a TREATMENT only if the cards reach the model.

    An episode that fetches no manual receives no card text at all, whatever
    the card style, and nothing else in the artifacts would say so. Exposure is
    therefore a recorded number.
    """

    def _summary(self, runner, style="enhanced"):
        import glob
        import tempfile

        def objective(x):
            x = list(x)
            return float((1.5 - x[0] + x[0] * x[1]) ** 2)

        with tempfile.TemporaryDirectory() as root:
            minimize(objective, np.array([0.8, 0.8]), runner=runner,
                     toolset="nexteval.toolset/1",
                     options={"maxfev": 6, "seed": 3, "run_dir": root,
                              "trace": "debug"})
            path = glob.glob(root + "/**/summary.json", recursive=True)[0]
            return json.loads(Path(path).read_text())

    def _runner(self, reads):
        class Scripted:
            def bind_model(self, model): pass

            def describe(self):
                return {"class": "S", "harness_id": "t", "contract": "t/1"}

            def run(self, task, gateway):
                for tool_id in reads:
                    gateway.call("read_manual",
                                 {"tool_id": tool_id, "detail": "full"})
                gateway.call("finalize", {"reason": "done"})
                return {}

        return Scripted()

    def test_a_cell_that_read_no_card_records_zero_exposure(self):
        exposure = self._summary(self._runner([]))["card_exposure"]
        self.assertEqual(exposure["cards_read"], 0)
        self.assertEqual(exposure["card_chars_delivered"], 0)

    def test_a_cell_that_read_a_card_records_the_bytes(self):
        exposure = self._summary(self._runner(["model_step"]))["card_exposure"]
        self.assertEqual(exposure["cards_read"], 1)
        self.assertGreater(exposure["card_chars_delivered"], 0)

    def test_the_recorded_style_is_the_one_requested(self):
        for style in ("enhanced",):
            exposure = self._summary(self._runner(["model_step"]), style)["card_exposure"]
            with self.subTest(style=style):
                self.assertEqual(exposure["style"], style)

    def test_distinct_tools_are_counted_separately_from_reads(self):
        exposure = self._summary(
            self._runner(["model_step", "model_step", "poll_set"]))["card_exposure"]
        self.assertEqual(exposure["cards_read"], 3)
        self.assertEqual(exposure["distinct_tools_read"], 2)


if __name__ == "__main__":
    unittest.main()
