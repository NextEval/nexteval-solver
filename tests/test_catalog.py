"""The catalog is the single source of schemas, manuals, and documentation.

These tests exist to make drift impossible: if a schema, a manual, or the
committed catalog document ever disagree, one of them fails here.
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from nexteval.agent import validate_parameters
from nexteval.catalog import citation
from nexteval.catalog.manuals import TOOLSET_CATALOG_VERSION
from nexteval.catalog.citations import CITATIONS
from nexteval.catalog.spec import CATEGORIES, FREEDOM_KINDS
from nexteval.catalog.store import BoundedManualStore, ManualReadExhausted
from nexteval.tools import resolve_toolset
from nexteval.catalog import TOOL_MANUALS, toolset_catalog

ROOT = Path(__file__).resolve().parents[1]


class CatalogConsistencyTests(unittest.TestCase):
    def test_registry_schemas_are_generated_from_manuals(self) -> None:
        registry = resolve_toolset("nexteval.toolset/1")
        manuals = registry.manuals()
        schemas = registry.parameter_schemas()
        for name, manual in manuals.items():
            self.assertIsNotNone(manual, f"{name} carries no manual")
            self.assertEqual(
                dict(schemas[name]),
                manual.json_schema(),
                f"{name} schema is not the manual's generated schema",
            )

    def test_every_manual_declares_the_parameters_its_tool_reads(self) -> None:
        """A tool may not read a parameter its manual does not document."""

        registry = resolve_toolset("nexteval.toolset/1")
        for name in registry.proposal_names:
            manual = registry.manuals()[name]
            declared = {spec.name for spec in manual.parameters}
            source = (
                ROOT / "src" / "nexteval" / "tools" / "catalog_tools"
            ).rglob("*.py")
            read_names = set()
            for path in source:
                text = path.read_text(encoding="utf-8")
                for candidate in declared:
                    if f'"{candidate}"' in text or f"'{candidate}'" in text:
                        read_names.add(candidate)
            self.assertTrue(
                declared >= read_names,
                f"{name} reads undeclared parameters: {read_names - declared}",
            )

    def test_manual_fields_are_well_formed(self) -> None:
        for manual in TOOL_MANUALS:
            self.assertIn(manual.category, CATEGORIES)
            self.assertIn(manual.output_kind, ("point", "batch"))
            self.assertTrue(1 <= manual.max_batch <= 3)
            self.assertTrue(manual.summary and manual.budget_cost)
            self.assertTrue(manual.success_signal and manual.fallback)
            self.assertTrue(manual.failure_modes, f"{manual.tool_id} has no failure modes")
            self.assertTrue(manual.use_cases, f"{manual.tool_id} has no use cases")
            for spec in manual.parameters:
                self.assertIn(spec.freedom, FREEDOM_KINDS)
                self.assertTrue(spec.description)

    def test_documented_examples_satisfy_the_generated_schema(self) -> None:
        """Positive examples must validate; that is what makes them usable."""

        for manual in TOOL_MANUALS:
            schema = manual.json_schema()
            for example in manual.good_examples:
                self.assertIsNone(
                    validate_parameters(dict(example.parameters), schema),
                    f"{manual.tool_id} good example fails its own schema: {example.parameters}",
                )

    def test_defaults_satisfy_the_generated_schema(self) -> None:
        """A tool callable with no parameters must be callable with its defaults.

        Tools with a required parameter are excluded by construction: there is
        nothing sensible to default an explicit candidate point to.
        """

        for manual in TOOL_MANUALS:
            if any(spec.required for spec in manual.parameters):
                self.assertIsNotNone(
                    validate_parameters({}, manual.json_schema()),
                    f"{manual.tool_id} declares a required parameter but accepts {{}}",
                )
                continue
            self.assertIsNone(
                validate_parameters(manual.defaults(), manual.json_schema()),
                f"{manual.tool_id} defaults violate its own schema",
            )

    def test_action_space_has_real_dimensional_freedom(self) -> None:
        """Actions have real dimensional freedom, not only scalars, booleans or raw n-vectors."""

        freedoms = {
            spec.freedom for manual in TOOL_MANUALS for spec in manual.parameters
        }
        self.assertIn("vector", freedoms, "no tool exposes a vector degree of freedom")
        self.assertIn("choice", freedoms)
        self.assertIn("count", freedoms)
        self.assertIn("scalar", freedoms)

        vector_tools = {
            manual.tool_id
            for manual in TOOL_MANUALS
            for spec in manual.parameters
            if spec.freedom == "vector"
        }
        self.assertIn("direction_step", vector_tools)
        # Structured vector freedom exists WITHOUT the escape hatch.
        self.assertNotIn("free_point", {m.tool_id for m in TOOL_MANUALS})

    def test_batch_capable_tools_exist_across_categories(self) -> None:
        categories = {
            manual.category for manual in TOOL_MANUALS if manual.max_batch > 1
        }
        for expected in ("direct-search", "stochastic-zo-es", "experimental-design"):
            self.assertIn(expected, categories)

class CitationTests(unittest.TestCase):
    def test_every_provenance_key_resolves(self) -> None:
        catalog = toolset_catalog()
        for manual in catalog.tools + tuple(catalog.observations):
            for key in manual.provenance:
                self.assertIn(key, CITATIONS, f"{manual.tool_id} cites unknown {key}")

    def test_citations_carry_a_resolvable_locator(self) -> None:
        for key, entry in CITATIONS.items():
            self.assertTrue(entry.authors and entry.title and entry.venue)
            self.assertTrue(1900 < entry.year <= 2030, f"{key} has year {entry.year}")
            # A few genuinely have no registered identifier — the SODA 2005
            # proceedings paper is the standing example, and the ACM 10.5555
            # number for it is a placeholder, not a DOI. Those must say so, so
            # that a missing locator is a recorded fact rather than an omission.
            self.assertTrue(
                entry.doi or entry.arxiv or entry.url or entry.note,
                f"{key} has no DOI, arXiv id, URL, or note explaining why",
            )

    def test_unknown_citation_key_raises_rather_than_inventing(self) -> None:
        with self.assertRaises(KeyError):
            citation("nobody-2099-invented")

    def test_core_model_based_tools_cite_primary_sources(self) -> None:
        model_step = toolset_catalog().tool("model_step")
        self.assertIn("conn-scheinberg-vicente-2009", model_step.provenance)
        self.assertIn("larson-menickelly-wild-2019", model_step.provenance)


class FingerprintTests(unittest.TestCase):
    # Recorded values, not recomputed ones: a change to the catalog must be a
    # deliberate edit of these constants rather than a side effect of other work.
    DEFAULT_FINGERPRINT = (
        "f05cbbbd31b614c327bcca8e11bb1c747a39fdc61bda42232fe06b2c96301322"
    )
    NO_HELPERS_FINGERPRINT = (
        "59f3285125aac318ab81098b2527efea9f6f81996602f7afe137d42344a61331"
    )

    def test_shipped_catalog_fingerprints_are_the_recorded_ones(self) -> None:
        self.assertEqual(toolset_catalog().fingerprint(), self.DEFAULT_FINGERPRINT)
        self.assertEqual(toolset_catalog(False).fingerprint(), self.NO_HELPERS_FINGERPRINT)

    def test_fingerprint_is_stable_and_sensitive(self) -> None:
        self.assertEqual(toolset_catalog().fingerprint(), toolset_catalog().fingerprint())
        self.assertNotEqual(toolset_catalog().fingerprint(), toolset_catalog(False).fingerprint())

    def test_fingerprint_changes_when_a_bound_changes(self) -> None:
        import dataclasses

        catalog = toolset_catalog()
        original = catalog.fingerprint()
        manual = catalog.tool("model_step")
        widened = dataclasses.replace(
            manual,
            parameters=tuple(
                dataclasses.replace(spec, maximum=99.0)
                if spec.name == "radius_fraction"
                else spec
                for spec in manual.parameters
            ),
        )
        mutated = dataclasses.replace(
            catalog,
            tools=tuple(
                widened if m.tool_id == "model_step" else m for m in catalog.tools
            ),
        )
        self.assertNotEqual(original, mutated.fingerprint())

    def test_canonical_json_is_deterministic(self) -> None:
        payload = json.loads(toolset_catalog().canonical_json())
        self.assertEqual(payload["catalog_version"], TOOLSET_CATALOG_VERSION)


class ManualStoreTests(unittest.TestCase):
    def test_reads_are_recorded(self) -> None:
        store = BoundedManualStore(toolset_catalog())
        self.assertEqual(store.reads, ())
        store.read("model_step")
        store.read("poll_set", "brief")
        self.assertEqual(store.reads, ("model_step", "poll_set"))

    def test_read_budget_is_enforced(self) -> None:
        store = BoundedManualStore(toolset_catalog(), max_reads=2)
        store.read("model_step")
        store.read("poll_set")
        with self.assertRaises(ManualReadExhausted):
            store.read("design_batch")

    def test_text_budget_truncates(self) -> None:
        store = BoundedManualStore(toolset_catalog(), max_chars=50)
        text = store.read("model_step")
        self.assertTrue(text.endswith("[truncated]"))

    def test_summaries_are_free_and_complete(self) -> None:
        store = BoundedManualStore(toolset_catalog(), max_reads=0)
        self.assertEqual(set(store.summaries()), {m.tool_id for m in toolset_catalog().tools})
        self.assertEqual(store.reads, ())


class RegistryCatalogParityTests(unittest.TestCase):
    """The runtime registries and the module-level catalogs must agree.

    The registries build their catalog from the manuals attached to the
    constructed tools; ``toolset_catalog()``/``toolset_catalog()`` (and through
    them the committed document) are built from module-level tuples. If a tool
    or observer is registered without its manual joining the tuples — or vice
    versa — the "one source of truth" is silently split: exactly how
    ``decision_log`` shipped in ``default_observers()`` while missing from
    ``OBSERVATION_MANUALS`` and every rendered artifact.
    """

    def test_toolset_registry_matches_the_catalog(self) -> None:
        registry_catalog = resolve_toolset("nexteval.toolset/1").catalog()
        self.assertIsNotNone(registry_catalog)
        module_catalog = toolset_catalog()
        self.assertEqual(registry_catalog.tool_ids(), module_catalog.tool_ids())
        self.assertEqual(
            registry_catalog.observation_ids(), module_catalog.observation_ids()
        )

    def test_parity_is_object_identity_not_a_copy(self) -> None:
        # Same ids backed by different manual objects would still be two
        # sources of truth; require the registry to carry the module manuals.
        registry_catalog = resolve_toolset("nexteval.toolset/1").catalog()
        module_catalog = toolset_catalog()
        for tool_id in module_catalog.tool_ids():
            self.assertIs(registry_catalog.tool(tool_id), module_catalog.tool(tool_id))
        for tool_id in module_catalog.observation_ids():
            self.assertIs(
                registry_catalog.observation(tool_id),
                module_catalog.observation(tool_id),
            )


class CampaignManualCurrencyTests(unittest.TestCase):
    """The trust-region manual names every behaviour its campaign reports.

    A field the summary carries but no manual explains (noise_floor once
    was) is a behaviour an agent cannot read about; the native tool
    description, built from the summary, is all most agents read.
    """

    @staticmethod
    def _manual(tool_id):
        from nexteval.catalog.manuals import CAMPAIGN_MANUALS

        return next(m for m in CAMPAIGN_MANUALS if m.tool_id == tool_id)

    def test_reported_behaviour_fields_are_documented(self) -> None:
        text = self._manual("run_trust_region").render(detail="full")
        for name in ("noise_floor", "nonfinite_retries", "invalid_evaluations",
                     "guarded_placements", "extreme_evictions", "replicate",
                     "noise_jump", "noise_design", "noise_mode"):
            self.assertIn(name, text)
        for phase in ("building", "progressing", "resolving", "stalled", "noise_floor"):
            self.assertIn(phase, text)

    def test_consistency_stop_suppression_is_documented_on_both_sides(self) -> None:
        for tool_id in ("run_trust_region", "newton_jump"):
            text = self._manual(tool_id).render(detail="full")
            self.assertIn("until the incumbent moves", text, tool_id)


class GeneratedDocumentTests(unittest.TestCase):

    def test_committed_catalog_matches_the_source(self) -> None:
        committed = (ROOT / "docs" / "tool-catalog.md").read_text(encoding="utf-8")
        # Inherit the real environment: CI pip-installs the package, while a
        # local checkout runs from src/. Prepending src to PYTHONPATH works for
        # both without assuming which one is in play.
        environment = dict(os.environ)
        existing = environment.get("PYTHONPATH", "")
        environment["PYTHONPATH"] = (
            f"{ROOT / 'src'}{os.pathsep}{existing}" if existing else str(ROOT / "src")
        )
        generated = subprocess.run(
            [sys.executable, "-m", "nexteval.catalog.render"],
            capture_output=True,
            text=True,
            check=True,
            cwd=ROOT,
            env=environment,
        ).stdout
        self.assertEqual(
            committed,
            generated,
            "docs/tool-catalog.md is stale; regenerate with\n"
            "  python -m nexteval.catalog.render > docs/tool-catalog.md",
        )


if __name__ == "__main__":
    unittest.main()
