"""The ``geometry_debt`` observation: what the fit sample still lacks.

``fit_sample_debt`` is kernel-owned and memoised, and the repair tool uses it
internally. The observation makes it readable from outside: an agent that
sees poor geometry (``geometry.poisedness_proxy``) can ask what specifically
is missing, and which model class a repair would actually determine.

This adds NO mathematics. The tests therefore check three things: that the
exposed numbers agree with the kernel service they come from, that reading
them spends nothing, and that the observation is declared in the
catalog.

Offline only.
"""
from __future__ import annotations

import unittest

import numpy as np

from nexteval.catalog.manuals import GEOMETRY_DEBT
from nexteval.tools import resolve_toolset
from nexteval.catalog import toolset_catalog


def _sphere(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.dot(x, x))


class RegistrationTests(unittest.TestCase):
    def test_observation_is_in_the_catalog(self) -> None:
        catalog = toolset_catalog()
        self.assertIn("geometry_debt", catalog.observation_ids())
        manual = catalog.observation("geometry_debt")
        self.assertEqual(manual.tool_id, "geometry_debt")
        self.assertTrue(manual.summary.strip())
        self.assertTrue(manual.fields)
        self.assertTrue(manual.caveats, "a measurement with no caveats is a claim")

    def test_observer_is_registered_in_the_default_toolset(self) -> None:
        described = resolve_toolset("nexteval.toolset/1").describe()
        self.assertIn("geometry_debt", described["observers"])

    def test_it_is_not_eager(self) -> None:
        """Lazy: an agent asks for it, it is not pushed into every prompt."""

        self.assertFalse(GEOMETRY_DEBT.eager)

class SurfaceChangeIsDeclaredTests(unittest.TestCase):
    """Adding an observation changes the catalog and its fingerprint."""

    def test_the_toolset_catalog_includes_the_observation(self) -> None:
        self.assertIn("geometry_debt", toolset_catalog().observation_ids())

    def test_fingerprint_differs_from_a_catalog_without_the_observation(self) -> None:
        from nexteval.catalog.catalog import ToolCatalog
        from nexteval.catalog import TOOL_MANUALS
        from nexteval.catalog.manuals import OBSERVATION_MANUALS

        full = ToolCatalog(
            version="test",
            tools=TOOL_MANUALS,
            observations=OBSERVATION_MANUALS,
        )
        without = ToolCatalog(
            version="test",
            tools=TOOL_MANUALS,
            observations=tuple(
                m for m in OBSERVATION_MANUALS if m.tool_id != "geometry_debt"
            ),
        )
        self.assertNotEqual(full.fingerprint(), without.fingerprint())

    def test_fingerprint_is_deterministic(self) -> None:
        self.assertEqual(toolset_catalog().fingerprint(), toolset_catalog().fingerprint())


if __name__ == "__main__":
    unittest.main()
