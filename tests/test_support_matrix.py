"""Unsupported configurations must fail by name, before anything runs.

``docs/support-matrix.md`` states what this release supports. The value of
that document depends on one property: a configuration outside it raises a
named error rather than degrading into some other mode, some other toolset,
or a run that looks like a measurement and is not.

Each case here pins a refusal that happens at RESOLUTION time -- before a
process is spawned, before a provider is contacted, and before an objective
evaluation is spent -- so a misconfigured run costs nothing and says what is
wrong.
"""
from __future__ import annotations

import unittest

import numpy as np

from nexteval import minimize, resolve_toolset, solve


def _sphere(x):
    return float(np.asarray(x) @ np.asarray(x))


X0 = np.array([1.0, -2.0, 0.5])


class UnknownNameTests(unittest.TestCase):
    """A name the registries do not know is refused, and the message lists
    what is known so the caller can fix it without reading the source."""

    def test_an_unknown_toolset_names_the_known_ones(self):
        with self.assertRaises(ValueError) as caught:
            resolve_toolset("nope-v9")
        message = str(caught.exception)
        self.assertIn("nope-v9", message)
        self.assertIn("nexteval.toolset/1", message)

    def test_an_unknown_solver_option_is_refused(self):
        """A typo must not be accepted and then ignored."""

        with self.assertRaisesRegex(ValueError, "Unknown solver option"):
            solve(_sphere, X0, options={"maxfev": 5, "max_fev": 5})


if __name__ == "__main__":
    unittest.main()


class ModelFreeReferenceRunnerTests(unittest.TestCase):
    """The deterministic reference is an explicit public runner, never a default or selector."""

    def test_root_exports_the_model_free_reference_runner(self):
        import nexteval
        from nexteval.engine.autopilot import AutopilotRunner

        self.assertIs(nexteval.AutopilotRunner, AutopilotRunner)
        self.assertIn("AutopilotRunner", nexteval.__all__)
        result = minimize(_sphere, X0, runner=nexteval.AutopilotRunner(),
                          options={"maxfev": 12, "trace": "off"})
        self.assertEqual(result.nfev, 12)
        self.assertIsNone(result.model_request_count)
