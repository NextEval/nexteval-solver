import unittest


from tests.util import make_snapshot


class ToolTests(unittest.TestCase):

    def test_snapshot_carries_no_budget_or_evaluator(self) -> None:
        snapshot = make_snapshot()
        for name in ("budget", "fun", "evaluator", "trace", "callback", "options"):
            self.assertFalse(hasattr(snapshot, name), f"snapshot leaks {name!r}")

if __name__ == "__main__":
    unittest.main()
