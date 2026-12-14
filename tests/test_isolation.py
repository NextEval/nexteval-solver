"""Behavioral tests for the agent/kernel trust boundary (required tests 4-7)."""
import unittest


from tests.util import make_snapshot


class IsolationTests(unittest.TestCase):

    def test_snapshot_arrays_are_non_writeable(self) -> None:
        snapshot = make_snapshot()
        with self.assertRaises(ValueError):
            snapshot.x_best[0] = 5.0
        with self.assertRaises(ValueError):
            snapshot.history.best().x[:] = 5.0
        with self.assertRaises(ValueError):
            snapshot.history.records()[0].x[0] = 5.0


if __name__ == "__main__":
    unittest.main()
