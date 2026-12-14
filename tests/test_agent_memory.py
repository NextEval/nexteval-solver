"""Agent memory: bounded, cross-decision, session-metered, ledger-isolated."""
from __future__ import annotations

import unittest


from nexteval.agent.memory import AgentMemoryStore, MemoryBudget, MemoryRejected


class MemoryStoreTests(unittest.TestCase):
    def test_write_read_delete_roundtrip(self) -> None:
        store = AgentMemoryStore(MemoryBudget(max_entries=2, max_chars=100))
        note = store.write("model over-promised", decision_id=3)
        self.assertEqual(note["note_id"], 1)
        self.assertEqual(note["decision_id"], 3)
        self.assertEqual(len(store), 1)
        store.write("poll next", decision_id=4)
        self.assertEqual([e["note_id"] for e in store.entries()], [1, 2])
        store.delete(1)
        self.assertEqual([e["note_id"] for e in store.entries()], [2])
        # note_id is never reused: identity stays stable after deletion.
        self.assertEqual(store.write("again", decision_id=5)["note_id"], 3)

    def test_budgets_reject_without_mutating(self) -> None:
        store = AgentMemoryStore(MemoryBudget(max_entries=1, max_chars=20, max_entry_chars=10))
        with self.assertRaises(MemoryRejected):
            store.write("x" * 11, decision_id=1)  # per-entry cap
        self.assertEqual(len(store), 0)
        store.write("short", decision_id=1)
        with self.assertRaises(MemoryRejected):
            store.write("more", decision_id=1)  # entry-count cap
        self.assertEqual(len(store), 1)
        with self.assertRaises(MemoryRejected):
            store.delete(99)
        with self.assertRaises(MemoryRejected):
            store.write("", decision_id=1)
        with self.assertRaises(MemoryRejected):
            store.delete("1")  # type: ignore[arg-type]
        self.assertEqual(store.writes, 1)
        self.assertEqual(store.deletes, 0)

    def test_total_char_budget(self) -> None:
        store = AgentMemoryStore(MemoryBudget(max_entries=10, max_chars=12, max_entry_chars=10))
        store.write("1234567890", decision_id=1)
        with self.assertRaises(MemoryRejected):
            store.write("abc", decision_id=1)  # 13 > 12 total
        store.write("ab", decision_id=1)  # exactly at the cap
        self.assertEqual(store.chars_used, 12)


if __name__ == "__main__":
    unittest.main()
