"""What the knowledge catalogue actually contains.

The knowledge catalogue is easy to confuse with `nexteval.catalog`, the
*tool* catalogue: a `hasattr(cat, "ids")` guard on the wrong object yields
`[]`, a confident zero that no summary field would contradict.

These tests pin the two things that prevent it: the catalogue is
non-empty and searchable, and `describe()` reports what was offered so a run
record distinguishes an unused catalogue from an absent one.

They also pin what the cards must NOT carry. The pack is generic
derivative-free strategy: when a technique applies and what it needs. A card
naming a benchmark problem, its optimum, or its formula would leak objective
identity into every episode that searched for it, so the ban is enforced here
rather than trusted to review.
"""
from __future__ import annotations

import unittest

from nexteval.knowledge.catalog import (
    BoundedKnowledgeStore,
    KnowledgeCatalog,
    KnowledgeReadExhausted,
)

#: Substrings that would mean a card has stopped being generic strategy.
#: Problem names, optimum pointers, verifier and formula markers.
LEAKAGE_MARKERS = (
    "beale", "cliff", "rosenbrock", "rastrigin", "himmelblau",
    "cutest", "s2mpj", "optiprofiler",
    "global minimum", "known optimum", "the optimum is",
    "x* =", "f* =", "f(x*)", "verifier", "ground truth",
)


class KnowledgeCatalogContentsTests(unittest.TestCase):
    def setUp(self):
        self.catalog = KnowledgeCatalog()

    def test_catalogue_is_not_empty(self):
        """The claim that started this: it was never empty."""

        self.assertGreater(len(self.catalog.ids()), 0)

    def test_every_card_is_reachable_and_has_text(self):
        for card_id in self.catalog.ids():
            with self.subTest(card=card_id):
                card = self.catalog.get(card_id)
                self.assertEqual(card.card_id, card_id)
                self.assertTrue(card.text.strip())

    def test_no_card_leaks_objective_identity(self):
        for card_id in self.catalog.ids():
            body = self.catalog.get(card_id).text.lower()
            for marker in LEAKAGE_MARKERS:
                with self.subTest(card=card_id, marker=marker):
                    self.assertNotIn(marker, body)

    def test_search_returns_a_relevant_card(self):
        """Searchable through the existing tool, not merely present on disk."""

        hits = self.catalog.search("valley anisotropy", limit=3)
        self.assertTrue(hits)
        self.assertIn("curved-valley-anisotropy", [c.card_id for c in hits])

    def test_search_respects_its_limit(self):
        self.assertLessEqual(len(self.catalog.search("model", limit=1)), 1)


class KnowledgeDescribeTests(unittest.TestCase):
    """`describe()` is what a run record needs to avoid the original mistake."""

    def setUp(self):
        self.described = KnowledgeCatalog().describe()

    def test_reports_entry_count_ids_and_size(self):
        catalog = KnowledgeCatalog()
        self.assertEqual(self.described["entries"], len(catalog.ids()))
        self.assertEqual(self.described["ids"], list(catalog.ids()))
        self.assertEqual(
            self.described["chars"],
            sum(len(catalog.get(c).text) for c in catalog.ids()))

    def test_fingerprint_is_stable_across_instances(self):
        self.assertEqual(self.described["fingerprint"],
                         KnowledgeCatalog().describe()["fingerprint"])

    def test_describe_does_not_ship_card_bodies(self):
        """A summary field records what was offered, not the pack itself."""

        blob = repr(self.described)
        for card_id in KnowledgeCatalog().ids():
            self.assertNotIn(KnowledgeCatalog().get(card_id).text[:80], blob)


class BoundedKnowledgeStoreTests(unittest.TestCase):
    """The two bounds behave differently, and the difference is the contract.

    `search` degrades: it stops at the read budget and returns fewer cards.
    `get` refuses: it raises once the budget is gone. A test that expected
    `search` to raise passed for the wrong reason until this was read.
    """

    def test_search_stops_at_the_read_budget_without_raising(self):
        store = BoundedKnowledgeStore(KnowledgeCatalog(), max_reads=2)
        self.assertLessEqual(len(store.search("model", limit=5)), 2)
        self.assertEqual(store.remaining_reads, 0)
        self.assertEqual(store.search("model", limit=5), ())

    def test_get_raises_once_the_budget_is_exhausted(self):
        store = BoundedKnowledgeStore(KnowledgeCatalog(), max_reads=1)
        first, second = KnowledgeCatalog().ids()[:2]
        store.get(first)
        with self.assertRaises(KnowledgeReadExhausted):
            store.get(second)

    def test_every_returned_card_is_truncated_to_the_char_budget(self):
        budget = 120
        store = BoundedKnowledgeStore(
            KnowledgeCatalog(), max_reads=6, max_chars=budget)
        cards = store.search("model", limit=3)
        self.assertTrue(cards)
        for card in cards:
            with self.subTest(card=card.card_id):
                self.assertLessEqual(len(card.text), budget + len("\n[truncated]"))

    def test_reads_are_attributable_to_card_ids(self):
        """Row attribution: which cards a decision actually consumed."""

        store = BoundedKnowledgeStore(KnowledgeCatalog(), max_reads=6)
        store.search("valley anisotropy", limit=1)
        self.assertEqual(list(store.reads), ["curved-valley-anisotropy"])


if __name__ == "__main__":
    unittest.main()
