"""Keep current product copy aligned without rewriting scientific citations."""

from pathlib import Path
import unittest


class TerminologyTests(unittest.TestCase):
    def test_product_copy_uses_derivative_free(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("README.md", "pyproject.toml", "mkdocs.yml", "docs/index.md", "src/nexteval/api.py"):
            with self.subTest(file=name):
                text = (root / name).read_text(encoding="utf-8")
                self.assertNotRegex(text.lower(), r"black[\s-]*box")
                self.assertIn("derivative-free", text.lower())
