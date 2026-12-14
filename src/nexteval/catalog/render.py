"""Regenerate the committed tool catalog of nexteval.toolset/1.

    python -m nexteval.catalog.render > docs/tool-catalog.md

``python -m nexteval.catalog.render no-helpers`` prints the catalog under
``analysis_helpers=False`` (1.0-nohelpers); it is not committed.

`tests/test_catalog.py` fails when the committed file drifts from this output,
so the document can never quietly disagree with the schemas the kernel
enforces.
"""
from __future__ import annotations

import sys

from . import toolset_catalog


def render_catalog(analysis_helpers: bool = True) -> str:
    """The nexteval.toolset/1 catalog document; ``analysis_helpers=False`` gives 1.0-nohelpers (not committed)."""

    return toolset_catalog(analysis_helpers).render_markdown()


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "no-helpers":
        sys.stdout.write(render_catalog(analysis_helpers=False))
    else:
        sys.stdout.write(render_catalog())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
