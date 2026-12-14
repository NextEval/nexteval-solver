"""Keep the repository mark aligned with the approved shared master."""

import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
BRAND = ROOT / "docs" / "assets" / "brand"
NS = {"svg": "http://www.w3.org/2000/svg"}


def test_canonical_brand_master():
    digest = hashlib.sha256((BRAND / "nexteval.svg").read_bytes()).hexdigest()
    assert digest == "a8f307462ad07b71e1327810a81b522bd8909b425586cdf770f9dfb4a3918ac3"


def test_brand_variants_preserve_geometry():
    for name in ("nexteval.svg", "nexteval-on-light.svg", "nexteval-on-dark.svg"):
        svg = ET.parse(BRAND / name).getroot()
        assert svg.attrib["viewBox"] == "0 0 32 32"
        path = svg.find("svg:path", NS)
        point = svg.find("svg:circle", NS)
        assert path is not None and point is not None
        assert path.attrib["d"] == "M7 27V6l18 21V15"
        assert path.attrib["stroke-width"] == "4"
        assert (point.attrib["cx"], point.attrib["cy"], point.attrib["r"]) == (
            "25", "6", "3.5"
        )


def test_readme_uses_both_theme_variants():
    readme = (ROOT / "README.md").read_text()
    for name in ("nexteval-on-light.svg", "nexteval-on-dark.svg"):
        assert f"docs/assets/brand/{name}" in readme
        assert (BRAND / name).is_file()
    assert 'alt="NextEval logo"' in readme
