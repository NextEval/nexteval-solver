import ast
import fnmatch
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _imported_names(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    return names


def _violations(base: Path, forbidden_prefixes: tuple[str, ...]) -> list[str]:
    found = []
    for path in base.rglob("*.py"):
        for name in _imported_names(path):
            if any(name == prefix or name.startswith(prefix + ".")
                   for prefix in forbidden_prefixes):
                found.append(f"{path.relative_to(ROOT)} imports {name}")
    return found


class ArchitectureTests(unittest.TestCase):
    def test_solver_does_not_import_benchmarks_or_optiprofiler(self) -> None:
        self.assertEqual(
            _violations(ROOT / "src" / "nexteval", ("benchmarks", "optiprofiler")), []
        )

    def test_engine_imports_no_provider_code(self) -> None:
        # Metering is kernel accounting: the engine depends on the TextModel
        # protocol only, never on model adapters or provider SDKs.
        self.assertEqual(
            _violations(
                ROOT / "src" / "nexteval" / "engine",
                ("nexteval.models", "anthropic", "openai", "httpx", "requests", "urllib"),
            ),
            [],
        )

    def test_agent_contracts_are_leaf_level(self) -> None:
        # agent/ must be importable without the engine, tools, or providers.
        self.assertEqual(
            _violations(
                ROOT / "src" / "nexteval" / "agent",
                ("nexteval.engine", "nexteval.models", "nexteval.tools",
                 "anthropic", "openai", "httpx", "requests"),
            ),
            [],
        )

    def test_model_adapters_do_not_reach_into_the_kernel(self) -> None:
        self.assertEqual(
            _violations(
                ROOT / "src" / "nexteval" / "models",
                ("nexteval.engine", "nexteval.tools"),
            ),
            [],
        )

    def test_only_objective_module_calls_fun(self) -> None:
        violations = []
        for path in (ROOT / "src" / "nexteval").rglob("*.py"):
            if path.name == "objective.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id == "fun":
                        violations.append(str(path.relative_to(ROOT)))
                    if (
                        isinstance(node.func, ast.Attribute)
                        and node.func.attr in {"_fun", "fun"}
                    ):
                        violations.append(str(path.relative_to(ROOT)))
        self.assertEqual(violations, [])

    def test_benchmark_uses_public_package_surface(self) -> None:
        if not (ROOT / "benchmarks").exists():
            self.skipTest("no benchmarks directory in this repository")
        violations = []
        for path in (ROOT / "benchmarks").rglob("*.py"):
            for name in _imported_names(path):
                if name.startswith("nexteval.") or name == "nexteval.engine":
                    violations.append(f"{path.relative_to(ROOT)} imports {name}")
        self.assertEqual(violations, [])


class PackagingBoundaryTests(unittest.TestCase):
    """The wheel ships the solver and nothing else -- no tests, no
    benchmarks, no paper.

    These assert the *inputs* the build reads rather than a built wheel:
    building one here would need setuptools and a network fetch, which would
    cost this suite its offline property. What a wheel could wrongly contain is
    decided by what `packages.find` can discover under src/ and by whether
    package-data still covers every shipped resource, and both are readable
    from the tree.
    """

    # Mirrors [tool.setuptools.package-data] in pyproject.toml. Declared here
    # too so that adding a resource without declaring it fails a test rather
    # than silently shipping a wheel that is missing it at runtime.
    PACKAGE_DATA_GLOBS = ("knowledge/cards/*.md", "interop/runtime_versions.json")

    def _pyproject(self) -> str:
        return (ROOT / "pyproject.toml").read_text(encoding="utf-8")

    def _resources(self) -> list[Path]:
        return [
            path
            for path in (ROOT / "src" / "nexteval").rglob("*")
            if path.is_file()
            and path.suffix != ".py"
            and "__pycache__" not in path.parts
        ]

    def test_discovery_is_rooted_at_src(self) -> None:
        # If this moves, everything below is scoped to the wrong directory.
        self.assertIn('where = ["src"]', self._pyproject())

    def test_src_exposes_only_the_solver_package(self) -> None:
        # `packages.find` ships every importable package it discovers under
        # src/, so anything else that lands there lands in the wheel.
        found = sorted(
            entry.name
            for entry in (ROOT / "src").iterdir()
            if (entry.is_dir() and (entry / "__init__.py").exists())
            or (entry.is_file() and entry.suffix == ".py")
        )
        self.assertEqual(found, ["nexteval"])

    def test_packaged_tree_carries_no_research_or_test_content(self) -> None:
        package = ROOT / "src" / "nexteval"
        strays = [
            str(path.relative_to(ROOT))
            for name in ("tests", "benchmarks", "paper", "docs")
            for path in package.rglob(name)
            if path.is_dir()
        ]
        self.assertEqual(strays, [])

    def test_package_data_declares_every_shipped_resource(self) -> None:
        package = ROOT / "src" / "nexteval"
        undeclared = [
            str(path.relative_to(package))
            for path in self._resources()
            # fnmatch, not Path.match: Path.match anchors on the right, so a
            # resource buried at nexteval/sub/knowledge/cards/x.md would look
            # declared while setuptools -- which resolves these globs from the
            # package root -- would leave it out of the wheel.
            if not any(
                fnmatch.fnmatchcase(path.relative_to(package).as_posix(), glob)
                for glob in self.PACKAGE_DATA_GLOBS
            )
        ]
        self.assertEqual(undeclared, [])

    def test_declared_globs_are_live_and_match_pyproject(self) -> None:
        package = ROOT / "src" / "nexteval"
        pyproject = self._pyproject()
        for glob in self.PACKAGE_DATA_GLOBS:
            with self.subTest(glob=glob):
                self.assertIn(glob, pyproject)
                self.assertTrue(
                    list(package.glob(glob)),
                    f"{glob} is declared but matches no file",
                )


class VersionConsistencyTests(unittest.TestCase):
    """`pyproject.toml` and `nexteval.__version__` must not drift apart.

    The version lives in two places, and nothing else forces them to agree.
    Users install by version; a wheel whose
    metadata and runtime disagree makes a run record unattributable.
    """

    def _pyproject_version(self) -> str:
        for line in (ROOT / "pyproject.toml").read_text().splitlines():
            stripped = line.strip()
            if stripped.startswith("version =") and "target-version" not in stripped:
                return stripped.split("=", 1)[1].strip().strip('"')
        self.fail("no version in pyproject.toml")

    def _runtime_version(self) -> str:
        for line in (ROOT / "src" / "nexteval" / "__init__.py").read_text().splitlines():
            if line.startswith("__version__"):
                return line.split("=", 1)[1].strip().strip('"')
        self.fail("no __version__ in nexteval/__init__.py")

    def test_declared_and_runtime_versions_agree(self):
        self.assertEqual(self._pyproject_version(), self._runtime_version())

    def test_the_shipped_coercion_default_is_lossless(self):
        """The shipped default repairs unambiguous provider shapes (`lossless`)."""

        from nexteval.options import SolverOptions

        self.assertEqual(SolverOptions().param_coercion, "lossless")

    def test_version_is_pep440_and_not_a_placeholder(self):
        version = self._runtime_version()
        parts = version.split(".")
        self.assertGreaterEqual(len(parts), 2, version)
        for part in parts:
            self.assertTrue(part.isdigit(), f"non-numeric component in {version}")
        self.assertNotEqual(version, "0.0.0")


if __name__ == "__main__":
    unittest.main()
