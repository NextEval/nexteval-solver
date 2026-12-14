# Release readiness

This page separates repository checks from maintainer decisions. A successful local
build does not publish a package or enable GitHub Pages by itself.

## Automated checks

Run these from the repository root:

```bash
python tools/generate_options_reference.py --check
python -m pytest -q
mkdocs build --strict
python -m build
```

The options reference is generated from `SolverOptions`. The tool manuals and
tool catalogs are generated from the runtime tool registries. CI checks the
options reference and strict documentation build; the Pages workflow builds
and deploys the same site from `main`.

## Before a public package release

- The project is licensed under Apache-2.0 (`LICENSE`), shipped in the wheel
  and the source distribution.
- Set the intended version in `pyproject.toml`, then create the matching tag
  (`vX.Y.Z`). The release workflow rejects a tag with a different version and
  publishes `nexteval-solver` to PyPI through Trusted Publishing from the
  `pypi` environment; the PyPI project must list this repository's
  `release.yml` workflow and that environment as a trusted publisher.
- Run provider-conformance probes with the exact model and endpoint that will
  be reported. Offline protocol tests do not establish live API behaviour.
- Run the external CLI probes for the supported Codex and Claude Code versions.
  A command-line parser check does not establish that the installed harness
  returns a valid NextEval action.
- Decide whether Windows support is advertised; the subprocess adapters have
  POSIX-specific behavior and remain a separate validation target.

## Documentation hosting

The repository contains `.github/workflows/pages.yml`, which builds the
MkDocs site and deploys it through GitHub Pages on pushes to `main`. The GitHub
repository must have Pages configured to use **GitHub Actions** as its source.
After the first deployment, verify the published URL and commit SHA in the
browser; a green workflow run alone is not a publication receipt.
