# Contributing

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Pull requests

- Work on a feature branch and open a pull request into `main`.
- Add tests for budget accounting, action validation, tool behavior, or trace changes.
- Do not commit generated `runs/` or benchmark result files.
- Do not add hidden test instances, reference values, or private verifier logic.
- Keep numerical changes separate from prompt/provider changes so their effects can be measured.

## Research evidence

Every benchmark report should record the commit, configuration, dimensions, problem split, budgets,
seeds, runner/model, and trace directories. A public smoke improvement is not a held-out result.

## Documentation

The API and option reference are part of the release surface. If
`SolverOptions` changes, regenerate and check the reference:

```bash
python tools/generate_options_reference.py --write
python tools/generate_options_reference.py --check
```

To preview the documentation site locally:

```bash
python -m pip install -e '.[docs]'
mkdocs serve
```

## Release checklist

External runtime changes must pass the exact profiles in
`src/nexteval/interop/runtime_versions.json` and the `agent-compatibility`
workflow. See [runtime compatibility](docs/runtime-compatibility.md).
The real-CLI gates use fake loopback providers, not account credentials.
Update protocol regression fixtures, pins and documentation together; never
relax attribution/replay/budget checks just to accept a new vendor version.

Before creating a release tag, update the project version and changelog, run
the unit tests, build a wheel, install that wheel into a clean environment, run
the generated-options check, and build the strict documentation site. The
release workflow rejects tags that do not match `[project].version` and
publishes `nexteval-solver` to PyPI only from matching version tags.
