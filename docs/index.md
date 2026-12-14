# NextEval Solver

NextEval is a Python derivative-free optimizer for opaque scalar objectives.
It exposes a SciPy-style `fun, x0, options` interface while keeping the
objective, evaluation ledger, budget, candidate validation, and termination in
a trusted kernel.

> **Agentic optimization, with a trusted numerical core.**
>
> The model chooses among bounded derivative-free campaigns. The kernel owns
> the objective, evaluation count, candidate validation, history, and final
> result.

## Start here

- [Installation and first solve](usage.md)
- [Complete `SolverOptions` reference](options.md)
- [Public API and result fields](api.md)
- [Agent and provider setup](agent-configuration.md)
- [Architecture and trust boundaries](architecture.md)
- [Support matrix](support-matrix.md)
- [Release readiness](release-checklist.md)

## Install

```bash
python -m pip install https://github.com/NextEval/nexteval-solver/releases/download/v1.0.0/nexteval_solver-1.0.0-py3-none-any.whl
```

The import name is `nexteval`. The defaults of NextEval Solver 1.0 are the
paper configuration: its single toolset (toolset identifier
`nexteval.toolset/1`), prompt `task-shared/1`, and the
built-in runner wrapped in `FallbackRunner`; see the [README](https://github.com/NextEval/nexteval-solver#paper-configuration-the-default).

The numerical runtime uses NumPy. Python 3.10 also installs the small `tomli`
parser for Codex configuration; newer Python versions use `tomllib`.
Provider clients use the standard library;
model SDKs and external harnesses remain optional integrations.

## Design in one sentence

The model chooses *which bounded optimization campaign to run*; the kernel
performs and meters every objective evaluation.

## Documentation commands

The repository keeps the option table synchronized with the `SolverOptions`
dataclass. From a checkout:

```bash
python tools/generate_options_reference.py --check
```

To regenerate the table after changing an option:

```bash
python tools/generate_options_reference.py --write
```

The site is built with MkDocs:

```bash
python -m pip install -e '.[docs]'
mkdocs serve
```

The same source can be built in CI with `mkdocs build --strict`.

The options page is generated from the public `SolverOptions` dataclass. After
changing an option, regenerate and verify it with:

```bash
python tools/generate_options_reference.py --write
python tools/generate_options_reference.py --check
```
