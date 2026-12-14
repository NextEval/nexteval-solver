# Installation and first solve

## Install

After a release is published:

```bash
python -m pip install nexteval
```

For a checkout, use an isolated environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The core runtime uses NumPy, plus `tomli` on Python 3.10. Provider clients are implemented with the
standard library; no model SDK is required for the supported provider adapters.

## Whole-session tasks

The default public mode is a whole-session task agent. Configure a model and
let one runner session choose tools, read observations, continue after
method-local stopping conditions, and explicitly finish the task:

```python
import numpy as np
from nexteval import solve


def objective(x: np.ndarray) -> float:
    return float(np.dot(x, x))


result = solve(
    objective,
    np.array([2.0, -1.0, 0.5]),
    options={
        "model": "env",
        "maxfev": 80,
        "seed": 7,
    },
)

print(result.x)
print(result.fun)
print(result.nfev)
```

`maxfev` is the total objective-evaluation ceiling for this solve. It is not a
model-token budget and it is not a campaign limit. Every real call, including
repeated points, non-finite returns, and calls that raise an exception, is
counted by the ledger. The environment owns the objective and exposes only
the task tools; the agent never receives the Python callable, the problem
identity, a known optimum, or benchmark metadata.

The configured model must support provider tool calls. A text-only provider is
reported as a degraded protocol run; its result must not be pooled with valid
agent episodes.

## Provider configuration

Credentials are read from the environment and are never stored in a model
specification or trace:

```bash
export ANTHROPIC_BASE_URL="https://your-compatible-endpoint/v1"
export ANTHROPIC_AUTH_TOKEN="..."
export ANTHROPIC_MODEL="your-model-id"
```

For an OpenAI-compatible endpoint, pass a credential-free specification and
keep the secret in its environment variables:

```python
options = {
    "model": {
        "provider": "openai-compat",
        "base_url": "https://your-compatible-endpoint/v1",
        "model": "your-model-id",
    },
}
```

The same adapter covers OpenAI-compatible gateways such as DeepSeek;
the provider must actually implement tool calls.
Azure OpenAI uses a different wire contract, so select it explicitly rather
than changing headers manually:

```bash
export AZURE_OPENAI_ENDPOINT="https://RESOURCE.openai.azure.com"
export AZURE_OPENAI_DEPLOYMENT="the-deployment-name"
export AZURE_OPENAI_API_VERSION="2024-10-21"
export AZURE_OPENAI_API_KEY="..."
```

```python
options = {
    "model": {
        "provider": "azure-openai",
        "endpoint": "https://RESOURCE.openai.azure.com",
        "deployment": "the-deployment-name",
        "api_version": "2024-10-21",
    },
}
```

The Azure adapter sends `api-key`, puts the deployment in
`/openai/deployments/{deployment}/chat/completions`, adds `api-version`, and
omits the regular OpenAI JSON `model` field. `model` is accepted as an alias
for `deployment` in a declarative harness spec, but using `deployment` is less
ambiguous. Never put a key in the spec or source code.

Do not put API keys in Python source, TOML, JSON, trace directories, or issue
comments. Provider conformance depends on the endpoint actually returning
tool calls; HTTP connectivity alone is not conformance.

## Traces and reproducibility

Filesystem writes are off by default. Enable them explicitly:

```python
options = {
    "maxfev": 100,
    "seed": 0,
    "trace": "trajectory",
    "run_dir": "runs/example",
}
```

Use `trace="summary"` for a compact receipt, `"trajectory"` for evaluation
and decision history, and `"debug"` or `"develop"` when tool-level diagnostics
are needed. Model prompts, responses, and hidden reasoning are not written as
solver evidence by these trace presets.

## Declaring observation noise

`objective_noise` states what you know about the objective's observations.
It is your declaration; NextEval never infers it from the objective.

| `objective_noise` | Meaning | Automatic `cache_evaluations` |
| --- | --- | --- |
| `"unknown"` (default) | You have not said whether observations are noisy | off |
| `"none"` | You declare deterministic observations | on |
| `"present"` | You declare noisy observations | off |

With caching on, a repeated point is answered from the ledger: it spends no
evaluation and adds no information. With caching off, a repeated point costs
one real evaluation and records a new observation. `cache_evaluations=False`
always works; `cache_evaluations=True` is refused with `"present"` (before any
evaluation) and, with `"unknown"`, is an expert override that warns and is
recorded. The kernel turns the declaration into one observation statement
that every agent receives -- the built-in, Claude and Codex task runners
alike -- and records the requested and effective settings,
the statement version and its hash in the trace manifest, the summary and
`result.observation_policy`. The declaration adds no averaging, noise
detection or extra evaluations, and it never changes a recorded value.

The incumbent is the lowest recorded value over every measurement, so with
caching off it can be a later measurement of a point the ledger already
holds. Kernel models use one value per distinct point: its first measurement,
except at the incumbent's point, where they use the incumbent's value. Every
measurement stays in the ledger.

If your objective is deterministic, set `objective_noise="none"` to cache
repeated points; the default re-evaluates them. Blind benchmark tracks should keep the default
`"unknown"` for every feature, and treat `"present"` as a separate informed
track.

## Objective failures and non-finite values

The objective is called only through the kernel. Exceptions and non-finite
returns are recorded in the evaluation ledger and handled according to the
invalid-evaluation policy; they do not bypass the global `maxfev` ceiling.
Use `initial_recovery_evals` when a problem may reject the initial point.

A failure can belong to one call rather than to the point (a transient
solver failure, a random NaN), so the kernel measures a point whose first
value is non-finite once more before it concludes anything from it: in the
trust-region campaign and in every single-step action (`execute_action`, the
per-tool `act_*` tools). The re-measurement is a
real call: it spends one evaluation and is a second ledger record at the same
point. Only a point's first measurement is re-measured, and only while the
run's own re-measurements have not shown failures to be persistent more often
than transient, so a deterministic domain edge costs one extra evaluation per
run. The other campaigns handle invalid values by their own rules.

## What to check before comparing results

At minimum, record the solver version, harness and model,
thinking configuration, feature transform, seed, `maxfev`, trace status, and
whether `comparable_under_budget` is true. A final `success=True` alone is not
enough to establish a valid benchmark result.
