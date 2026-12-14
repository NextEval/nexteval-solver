# Direct-search fallback

## When to use

Use a poll or randomized direct-search step when local models are unreliable, recent model steps fail,
or the trajectory is stagnant.

## Preferred actions

Poll directions should cover the ambient space over time. Reduce the sampling radius after repeated
unsuccessful search steps and preserve at least one deterministic fallback path.

## Failure modes

An invalid action does not end the run: it is refused with a structured error and spends no
evaluation, so correct it or choose another action.
