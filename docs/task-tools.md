# Task-agent tools (nexteval.task-agent/2)

Generated from `nexteval/agent/task_tools.py`. Do not edit by hand;
`tests/test_task_tools.py` fails when this file drifts from the source.

One long-lived agent runner owns the whole optimization episode and
talks to the trusted environment exclusively through these tools.
The read/memory tools are the same specification objects as the
session tools; the task agent adds `get_situation`,
`get_state`, `preview_model`, `execute_action`, `finalize`, and the
kernel campaign tools listed at the end (generated from the nexteval.toolset/1
catalog's campaign manuals). Campaign tools and `execute_action` are
the only tools that spend objective evaluations; there is no
record/log tool — the environment appends every ledger, action, and
trace record mechanically. Per-proposal-tool parameter schemas are
generated from the tool catalog and delivered in the task
description's `action_tools` field, versioned by the catalog fingerprint.

## `get_situation`

- category: observation-read
- budget class: `session-read`
- summary: Read the strategist's one-page picture: budget, incumbent, progress rate and stall count, model credibility and recent realized ratios, curvature and quadratic-consistency evidence, the kernel radius and each method family's saved scale, the campaign log, and which campaigns and tools currently satisfy their preconditions (with reasons when they do not). It ranks nothing.
- input schema: `{"additionalProperties": false, "properties": {}, "type": "object"}`
- output: {budget, incumbent, progress, scale, model, campaigns, readiness}
- failure modes:
  - episode already terminated — charged
- example: `{}`

## `get_state`

- category: observation-read
- budget class: `session-read`
- summary: Read the compact solver state on demand: dimension, evaluations used/remaining, incumbent value and point, search scale, and the episode limits. Nothing is pushed to you automatically — call this when you want the current numbers.
- input schema: `{"additionalProperties": false, "properties": {}, "type": "object"}`
- output: {dimension, evaluations_used, evaluation_ceiling, remaining_objective_evaluations, f_best, x_best, search_scale, actions_executed, tool_calls_used, limits}
- failure modes:
  - episode already terminated — charged
- example: `{}`

## `read_diagnostic`

- category: observation-read
- budget class: `session-read`
- summary: Read one named solver diagnostic (progress, local_model, geometry, trust_region, decision_log, ...) computed from the frozen snapshot. Costs zero objective evaluations; charged one session read attempt.
- input schema: `{"additionalProperties": false, "properties": {"name": {"description": "diagnostic name; an unknown name is answered with the valid names", "type": "string"}}, "required": ["name"], "type": "object"}`
- output: the diagnostic's JSON payload, as documented in the tool catalog
- failure modes:
  - unknown diagnostic name — the attempt is still charged
  - result would exceed the session character budget — charged, not served
- example: `{"name": "local_model"}`

## `read_history`

- category: observation-read
- budget class: `session-read`
- summary: Read a bounded, read-only view of the evaluation ledger: the k most recent records, the k best valid records, or the records a named tool produced. Never the live ledger; records cannot be altered.
- input schema: `{"additionalProperties": false, "properties": {"k": {"default": 5, "description": "how many records to return (clamped to 1-50)", "maximum": 50, "minimum": 1, "type": "integer"}, "tool": {"description": "source tool name; required for view=by_tool", "type": "string"}, "view": {"description": "'recent' = last k records in ledger order; 'best' = k lowest-valued VALID records; 'by_tool' = records the named source tool produced", "enum": ["recent", "best", "by_tool"], "type": "string"}}, "required": ["view"], "type": "object"}`
- output: a list of evaluation records (eval_id, x, value, valid, source_tool)
- failure modes:
  - unknown view; missing tool for by_tool — charged
- example: `{"k": 3, "view": "best"}`

## `read_manual`

- category: reference-read
- budget class: `session-read`
- summary: Read the manual of one proposal tool at brief or full detail. Brief carries every parameter with bounds and defaults — enough to emit a valid action.
- input schema: `{"additionalProperties": false, "properties": {"detail": {"default": "brief", "description": "'brief' carries every parameter with bounds and defaults and is enough to emit a valid action; 'full' adds rationale, caveats and citations", "enum": ["brief", "full"], "type": "string"}, "tool_id": {"description": "catalog id of the proposal tool, e.g. 'model_step' -- NOT the prefixed action-tool name 'act_model_step'", "type": "string"}}, "required": ["tool_id"], "type": "object"}`
- output: the manual text at the requested detail
- failure modes:
  - unknown tool id, or the run's bounded manual store is exhausted — charged
- example: `{"detail": "brief", "tool_id": "model_step"}`

## `search_knowledge`

- category: reference-read
- budget class: `session-read`
- summary: Search the bounded expert-knowledge cards. Returns up to `limit` cards with their ids and text.
- input schema: `{"additionalProperties": false, "properties": {"limit": {"default": 1, "description": "maximum number of cards to return (1-3)", "maximum": 3, "minimum": 1, "type": "integer"}, "query": {"description": "free-text search over the expert-knowledge cards; matched against card text, not a card id", "type": "string"}}, "required": ["query"], "type": "object"}`
- output: a list of {card_id, text}
- failure modes:
  - knowledge store exhausted for this decision — charged
- example: `{"limit": 1, "query": "geometry repair rank deficient"}`

## `read_memory`

- category: memory
- budget class: `session-read`
- summary: List your own memory notes (persisted across decisions of this run), with the memory budget and usage.
- input schema: `{"additionalProperties": false, "properties": {}, "type": "object"}`
- output: {entries: [{note_id, decision_id, text}], chars_used, budget}
- failure modes:
  - no memory store configured for this run — charged
- example: `{}`

## `memory_write`

- category: memory
- budget class: `session-memory`
- summary: Append one bounded planning note to your memory. Notes persist across decisions and are visible only to you and the audit trail — the solver never reads them. Rejected (never truncated) when a budget would be exceeded.
- input schema: `{"additionalProperties": false, "properties": {"text": {"description": "the note; per-entry char cap applies", "type": "string"}}, "required": ["text"], "type": "object"}`
- output: the stored note: {note_id, decision_id, text}
- failure modes:
  - empty text; per-entry, total-char, or entry-count budget exceeded — charged, nothing stored
- example: `{"text": "quadratic model over-promised twice near x_best; poll before trusting it again"}`

## `memory_delete`

- category: memory
- budget class: `session-memory`
- summary: Delete one of your memory notes by note_id, freeing its budget.
- input schema: `{"additionalProperties": false, "properties": {"note_id": {"description": "id of a note returned by read_memory; deleting frees its share of the memory budget", "minimum": 1, "type": "integer"}}, "required": ["note_id"], "type": "object"}`
- output: {deleted: note_id}
- failure modes:
  - unknown note_id — charged, nothing deleted
- example: `{"note_id": 2}`

## `preview_model`

- category: observation-read
- budget class: `session-read`
- summary: Zero-cost preview: fit the requested model class from the ledger (the kernel's own fit, at the current radius) and report its credibility, its trust-region step and predicted reduction, its Newton point when positive definite, and the predicted value at an optional query offset from the incumbent. Spends nothing and records nothing: a hypothesis, not a result.
- input schema: `{"additionalProperties": false, "properties": {"model": {"default": "auto", "description": "'mfn_quadratic' is the trust-region campaign's own model (minimum-Frobenius-norm, carrying its saved curvature); 'auto' picks the richest usable class", "enum": ["auto", "mfn_quadratic", "quadratic", "diagonal_quadratic", "linear"], "type": "string"}, "query_offset": {"description": "optional displacement from the incumbent (problem dimension) at which to report the model's predicted value", "items": {"type": "number"}, "type": "array"}, "radius_fraction": {"default": 1.0, "description": "trust-region step cap as a fraction of the current kernel radius", "maximum": 1.0, "minimum": 0.05, "type": "number"}}, "type": "object"}`
- output: {model: {class, points_used, usable, determined, condition, ...}, trust_region_step: {point, step_norm, predicted_reduction}, newton: {point, predicted_value, distance_over_radius, positive_definite}, query: {offset, predicted_value}}
- failure modes:
  - the class cannot be fitted yet (too few poised points) — reported, charged
  - query_offset of the wrong length — charged
- example: `{"model": "mfn_quadratic", "radius_fraction": 1.0}`

## `execute_action`

- category: sampling-action
- budget class: `objective-evaluations`
- summary: Execute ONE single-step sampling action from the proposal catalog NOW (model_step, geometry_repair, direction_step, poll_set, ...). Use it for a hand-chosen step a campaign cannot express. The environment validates the named tool and parameters against the generated catalog schema (see the task description's action_tools), evaluates the resulting point or batch through the trusted kernel — truncated to the remaining objective budget — appends the ledger records, updates the radius, and returns the real outcomes (eval_id, x, value, validity, cache_hit) plus the radius transition. An invalid action costs no evaluations, mutates nothing, and is returned as a structured error. A non-finite value (NaN, +/-Inf) or an objective error can belong to the call rather than to the point, so the kernel measures such a point once more, at one more evaluation, before it concludes anything from it, and settles the action on the second measurement. Only a point's first measurement is re-measured, and only while the run's re-measurements have not shown failures to be persistent more often than transient; both calls are recorded and every failed call counts toward the invalid-evaluation limit.
- input schema: `{"additionalProperties": false, "properties": {"parameters": {"description": "must satisfy that tool's schema", "type": "object"}, "purpose": {"enum": ["exploit", "explore", "geometry", "measure"], "type": "string"}, "rationale": {"description": "auditable memo, <=120 words", "type": "string"}, "tool": {"description": "proposal tool id from action_tools", "type": "string"}}, "required": ["tool"], "type": "object"}`
- output: {ok, evaluations: [{eval_id, x, value, valid, cache_hit}], improved, f_best, remaining_objective_evaluations, ratio, search_scale: {old, new, reason}, truncated_from}. A re-measured point appears twice in `evaluations`, in call order; the second record carries `nonfinite_retry: true` and `retry_of_eval_id`. `ratio` is the trust-region agreement: actual improvement divided by the model's predicted improvement (negative means the step made things worse than predicted; near 1 means the model is trustworthy at this scale). `search_scale` reports how the environment resized its step-length scale in response, with the reason.
- failure modes:
  - unknown tool or schema-invalid parameters — structured error carrying the tool's exact schema and a valid example; no evaluation spent, no state mutated
  - tool precondition unmet (e.g. too few points to fit the requested model) — structured error with the tool's preconditions; nothing spent
  - objective budget already exhausted — the episode terminates cleanly
  - second sampling action in the same model turn — deferred with a structured notice, nothing spent: re-decide with the first action's result (reads are unrestricted)
- example: `{"parameters": {"model": "auto", "radius_fraction": 1.0, "step": "trust_region"}, "purpose": "exploit", "rationale": "geometry-adequate model and healthy trust region", "tool": "model_step"}`

## `finalize`

- category: episode-control
- budget class: `episode-control`
- summary: End the task deliberately. The result is the running minimum over the evaluation ledger — nothing you state here changes what was recorded. A campaign's stop (resolution_floor, radius_floor, stalled, length_floor) ends that method at that scale, not the task: the budget stays available and you choose what runs next. Prefer to use the budget; finalize early when the evidence says further spending is not worth it, and say why. After a hard limit has already ended the task, finalize is accepted once more without changing the recorded stop reason.
- input schema: `{"additionalProperties": false, "properties": {"reason": {"type": "string"}}, "type": "object"}`
- output: terminates the episode with status 'agent finalized'; idempotent after a hard limit
- example: `{"reason": "converged: last five evaluations changed f_best by <1e-9"}`

## Campaign tools (kernel methods, `nexteval.toolset/1`)

### `run_trust_region`

- budget class: `objective-evaluations`
- description: Run up to `max_evaluations` iterations of the kernel's model-based trust-region method (minimum-Frobenius-norm quadratic models, ratio test, geometry repair, two-radius resolution control) and report every step. The run's initial radius is 1.0 (SciPy COBYQA's default); the resolution reduces by tenths down to rhoend. A fresh non-finite value is measured once more before the region concludes anything from it. Evaluation cost: one evaluation per reported step, at most max_evaluations. Preconditions: at least one valid evaluation exists Informed by: situation, structure Runs NOW inside the trusted kernel and returns every step (eval_id, value, improved, ratio, radius) plus f_best before/after, the stop reason and the family's saved continuation state. A campaign that cannot start returns a precondition error and spends nothing. One sampling action per model turn. Its stop reason ends this campaign only, never the task: at a floor (resolution_floor, radius_floor, length_floor) or a stall the budget stays available and you choose what runs next -- a campaign started while the kernel scale is at rhoend takes the initial radius as its scale reference unless you pass one.
- input schema: `{"additionalProperties": false, "properties": {"continuation": {"description": "'resume' continues the family's saved radius, resolution, curvature and interpolation set; 'reset' starts from the current kernel radius with no carried curvature; 'auto' resumes when saved state exists.", "enum": ["auto", "resume", "reset"], "type": "string"}, "max_evaluations": {"description": "Objective evaluations this campaign may spend (also capped by the run's campaign_max_evals and the remaining budget).", "maximum": 1000, "minimum": 1, "type": "integer"}, "npt": {"description": "Interpolation-set size: 'minimal' n+2, 'standard' 2n+1, 'full' (n+1)(n+2)/2; 'auto' is standard (2n+1) in every dimension.", "enum": ["auto", "minimal", "standard", "full"], "type": "string"}, "purpose": {"description": "What this spend is for (recorded, audited).", "enum": ["exploit", "explore", "geometry", "measure"], "type": "string"}, "radius_factor": {"description": "Initial trust-region radius as a multiple of the current kernel radius (reset only).", "maximum": 20.0, "minimum": 0.05, "type": "number"}, "radius_reference": {"description": "What radius_factor multiplies on reset: the current kernel radius, the run's initial radius (collapse-independent), or the spread of the sample around the incumbent.", "enum": ["current_radius", "initial_radius", "history_spread"], "type": "string"}, "rationale": {"description": "Auditable memo, <=120 words.", "type": "string"}, "resolution_floor": {"description": "Lowest resolution rho this campaign may reach (absolute; 0 means the run's rhoend).", "minimum": 0.0, "type": "number"}, "stall_limit": {"description": "Stop after this many consecutive non-improving model steps (default 2n+1).", "maximum": 200, "minimum": 1, "type": "integer"}}, "required": [], "type": "object"}`

### `run_line_search`

- budget class: `objective-evaluations`
- description: Bracketing plus safeguarded parabolic search along one direction: the model's valley axis, its descent direction, the last successful displacement, a coordinate, or a custom vector. Evaluation cost: one evaluation per probe, at most max_evaluations. Preconditions: 'valley_axis' and 'model_descent' need a usable quadratic model (n+1 poised points; the trust region campaign builds one); 'last_successful_step' needs one improving step in the history; 'custom' needs direction_vector of the problem dimension Informed by: situation, structure Runs NOW inside the trusted kernel and returns every step (eval_id, value, improved, ratio, radius) plus f_best before/after, the stop reason and the family's saved continuation state. A campaign that cannot start returns a precondition error and spends nothing. One sampling action per model turn. Its stop reason ends this campaign only, never the task: at a floor (resolution_floor, radius_floor, length_floor) or a stall the budget stays available and you choose what runs next -- a campaign started while the kernel scale is at rhoend takes the initial radius as its scale reference unless you pass one.
- input schema: `{"additionalProperties": false, "allOf": [{"else": {"not": {"required": ["direction_vector"]}}, "if": {"properties": {"direction": {"const": "custom"}}, "required": ["direction"]}, "then": {"required": ["direction_vector"]}}], "properties": {"direction": {"description": "Where the direction comes from.", "enum": ["valley_axis", "model_descent", "last_successful_step", "coordinate", "custom"], "type": "string"}, "direction_vector": {"description": "The custom direction (orientation only; the kernel normalises it). Required for 'custom', rejected otherwise.", "items": {"type": "number"}, "minItems": 1, "type": "array"}, "index": {"description": "Coordinate to search when direction is 'coordinate' (modulo the dimension).", "minimum": 0, "type": "integer"}, "initial_step": {"description": "First probe length as a multiple of the current kernel radius.", "maximum": 10.0, "minimum": 0.05, "type": "number"}, "max_evaluations": {"description": "Evaluations this search may spend.", "maximum": 50, "minimum": 1, "type": "integer"}, "max_step_factor": {"description": "Largest probe as a multiple of the initial step.", "maximum": 1000.0, "minimum": 1.0, "type": "number"}, "purpose": {"description": "What this spend is for (recorded, audited).", "enum": ["exploit", "explore", "geometry", "measure"], "type": "string"}, "rationale": {"description": "Auditable memo, <=120 words.", "type": "string"}}, "required": [], "type": "object"}`

### `run_poll_sweep`

- budget class: `objective-evaluations`
- description: Classical direct search: poll a positive spanning basis around the incumbent, re-centre on any improvement, halve the length after a complete, all-valid unsuccessful sweep. A non-improving sweep containing invalid values returns control with stop_reason 'inconclusive_sweep' without shrinking. Evaluation cost: one evaluation per polled direction, at most max_evaluations. Preconditions: at least one valid evaluation exists Informed by: situation Runs NOW inside the trusted kernel and returns every step (eval_id, value, improved, ratio, radius) plus f_best before/after, the stop reason and the family's saved continuation state. A campaign that cannot start returns a precondition error and spends nothing. One sampling action per model turn. Its stop reason ends this campaign only, never the task: at a floor (resolution_floor, radius_floor, length_floor) or a stall the budget stays available and you choose what runs next -- a campaign started while the kernel scale is at rhoend takes the initial radius as its scale reference unless you pass one.
- input schema: `{"additionalProperties": false, "properties": {"basis": {"description": "Direction family.", "enum": ["maximal_positive", "minimal_positive", "orthogonal_random"], "type": "string"}, "length": {"description": "Initial poll length as a multiple of the current kernel radius.", "maximum": 10.0, "minimum": 0.05, "type": "number"}, "max_evaluations": {"description": "Evaluations this sweep may spend (default: two full sweeps).", "maximum": 1000, "minimum": 1, "type": "integer"}, "opportunistic": {"description": "Re-centre at the first improvement (true) or finish the sweep first (false).", "type": "boolean"}, "purpose": {"description": "What this spend is for (recorded, audited).", "enum": ["exploit", "explore", "geometry", "measure"], "type": "string"}, "rationale": {"description": "Auditable memo, <=120 words.", "type": "string"}}, "required": [], "type": "object"}`

### `run_coordinate_search`

- budget class: `objective-evaluations`
- description: Compass search with one step size per coordinate: a success doubles that axis's step, a failure on both signs halves it; the step sizes persist across campaigns. Evaluation cost: one evaluation per axis probe, at most max_evaluations. Preconditions: at least one valid evaluation exists Informed by: situation Runs NOW inside the trusted kernel and returns every step (eval_id, value, improved, ratio, radius) plus f_best before/after, the stop reason and the family's saved continuation state. A campaign that cannot start returns a precondition error and spends nothing. One sampling action per model turn. Its stop reason ends this campaign only, never the task: at a floor (resolution_floor, radius_floor, length_floor) or a stall the budget stays available and you choose what runs next -- a campaign started while the kernel scale is at rhoend takes the initial radius as its scale reference unless you pass one.
- input schema: `{"additionalProperties": false, "properties": {"continuation": {"description": "'resume' keeps the saved per-axis steps; 'reset' seeds every axis from length.", "enum": ["auto", "resume", "reset"], "type": "string"}, "expansion": {"description": "Growth factor of an axis step after a success.", "maximum": 4.0, "minimum": 1.1, "type": "number"}, "length": {"description": "Seed step size as a multiple of the current kernel radius (reset only).", "maximum": 10.0, "minimum": 0.05, "type": "number"}, "max_evaluations": {"description": "Evaluations this campaign may spend (default 2n).", "maximum": 1000, "minimum": 1, "type": "integer"}, "purpose": {"description": "What this spend is for (recorded, audited).", "enum": ["exploit", "explore", "geometry", "measure"], "type": "string"}, "rationale": {"description": "Auditable memo, <=120 words.", "type": "string"}}, "required": [], "type": "object"}`

### `newton_jump`

- budget class: `objective-evaluations`
- description: One evaluation at the unconstrained minimiser of a determined, positive-definite quadratic model: the hypothesis test that the objective is (locally) a quadratic. Evaluation cost: one objective evaluation per jump, at most max_evaluations; a chain stops at the first jump that fails to improve. Preconditions: a determined quadratic model exists: either the least-squares quadratic over more than (n+1)(n+2)/2 points, or a usable minimum-Frobenius model over n+1 poised points; its Hessian is positive definite Informed by: structure, situation Runs NOW inside the trusted kernel and returns every step (eval_id, value, improved, ratio, radius) plus f_best before/after, the stop reason and the family's saved continuation state. A campaign that cannot start returns a precondition error and spends nothing. One sampling action per model turn. Its stop reason ends this campaign only, never the task: at a floor (resolution_floor, radius_floor, length_floor) or a stall the budget stays available and you choose what runs next -- a campaign started while the kernel scale is at rhoend takes the initial radius as its scale reference unless you pass one.
- input schema: `{"additionalProperties": false, "properties": {"max_evaluations": {"description": "Chain length. After an improving jump the model is refitted on the enlarged sample around the new incumbent and the next jump is taken, until a jump fails to improve, the model stops being positive definite, the predicted gain reaches rounding level, or this many evaluations are spent. 1 is the single hypothesis test.", "maximum": 50, "minimum": 1, "type": "integer"}, "model": {"description": "'auto' prefers the determined least-squares quadratic, then the minimum-Frobenius model.", "enum": ["auto", "quadratic", "mfn_quadratic"], "type": "string"}, "purpose": {"description": "What this spend is for (recorded, audited).", "enum": ["exploit", "explore", "geometry", "measure"], "type": "string"}, "rationale": {"description": "Auditable memo, <=120 words.", "type": "string"}}, "required": [], "type": "object"}`

### `run_geometry_rebuild`

- budget class: `objective-evaluations`
- description: Spend evaluations to make the sample determine a model class: each point is placed where it adds the most independent information to the design. Evaluation cost: one evaluation per placed point, at most max_evaluations. Preconditions: at least one valid evaluation exists Informed by: situation Runs NOW inside the trusted kernel and returns every step (eval_id, value, improved, ratio, radius) plus f_best before/after, the stop reason and the family's saved continuation state. A campaign that cannot start returns a precondition error and spends nothing. One sampling action per model turn. Its stop reason ends this campaign only, never the task: at a floor (resolution_floor, radius_floor, length_floor) or a stall the budget stays available and you choose what runs next -- a campaign started while the kernel scale is at rhoend takes the initial radius as its scale reference unless you pass one.
- input schema: `{"additionalProperties": false, "properties": {"length": {"description": "Distance of the new points from the incumbent, in kernel radii.", "maximum": 4.0, "minimum": 0.25, "type": "number"}, "max_evaluations": {"description": "Evaluations this rebuild may spend (default: the missing count).", "maximum": 200, "minimum": 1, "type": "integer"}, "model": {"description": "Which class the design should determine.", "enum": ["linear", "quadratic"], "type": "string"}, "purpose": {"description": "What this spend is for (recorded, audited).", "enum": ["exploit", "explore", "geometry", "measure"], "type": "string"}, "rationale": {"description": "Auditable memo, <=120 words.", "type": "string"}}, "required": [], "type": "object"}`

### `run_global_surrogate`

- budget class: `objective-evaluations`
- description: Fit ONE polynomial to every distinct valid point by least squares (total degree 2 or 4, whichever predicts a held-out fifth of the sample better); when it predicts those values to 1% of their spread, minimise it from the incumbent and from random starts in the sample's box and evaluate its lowest distinct minimisers that are not yet in the sample: a test of where a global fit puts the minimum. Evaluation cost: one objective evaluation per candidate, at most max_evaluations. Preconditions: at least 2n+2 distinct valid points; a degree-2 fit is supported: its coefficient count is below 0.8 of the training points and at most 400; the fit is predictive: its held-out RMSE is at most 1% of the spread of the values; the fitted polynomial has a minimiser within the step guard that is not already evaluated Informed by: situation Runs NOW inside the trusted kernel and returns every step (eval_id, value, improved, ratio, radius) plus f_best before/after, the stop reason and the family's saved continuation state. A campaign that cannot start returns a precondition error and spends nothing. One sampling action per model turn. Its stop reason ends this campaign only, never the task: at a floor (resolution_floor, radius_floor, length_floor) or a stall the budget stays available and you choose what runs next -- a campaign started while the kernel scale is at rhoend takes the initial radius as its scale reference unless you pass one.
- input schema: `{"additionalProperties": false, "properties": {"max_evaluations": {"description": "Candidates to evaluate, lowest predicted value first.", "maximum": 10, "minimum": 1, "type": "integer"}, "purpose": {"description": "What this spend is for (recorded, audited).", "enum": ["exploit", "explore", "geometry", "measure"], "type": "string"}, "rationale": {"description": "Auditable memo, <=120 words.", "type": "string"}, "starts": {"description": "Starts for minimising the fitted polynomial; the first is the incumbent. Costs no evaluations.", "maximum": 200, "minimum": 1, "type": "integer"}}, "required": [], "type": "object"}`

### `run_analysis`

- budget class: `objective-evaluations`
- description: Run your own Python code on a read-only copy of every evaluation so far (numpy; scipy when installed) and evaluate the candidate points it returns, in order. Use it to compute what the catalog does not: fit any model to the whole sample (polynomial, separable, sum of squares, ...) and test its minimiser, check a structural hypothesis, or queue several points from one script. Two helpers are predefined: `candidates = suggest(3)` alone is a complete call that fits a quartic and a quadratic to every valid evaluation and returns the minimisers of the better one when it predicts held-out values. The code's printed output comes back to you; with max_evaluations=0 nothing is evaluated. Evaluation cost: no evaluations for the analysis; one objective evaluation per candidate, at most max_evaluations. Preconditions: the code runs without an error within timeout_s; `candidates`, when set, is a list of finite points of length n Runs NOW inside the trusted kernel and returns every step (eval_id, value, improved, ratio, radius) plus f_best before/after, the stop reason and the family's saved continuation state. A campaign that cannot start returns a precondition error and spends nothing. One sampling action per model turn. Its stop reason ends this campaign only, never the task: at a floor (resolution_floor, radius_floor, length_floor) or a stall the budget stays available and you choose what runs next -- a campaign started while the kernel scale is at rhoend takes the initial radius as its scale reference unless you pass one.
- input schema: `{"additionalProperties": false, "properties": {"code": {"description": "Python source run once as a script with the names above, fit_poly and suggest included; print what you want to read and set `candidates` to the points to evaluate.", "maxLength": 20000, "type": "string"}, "max_evaluations": {"description": "At most this many candidates are evaluated, in order; 0 = analysis only.", "maximum": 20, "minimum": 0, "type": "integer"}, "purpose": {"description": "What this spend is for (recorded, audited).", "enum": ["exploit", "explore", "geometry", "measure"], "type": "string"}, "rationale": {"description": "Auditable memo, <=120 words.", "type": "string"}, "timeout_s": {"description": "CPU seconds the code may use.", "maximum": 30, "minimum": 1, "type": "number"}}, "required": ["code"], "type": "object"}`
