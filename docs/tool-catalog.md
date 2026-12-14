# Tool catalog

<!-- GENERATED FILE — do not edit by hand.
     Source: src/nexteval/catalog/manuals.py
     Regenerate: python -m nexteval.catalog.render > docs/tool-catalog.md
     tests/test_catalog.py fails if this file drifts from the source. -->

- catalog version: `1.0`
- fingerprint: `f05cbbbd31b614c327bcca8e11bb1c747a39fdc61bda42232fe06b2c96301322`
- proposal tools: 10
- observation tools: 12

The same `ToolManual` objects rendered below generate the JSON-Schema the kernel
validates actions against and the bounded manual text shown to the policy, so a
schema and its documentation cannot disagree.

## Observation tools

### `progress` (observation)
Cheap progress and stagnation counters, present in every observation.
- fields:
  - `valid_requests`: number of finite objective values recorded so far
  - `improvements`: how many times the incumbent has improved
  - `stagnation`: evaluations since the last improvement
  - `best_value`: current incumbent value
  - `budget_fraction_used`: nfev / maxfev
  - `recent_relative_improvement`: relative gain over the last few evaluations
- cost: no objective evaluations; recomputed at most once per decision

### `decision_log` (observation)
Bounded record of settled decisions: what ran, what was rejected, what it produced.
- fields:
  - `total_decisions`: how many decisions the kernel has settled this run
  - `window`: how many of them the bounded in-memory record still holds
  - `rejected_decisions`: settled decisions whose record carries a rejected attempt
  - `by_tool`: settled-decision counts per tool
  - `recent`: the last few decisions: tool, validated parameters, purpose, decided_by, fallback_kind, rejected_attempts (source + clipped error), produced eval_ids, cache_hits, improved, ratio, radius transition
  - `last_rejected`: the most recent decision that carried a rejection, in full
- caveats:
  - This is the DECISION stream, not the evaluation ledger: point coordinates and observed values live in the ledger views. Rationales and error texts are clipped; the window is bounded and old entries fall off.
- cost: no objective evaluations; recomputed at most once per decision

### `history_digest` (observation)
Bounded summary of the whole evaluated history, not just a recent window.
- fields:
  - `total`: ledger length, and counts of valid / invalid / distinct points
  - `best_trajectory`: downsampled best-so-far series
  - `value_quantiles`: min / q25 / median / q75 / max of observed values
  - `coordinate_span`: per-coordinate min and max of sampled points (bounded)
  - `top_points`: the few best distinct points seen, with values
  - `incumbent_offset`: distance from the incumbent to the sample centroid
- caveats:
  - Arrays are truncated in high dimension; absence of a field means it was omitted for size, not that it is zero.
- cost: no objective evaluations; recomputed at most once per decision

### `geometry` (observation)
Sample-set geometry around the incumbent, measured at several scales.
- fields:
  - `scales`: for each of 0.5x, 1x and 2x the radius: point count, affine rank, singular values of the normalised displacement matrix, and a poisedness proxy
  - `affine_rank`: affine rank of the displacement set at the current radius
  - `poisedness_proxy`: smallest over largest singular value; 0 means degenerate, 1 means perfectly balanced. A computable surrogate for Lambda-poisedness, not Lambda itself
  - `weak_direction`: unit direction least represented in the current sample
  - `min_pairwise_distance`: closest pair of sampled points, in radius units
- caveats:
  - The poisedness proxy is a conditioning surrogate. True Lambda-poisedness is defined through Lagrange polynomials over a region and is more expensive; the surrogate is monotone in the same direction but is not a bound.
- cost: no objective evaluations; recomputed at most once per decision

### `local_model` (observation)
Fitted local polynomial models with credibility evidence for each class.
- fields:
  - `linear`: n+1 coefficient fit: rank, condition, in_sample_rmse, predictive_rmse_loo, credibility label, gradient, gradient norm, usable flag
  - `diagonal_quadratic`: 2n+1 coefficient fit, same report fields plus curvature
  - `quadratic`: (n+1)(n+2)/2 coefficient fit, same report fields plus Hessian eigenvalue range; absent when the sample cannot support it
  - `supported_classes`: classes whose parameter count the current sample meets
  - `selected_class`: the richest credible class — a fact about the data, not advice
  - `sample_count`: how many distinct valid points entered the fit
  - `credibility`: per usable class. With LOO: 'regression_with_loo' (predictive_rmse_loo estimates out-of-sample error). Without LOO the label is DYNAMIC, folding in `recent_realized_ratios` (realized step `ratio` values of recent model_step decisions attributed to this class; 'auto' attributes to the selected class): 'interpolation_unvalidated' (no ratios yet — no empirical evidence), 'interpolation_contradicted' (recent ratios weak or negative — do not rely on this model at this scale), or 'interpolation_ratio_consistent' (recent ratios acceptable; scale-local support only, never trust). `predictive_evidence` is 'none' or 'loo'
  - `geometry_adequate`: the fit sample has full rank, acceptable conditioning, and locality — a statement about the SAMPLE GEOMETRY (with smoothness assumptions, the premise of fully-linear model theory), never a claim that the model predicts the objective; empirical predictive evidence is realized step ratios or predictive_rmse_loo
  - `fit_sample`: geometry debt of the NEAREST fit sample per class (linear plus the selected class): points_used, parameter_count, rank, deficit (parameter_count - rank, 0 when fully determined), condition, and a well_poised flag. A sample can pass every count threshold and still carry a positive deficit; gate model steps on deficit, not on counts
- caveats:
  - in_sample_rmse is the residual ON the fit sample: an interpolation fit drives it to ~0 no matter how wrong the model is away from the sample. Predictive claims need predictive_rmse_loo or realized step `ratio` evidence; a huge `condition` or negative realized ratios OVERRIDE a tiny in-sample residual.
  - predictive_rmse_loo is undefined when a class exactly interpolates the sample (m == p); a null there means 'no held-out evidence', not 'bad model'.
  - A usable flag reports numerical credibility only. It cannot tell you that the model is a good description of the function outside the sampled region.
- cost: no objective evaluations; recomputed at most once per decision

### `trust_region` (observation)
Kernel-owned trust-region state, including the ratio test history.
- fields:
  - `radius`: current sampling radius
  - `initial_radius`: radius at the start of the solve
  - `ratio_history`: recent values of rho = actual reduction / predicted reduction
  - `last_ratio`: rho for the most recent model step, or null if the last step was not a model step
  - `consecutive_successes`: model steps in a row with rho above the upper threshold
  - `consecutive_failures`: model steps in a row with rho below the lower threshold
  - `last_step_norm`: length of the last step, in radius units
  - `hit_boundary`: whether the last step reached the trust-region boundary
  - `thresholds`: the eta_low / eta_high / shrink / expand constants in force
- caveats:
  - rho is computed by the kernel from its own fitted model. A tool cannot supply, influence, or fake it.
- cost: no objective evaluations; recomputed at most once per decision

### `directional_evidence` (observation)
Directional slopes and curvature estimated from pairs already in the ledger.
- fields:
  - `directions`: for each examined direction: the unit vector (bounded), the step length used and the one-sided secant slope. When an opposite collinear sample exists, also central_derivative and second_difference from unequal-spacing quadratic interpolation at the current incumbent, opposite_step and collinearity_residual. The nearest opposite sample is used, not the first in history
  - `center`: the current incumbent used as the difference center (bounded vector)
  - `center_value`: the observed value at that center; not an averaged or noise-free value
  - `pairing_rule`: the geometric selection and unequal-spacing interpolation rule
  - `collinearity_tolerance`: maximum norm of the sum of opposite unit directions; 64 times floating-point epsilon, not an approximate-angle acceptance rule
  - `note`: limits of observed-value estimates; not derivative or noise certificates
  - `model_gradient_alignment`: cosine between the steepest observed secant direction and the negative fitted-model gradient
  - `best_observed_direction`: the direction with the steepest observed decrease
  - `successful_displacements`: rotation/direction evidence mechanically derived from the ledger: the raw unit displacements between successive incumbents (bounded), their step norms, `turn_cosines` between consecutive displacements (near 1: straight travel; consistently below 1: a curving path), `latest_successful_unit_direction` (always the raw latest improving direction), and `coherent_tail` — the normalized RESULTANT (explicitly not a tangent estimate) of the latest run of displacements whose consecutive turn cosines stay positive, with its `length`, the `rule` that built it, and `resultant_max_axis_alignment` (near 1: travel is axis-aligned; near 1/sqrt(n): oblique — a direction no coordinate/axis poll basis represents). A reversal ends the tail: judge from the raw sequence, not from any average across it. Read this after a complete unsuccessful poll before choosing the next strategy
- caveats:
  - These estimates reuse existing evaluations and cost nothing. A one-sided sample can report a secant slope without a two-sided estimate; a partial stencil never invents a missing evaluation. Non-finite estimates are omitted.
  - Opposite directions must be numerically collinear. Both actual distances enter the formula; it is exact for a quadratic restricted to that line, not a certified derivative for a general or noisy function. Large steps, unequal spacing and noisy observations can reduce accuracy. Changing the incumbent rebuilds every offset around the new center.
  - Floating-point rounding may conservatively remove a two-sided estimate even for an intended central stencil. The sample retains the first valid observation per off-center location, whereas the center uses the best observed incumbent value. This selection can bias estimates under noise; no averaging or uncertainty estimate is provided.
- cost: no objective evaluations; recomputed at most once per decision

### `dispersion` (observation)
Coverage and diversity of the sampled set, in radius units.
- fields:
  - `min_pairwise`: minimum pairwise distance among distinct points
  - `mean_pairwise`: mean pairwise distance
  - `fill_distance_proxy`: largest distance from a probe direction to its nearest sample, a coarse covering radius
  - `coordinate_coverage`: per-coordinate spread relative to the radius (bounded)
  - `duplicate_count`: distinct points versus ledger length
- cost: no objective evaluations; recomputed at most once per decision

### `noise_evidence` (observation)
What the history says about whether the objective is noisy. Usually: nothing.
- fields:
  - `repeat_count`: exactly repeated points found in the ledger
  - `repeat_disagreement`: largest value spread across repeats of one point, or null
  - `collinear_triples`: number of finite two-sided collinear triples around the current incumbent, using both actual distances even when spacing is unequal
  - `second_difference_scale`: median magnitude of the unequal-spacing quadratic curvature estimates over those triples; mixes curvature and observation noise and is not a noise-level estimate
  - `status`: one of 'insufficient_evidence', 'consistent_with_deterministic', 'repeats_disagree'
- caveats:
  - With evaluation caching on (objective_noise='none', or an explicit cache_evaluations=True), a re-proposed point is answered from the ledger and never re-evaluated, so replicate evidence cannot accumulate: expect 'insufficient_evidence'. With caching off (the automatic setting for 'unknown' and 'present'), re-proposing a point spends one evaluation and adds a genuine replicate; 'consistent_with_deterministic' then only means the repeats agreed.
  - Curvature triples use the best observed incumbent value and the first valid observation per off-center location. This selection can bias them under noise; they do not separate curvature from noise or estimate uncertainty.
- cost: no objective evaluations; recomputed at most once per decision

### `covariance_state` (observation)
Kernel-derived covariance/subspace estimate over the best points so far.
- fields:
  - `sample_count`: distinct valid points available to the estimator
  - `effective_sample_size`: 1 / sum of squared recombination weights
  - `shrinkage`: weight given to the identity; 1 means no shape information
  - `condition`: ratio of largest to smallest axis variance
  - `axis_scales`: per-axis standard deviations of the normalised shape (bounded)
  - `principal_axis`: the highest-variance axis (bounded)
  - `mean`: weighted recombination mean of the selected points (bounded)
  - `reliable`: false whenever the effective sample size does not exceed the dimension
- caveats:
  - Recomputed from the ledger every decision; there is no evolution path and no state carried between decisions, so this is weaker than a full CMA-ES covariance.
  - Under a 50-evaluation budget 'reliable' is normally false in dimension above about four. Treat an unreliable shape as isotropic.
  - The covariance learning horizon of CMA-ES is about n^2/mu_eff generations, so one time constant costs roughly 28 evaluations at n=2 but about 280 at n=10. At 50 evaluations there is not enough data for covariance adaptation to pay off.
- cost: no objective evaluations; recomputed at most once per decision

### `geometry_debt` (observation)
How far the nearest fit sample is from determining a model class, in model-basis terms: rank, deficit, and what one repair could gain.
- fields:
  - `model_class`: which class the debt is measured against
  - `points_used`: how many nearest points the fit would actually see
  - `parameter_count`: coefficients the class needs
  - `rank`: numerical rank of the design matrix the fit will see
  - `deficit`: independent rows still missing (parameter_count - rank, never negative). Zero deficit does not imply a usable fit; see condition and well_poised
  - `condition`: condition number of the design, or null when undefined
  - `well_poised`: deficit zero AND a usable condition number
  - `classes`: the same measurements for every admissible model class, so a decision can compare what each would still cost
- caveats:
  - A sample can satisfy every COUNT threshold and still carry a positive deficit: enough points is not the same as enough independent directions.
  - This is measured on the CURRENT ledger. It states what is missing, not where to put a point -- and it spends no evaluations to say so.
  - Rank is numerical, computed against a tolerance, so it can move by one near that tolerance without any point having changed meaningfully.
- cost: no objective evaluations; recomputed at most once per decision

### `structure` (observation)
Zero-cost structural evidence from the whole sample: is a single quadratic consistent with every value, and if so where its minimiser lies.
- fields:
  - `quadratic`: least-squares full quadratic over all distinct points once more than (n+1)(n+2)/2 exist: relative_residual and loo_relative_error against the value spread, `consistent` (residual below 1e-6), positive_definite, hessian condition and eigenvalue range, newton_distance_over_radius, predicted_minimum, newton_point (dimension <= 12)
  - `recommendation`: none — this is evidence; a `consistent` positive-definite quadratic is exactly the precondition of `newton_jump`
- caveats:
  - Consistency of the sample with a quadratic is not proof the objective is quadratic everywhere; the Newton jump is the one-evaluation test of that hypothesis.
  - Until (n+1)(n+2)/2 + 1 distinct points exist the check reports `checked: false`.
- cost: no objective evaluations; recomputed at most once per decision

## Local-model capabilities

### `model_step` (local-model)
Fit a local polynomial `model` around the incumbent and take a `step` that minimises it inside the trust region, capped by `radius_fraction`.
- output: point
- evaluation cost: exactly one objective evaluation
- non-finite values: a point whose first value is non-finite (or an objective error) can be measured once more, at one more evaluation, before the action is settled
- parameters:
  - `model`(choice, one of auto|linear|diagonal_quadratic|quadratic) — Model class to fit. 'auto' takes the richest credible class. [default 'auto']
  - `step`(choice, one of trust_region|cauchy|gradient) — How to move inside the trust region: 'trust_region' minimises the model exactly, 'cauchy' goes down the model gradient to the boundary, 'gradient' is a plain normalised descent step. [default 'trust_region']
  - `radius_fraction`(number, in [0.1, 1]) — Fraction of the current radius to use as the step-length cap. [default 1.0]
  - `ridge`(number, in [0, 0.01]) — Relative Tikhonov regularisation on the fit. Raise it when the sample is underdetermined or ill-conditioned; it biases the model toward smaller coefficients. [default 1e-08]
  - `sample`(choice, one of minimal|balanced|wide) — Which points to fit: 'minimal' uses exactly as many nearest points as the class needs (interpolation), 'balanced' adds a margin, 'wide' fits a regression over more points and is more robust to a rough function. [default 'minimal']
- example `execute_action` call (exact JSON):
  {"tool": "model_step", "parameters": {"model": "auto", "step": "trust_region", "radius_fraction": 1.0}, "purpose": "exploit", "rationale": "one short sentence saying why this move now"}
- preconditions: at least dimension+2 distinct valid points exist; the requested model class is reported usable, or 'auto' is used
- controls: model class, step geometry inside the region, step-length cap, regularisation strength, and interpolation-versus-regression sample width
- regime: dimensions: any n >= 1 (no library cap); guidance tuned on 1-50 variables; noise: designed and tuned for deterministic objectives; a limitation of these methods, not a statement about the objective being solved; budget: no inherent cap; defaults and guidance are tuned for small budgets (order 50-200 objective evaluations)
- read first: `local_model`, `geometry`, `trust_region`
- use when:
  - the local model is credible and you want the largest reduction it predicts
  - curvature evidence exists and a plain descent direction keeps overshooting
  - you are in a narrow valley where the gradient direction alone is a poor step
- success signal: the ratio rho reported by `trust_region` on the next decision is above the upper threshold. What the radius then does depends on WHERE the step landed: a high-ratio step that reached the trust-region BOUNDARY expands the radius, while a high-ratio step that stopped in the INTERIOR HOLDs it — the value improved, but a step that never tested the edge of the region gives no evidence that a larger region is safe
- failure modes:
  - a confident step from an ill-poised sample: the model interpolates the points and is still wrong between them — check `geometry.poisedness_proxy` first
  - requesting 'quadratic' when the sample is far smaller than (n+1)(n+2)/2, which yields a heavily regularised and largely invented Hessian
  - repeated low rho, which shrinks the radius toward the stopping threshold
- safeguards (kernel-enforced):
  - a non-finite or zero step falls back to a normalised descent step
  - the step length is capped at radius_fraction times the current radius
  - an unusable fit raises rather than returning a fabricated direction
- on failure: raises when no usable model exists; the call is then refused as a precondition error and spends nothing
- interacts with: this is the only tool whose outcome is scored by the trust-region ratio test. This solver's REGISTERED radius contract for a scored model step: rho above the upper threshold AND boundary contact expands (`ratio_high_boundary`); rho above the upper threshold in the interior holds (`ratio_high_interior`); rho between the thresholds holds (`ratio_acceptable`); rho below the lower threshold shrinks (`ratio_low`), except that an uncertified model holds instead (`ratio_low_uncertified_hold`) because a bad step from an untrustworthy model is evidence about the model rather than about the region. Direct-search and other non-model actions are NOT ratio-scored and follow their own registered rule — improvement expands, no improvement shrinks, with documented holds — so this tool is not the only way the radius grows. Every settled action reports `scale_progress`, this solver's registered scale state afterwards: a run of `ratio_high_interior` steps is visible there as `decisions_since_scale_change` rising while `radius_now` stays put. `last_model_step_was_interior` is a boolean ONLY when the kernel actually measured the step against the region — a model action whose first candidate spent a FRESH objective evaluation that returned a valid value with a usable model — and is null otherwise: non-model actions, decisions that evaluated nothing, cache hits (which spend and measure nothing), invalid evaluations, and steps with no usable model. Null means unmeasured, never interior. It is a report of state, not a directive: what to do about it remains the caller's choice
- determinism: deterministic given the ledger and parameters; uses no randomness
- good: `{"model": "auto", "step": "trust_region", "radius_fraction": 1.0}` — the usual credible-model step: let the kernel pick the richest class the sample supports and minimise it over the whole region
- good: `{"model": "linear", "step": "cauchy", "radius_fraction": 0.5}` — curvature evidence is thin, so take a conservative descent step and keep the sample near the incumbent
- good: `{"model": "quadratic", "ridge": 0.001, "sample": "wide"}` — many points but a rough surface: regularise and fit a regression rather than interpolating noise
- avoid: `{"model": "quadratic", "sample": "minimal"}` — immediately after a restart, when far fewer than (n+1)(n+2)/2 points exist — build geometry first
- avoid: `{"radius_fraction": 0.1}` — as a habit: it shrinks progress to a crawl and starves the ratio test of the boundary contact needed to expand the radius
- result fields: eval_id, value, source_tool, realized_step, radius_before, radius_after
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: raises when no usable model exists; the call is then refused as a precondition error and spends nothing
- provenance: `conn-scheinberg-vicente-2009`, `conn-gould-toint-2000`, `powell-2002-uobyqa`, `powell-2003-diagonal`, `powell-2004-frobenius`, `larson-menickelly-wild-2019`, `nocedal-wright-2006`
- equation: m(x_best + s) = f_best + g^T s + 1/2 s^T H s
- equation: step: minimise m over ||s|| <= radius_fraction * delta (exact eigenvalue solve)
- equation: coefficients: linear n+1, diagonal quadratic 2n+1, full quadratic (n+1)(n+2)/2
- equation: kernel ratio test: rho = (f(x_best) - f(x_best+s)) / (m(x_best) - m(x_best+s))

### `geometry_repair` (local-model)
Spend an evaluation to make the sample set support a model, by sampling where the current set carries the least information.
- output: batch, up to 2 ordered points
- evaluation cost: one evaluation per requested point; truncated to the remaining budget, and a duplicate is answered from cache and costs nothing
- non-finite values: a point whose first value is non-finite (or an objective error) can be measured once more, at one more evaluation, before the action is settled
- parameters:
  - `strategy`(choice, one of weak_direction|max_min_distance|lagrange) — How to pick the direction: 'weak_direction' fills the least-represented axis, 'max_min_distance' maximises separation from existing points, 'lagrange' maximises the new point's independent contribution to the chosen model basis. [default 'lagrange']
  - `model`(choice, one of auto|linear|diagonal_quadratic|quadratic) — Model basis the repair should serve. [default 'auto']
  - `length`(number, in [0.25, 2]) — Distance from the incumbent, in radius units. [default 1.0]
  - `count`(integer, in [1, 2]) — How many geometry points to place this decision. [default 1]
  - `sign`(choice, one of positive|negative|both) — Which side of the direction to sample. [default 'positive']
- example `execute_action` call (exact JSON):
  {"tool": "geometry_repair", "parameters": {"strategy": "lagrange", "model": "quadratic", "count": 2}, "purpose": "exploit", "rationale": "one short sentence saying why this move now"}
- preconditions: at least one valid evaluation exists
- controls: repair strategy, target model basis, distance from the incumbent, how many points to spend, and which side of the direction to take
- regime: dimensions: any n >= 1 (no library cap); guidance tuned on 1-50 variables; noise: designed and tuned for deterministic objectives; a limitation of these methods, not a statement about the objective being solved; budget: no inherent cap; defaults and guidance are tuned for small budgets (order 50-200 objective evaluations)
- read first: `geometry`, `local_model`
- use when:
  - the affine rank is below the dimension, or the poisedness proxy is near zero
  - a model step just produced a very low rho and you suspect the model, not the step
  - the sample has collapsed onto a line or a narrow cone after several shrinks
- success signal: on the next decision `local_model.fit_sample` shows a smaller deficit (and `geometry.affine_rank`/`poisedness_proxy` rise), and the model class you want becomes usable
- failure modes:
  - repairing a direction that is already well represented, which spends evaluations for nothing
  - confusing a small radius with bad geometry: after several shrinks the sample can be perfectly poised and simply small
  - repairing repeatedly instead of stepping, which stalls progress at a fixed value
- safeguards (kernel-enforced):
  - falls back to a coordinate direction when the geometry diagnostic is degenerate
  - 'both' with count 1 takes the positive side only
- on failure: a coordinate-direction point at the requested length
- interacts with: classified by the kernel as a geometry move: it holds the radius instead of shrinking it on no improvement, and it is never scored by the ratio test
- determinism: deterministic for 'weak_direction'; 'max_min_distance' and 'lagrange' search a candidate set that includes scoped random directions
- good: `{"strategy": "lagrange", "model": "quadratic", "count": 2}` — you want a quadratic model and the sample is two points short of supporting it
- good: `{"strategy": "weak_direction", "length": 1.0}` — affine rank is below the dimension: fill the missing direction
- avoid: `{"strategy": "weak_direction", "count": 2, "sign": "both"}` — when poisedness is already near 1 — there is no weak direction to fill
- result fields: eval_id, value, source_tool
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: a coordinate-direction point at the requested length
- provenance: `conn-scheinberg-vicente-2008-geometry`, `conn-scheinberg-vicente-2008-underdetermined`, `conn-scheinberg-vicente-2009`, `ragonneau-zhang-2024-interpolation-set`, `larson-menickelly-wild-2019`
- equation: weak direction: the right singular vector of the normalised displacement matrix with the smallest singular value
- equation: max_min_distance: choose the candidate maximising the distance to the nearest existing sample
- equation: lagrange: choose the candidate whose polynomial feature row has the largest component orthogonal to the span of the NEAREST FIT SAMPLE — the subset the kernel's fit will actually use; a candidate with nonzero residual provably raises that design's rank. Falls back to the whole distinct set only when the fit sample is already full-rank

## Direct-search capabilities

### `direction_step` (direct-search)
Step along a direction you choose — given explicitly or named from solver state — with a step `length` in radius units.
- output: point
- evaluation cost: exactly one objective evaluation
- non-finite values: a point whose first value is non-finite (or an objective error) can be measured once more, at one more evaluation, before the action is settled
- parameters:
  - `reference`(choice, one of custom|model_descent|last_successful_step|weak_geometry_axis|principal_axis) — Where the direction comes from: an explicit vector, the model's steepest-DESCENT direction (already pointing downhill under the model — no extra negation needed), the last step that improved the incumbent, the least-represented geometry axis, or the highest-variance covariance axis. [default 'model_descent']
  - `direction`(vector, length 1-n) — The direction. Required when reference is 'custom', and REJECTED with any other reference so the source of the direction is unambiguous. Any nonzero vector of exactly the problem dimension; the kernel normalises it, so only its orientation matters. [default None]
  - `length`(number, in [0.05, 4]) — Step length as a multiple of the CURRENT radius: the physical step is length * radius_now, so the same value means different distances at different times. The radius is shared kernel state and moves on every action — it EXPANDS after an improvement and SHRINKS after a failure — so repeating a length after a success takes a longer physical step than the one that just worked. The result's `realized_step` reports the displacement actually taken and the radius before and after. [default 1.0]
  - `sign`(choice, one of positive|negative) — Take the named direction as given ('positive') or reversed ('negative'). 'model_descent' already points downhill: sign='negative' turns it into ASCENT and is almost never what you want. [default 'positive']
- example `execute_action` call (exact JSON):
  {"tool": "direction_step", "parameters": {"reference": "last_successful_step", "length": 2.0}, "purpose": "explore", "rationale": "one short sentence saying why this move now"}
- conditional rule: `direction` is required when `reference` is 'custom', and must be omitted otherwise
- preconditions: 'custom' requires a `direction` vector of exactly the problem dimension with a nonzero norm; 'model_descent' requires a usable local model; 'last_successful_step' requires at least one improving step in the history
- controls: a full n-dimensional direction (orientation only — the kernel owns normalisation and scaling), the step length in radius units, and the sign
- regime: dimensions: any n >= 1 (no library cap); guidance tuned on 1-50 variables; noise: designed and tuned for deterministic objectives; a limitation of these methods, not a statement about the objective being solved; budget: no inherent cap; defaults and guidance are tuned for small budgets (order 50-200 objective evaluations)
- read first: `local_model`, `geometry`, `directional_evidence`
- use when:
  - you have a specific hypothesis about a promising direction
  - you want to continue along a direction that just worked, at a longer step
  - you want to probe the model gradient without committing to a full model step
- success signal: the evaluated value improves on the incumbent
- failure modes:
  - a long step along a stale direction — the surface may have curved since
  - using 'custom' as a disguised free point: this tool is for directions, and its length is always relative to the kernel-owned radius
  - repeating a length multiplier and expecting the same PHYSICAL step: an improvement EXPANDS the shared radius, so the identical parameters take a longer step next time — a frequent overshoot, and the reason 'last_successful_step' at an unchanged length can fly past the point that just worked; check `realized_step.displacement_norm` and `realized_step.radius_before`, and lower `length` to keep the distance
- safeguards (kernel-enforced):
  - the direction is normalised before scaling, so an enormous input vector cannot produce an enormous step
  - a zero or non-finite direction raises rather than silently defaulting
- on failure: raises when the named reference is unavailable; the call is then refused as a precondition error and spends nothing
- interacts with: not a model step, so it is not scored by the ratio test. It still moves the SHARED radius under the standard rule: improvement EXPANDS it, no improvement SHRINKS it. Because `length` multiplies the current radius, that update changes the PHYSICAL step of every later length-based action — the kernel reports the realized displacement, its norm, and the radius before and after in `realized_step`
- determinism: deterministic given the ledger and parameters
- good: `{"reference": "last_successful_step", "length": 2.0}` — the previous step improved and the model is not credible enough for a model step: extend the same direction
- good: `{"reference": "custom", "direction": [1.0, -1.0], "length": 0.5}` — the diagnostics suggest a valley along a diagonal that no basis direction captures
- avoid: `{"reference": "custom", "direction": [0.0, 0.0]}` — a zero direction is rejected; it is not a way to re-evaluate the incumbent
- avoid: `{"reference": "model_descent", "length": 4.0}` — a maximal step along a descent direction with no curvature evidence usually overshoots and wastes the evaluation
- avoid: `{"reference": "model_descent", "sign": "negative"}` — model_descent already points downhill; reversing it steps UPHILL under the model
- result fields: eval_id, value, source_tool, realized_step, radius_before, radius_after
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: raises when the named reference is unavailable; the call is then refused as a precondition error and spends nothing
- provenance: `kolda-lewis-torczon-2003`, `torczon-1997`, `audet-hare-2017`, `conn-scheinberg-vicente-2009`
- equation: x_new = x_best + length * delta * u / ||u||
- equation: the kernel normalises u; the agent never controls the raw magnitude

### `poll_set` (direct-search)
Evaluate `count` poll directions drawn from a chosen `basis` — the classical direct-search move.
- output: batch, up to 3 ordered points
- evaluation cost: one evaluation per direction, up to `count`; truncated to the remaining budget
- non-finite values: a point whose first value is non-finite (or an objective error) can be measured once more, at one more evaluation, before the action is settled
- parameters:
  - `basis`(choice, one of coordinate|maximal_positive|minimal_positive|orthogonal_random|model_aligned) — Direction family: 'coordinate' polls axes, 'maximal_positive' uses both signs of every axis, 'minimal_positive' is the n+1 simplex basis, 'orthogonal_random' is a scoped random orthonormal frame, 'model_aligned' orders the model Hessian eigenvectors from least to most curvature. [default 'maximal_positive']
  - `count`(integer, in [1, 3]) — How many directions from that basis to evaluate this decision. [default 2]
  - `length`(number, in [0.1, 2]) — Poll step length as a multiple of the current radius. [default 1.0]
  - `start_index`(integer, in [0, inf]) — Rotate the basis so polling does not always start on axis 0; the kernel takes it modulo the basis size. [default 0]
- example `execute_action` call (exact JSON):
  {"tool": "poll_set", "parameters": {"basis": "maximal_positive", "count": 3, "length": 1.0}, "purpose": "explore", "rationale": "one short sentence saying why this move now"}
- preconditions: at least one valid evaluation exists
- controls: poll basis and therefore the geometry of the move, how many directions to spend, the poll radius, and where in the basis to start
- regime: dimensions: any n >= 1 (no library cap); guidance tuned on 1-50 variables; noise: designed and tuned for deterministic objectives; a limitation of these methods, not a statement about the objective being solved; budget: no inherent cap; defaults and guidance are tuned for small budgets (order 50-200 objective evaluations)
- read first: `geometry`, `progress`, `local_model`
- use when:
  - models are not credible and you want a guarantee rather than an extrapolation
  - the trajectory is stagnant and you want to establish whether the incumbent is locally a minimum
  - you want cheap, structured coverage of several directions in one decision
- success signal: at least one polled direction improves the incumbent (this invalidates the sweep — the center moved); otherwise `no_descent_evidence: true` states only that NONE of the evaluated basis directions descends at the polled length — basis- and scale-specific evidence, not generic stationarity: an improving direction may lie between the basis vectors (see `directional_evidence.successful_displacements`) or at another scale. The kernel shrinks the radius, the classical refinement
- failure modes:
  - treating a PARTIAL poll as convergence evidence: with count <= 3 a 2n maximal basis cannot complete in one call above dimension 1 — keep repeating the same basis and length until `directions_remaining` is 0 and read `no_descent_evidence`
  - changing basis or length mid-sweep, or interleaving another action: the sweep is invalidated and the evaluations spent on it no longer add up to spanning evidence
  - polling at a length far below the scale on which the function varies
- safeguards (kernel-enforced):
  - a degenerate model falls back to the maximal positive basis for 'model_aligned' (the realized basis is reported as `basis_realized`)
  - count is clipped to the number of directions the basis actually has
  - the KERNEL owns the sweep: a partial unsuccessful poll freezes the center, radius, and basis as an active sweep (visible in the `trust_region` diagnostic) and HOLDS the radius; repeating the same basis and length continues the sweep — the kernel supplies the remaining directions automatically
  - the result's kernel-computed `poll_sweep` block is the recorded truth: `covered_indices` (valid values only), `directions_remaining`, `full_basis_evaluated`, `complete_unsuccessful_poll`, `positive_spanning_evaluated` (geometry), and `no_descent_evidence` (complete AND unsuccessful AND positively spanning); a complete unsuccessful poll additionally carries `evidence_scope` (what exactly was shown: these basis directions, this finite length — nothing else) and `post_no_descent_options` (ways forward, listed without the kernel choosing one)
- on failure: a single coordinate poll at the requested length
- interacts with: not scored by the ratio test. Radius semantics: partial unsuccessful poll of an active sweep -> radius HELD (`poll_sweep_incomplete_hold`); COMPLETE unsuccessful sweep of a kernel-VERIFIED positive-spanning basis -> radius shrinks (`poll_complete_no_descent`, the classical direct-search refinement); a complete unsuccessful NON-spanning basis (e.g. coordinate) -> radius HELD (`poll_nonspanning_hold`) because nothing was proven about untried directions; a sweep whose remaining directions all returned invalid values ends blocked (`blocked_by_invalid` with `invalid_indices`) with an audited hold — change the length or strategy, the kernel will not re-evaluate known-invalid directions; any improvement -> standard improvement handling and the sweep ends
- determinism: deterministic for every basis except 'orthogonal_random', which draws one scoped unit vector and derives the whole frame from it
- good: `{"basis": "maximal_positive", "count": 3, "length": 1.0}` — stagnation with an untrustworthy model: start a positive-basis sweep (in 2D this covers 3 of 4 directions; repeat the call to finish the sweep and obtain no_descent_evidence)
- good: `{"basis": "model_aligned", "count": 2, "length": 1.5}` — a valley is suspected: poll the two lowest-curvature model axes further out
- avoid: `{"basis": "coordinate", "count": 1, "length": 0.1}` — a single tiny axis step gathers almost no information and still costs a full evaluation
- result fields: eval_id, value, source_tool
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: a single coordinate poll at the requested length
- provenance: `torczon-1997`, `audet-dennis-2003-gps`, `audet-dennis-2006-mads`, `abramson-2009-orthomads`, `kolda-lewis-torczon-2003`, `davis-1954`, `audet-2011-positive-basis`, `coope-price-2002`, `regis-2016`
- equation: maximal positive basis {+e_1..+e_n, -e_1..-e_n}: 2n directions
- equation: minimal positive basis {e_1..e_n, -sum e_i / ||.||}: n+1 directions
- equation: orthogonal basis via the Householder reflection I - 2 q q^T for a unit q
- equation: a positive spanning set guarantees a descent direction exists in the set unless the incumbent is stationary

## Stochastic zeroth-order / evolution-strategy capabilities

### `stochastic_probe` (stochastic-zo-es)
Sample one to three random points around the incumbent from a distribution and shape you choose.
- output: batch, up to 3 ordered points
- evaluation cost: one evaluation per drawn point, truncated to the remaining budget
- non-finite values: a point whose first value is non-finite (or an objective error) can be measured once more, at one more evaluation, before the action is settled
- parameters:
  - `distribution`(choice, one of gaussian|uniform_sphere|uniform_ball) — Sampling law: 'gaussian' concentrates near the incumbent with unbounded tails, 'uniform_sphere' puts every point at exactly the chosen radius, 'uniform_ball' fills the interior. [default 'gaussian']
  - `scale`(number, in [0.05, 5]) — Sampling scale as a multiple of the current radius. [default 1.0]
  - `count`(integer, in [1, 3]) — How many points to draw this decision. [default 1]
  - `anisotropy`(choice, one of isotropic|model_scaled|covariance) — Shape of the draw: 'isotropic' is a plain sphere, 'model_scaled' stretches along low-curvature model axes, 'covariance' uses the kernel's shrunk covariance estimate. The latter two silently reduce to isotropic when the supporting evidence is not credible. [default 'isotropic']
  - `subspace`(choice, one of full|principal_2|model_low_curvature) — Restrict the draw to a low-dimensional subspace: 'full' uses all coordinates, 'principal_2' uses the two highest-variance covariance axes, 'model_low_curvature' uses the two flattest model directions. Each supplies its own frame, and falls back to 'full' when the evidence for that frame is missing. Has no effect below dimension 3. [default 'full']
- example `execute_action` call (exact JSON):
  {"tool": "stochastic_probe", "parameters": {"distribution": "uniform_sphere", "count": 2, "scale": 1.0}, "purpose": "explore", "rationale": "one short sentence saying why this move now"}
- preconditions: at least one valid evaluation exists
- controls: sampling law, scale, how many draws to spend, the covariance shape used to stretch the draw, and an optional low-dimensional subspace restriction
- regime: dimensions: any n (no cap), but the estimator degrades quickly with dimension; noise: designed and tuned for deterministic objectives; a limitation of these methods, not a statement about the objective being solved; budget: small budgets; at 50 evaluations spend these sparingly
- read first: `progress`, `dispersion`, `covariance_state`
- use when:
  - structured moves have stalled and you want an unbiased look around the incumbent
  - you suspect the local model is trapped in a feature the sample cannot see
  - you want to add spread to a sample that has collapsed, without a full restart
- success signal: a drawn point improves the incumbent, or clearly bounds a direction
- failure modes:
  - using random draws as a substitute for a model: in the 50-evaluation regime the measured cost of replacing model steps with random probes is severe
  - trusting an anisotropic shape that the data cannot support — check `covariance_state.reliable` first
  - large scales that leave the region where the diagnostics were computed
- safeguards (kernel-enforced):
  - anisotropic shapes fall back to isotropic when the covariance estimate reports itself unreliable or the model has no usable curvature
  - a subspace restriction falls back to the full space when the frame it is defined in has no supporting evidence; the annotations record which applied
  - the scale is clipped to the schema bounds and the step-norm guard still applies
- on failure: an isotropic gaussian draw at the requested scale
- interacts with: not scored by the ratio test; an unsuccessful draw shrinks the radius under the standard rule
- determinism: stochastic, but reproducible: the draw is a pure function of the scoped child generator, which is derived from the run seed and the decision index
- good: `{"distribution": "uniform_sphere", "count": 2, "scale": 1.0}` — stagnant with a credible-but-unhelpful model: two points at exactly the radius sample the sphere without wasting draws on the interior
- good: `{"anisotropy": "covariance", "count": 3, "scale": 0.75}` — the covariance estimate reports itself reliable and the valley is clearly anisotropic
- avoid: `{"distribution": "gaussian", "count": 3, "scale": 5.0}` — three maximal-scale draws is a third of a 50-evaluation budget spent on noise
- avoid: `{"anisotropy": "covariance"}` — when `covariance_state.reliable` is false — the shape is mostly the identity and the choice buys nothing
- result fields: eval_id, value, source_tool
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: an isotropic gaussian draw at the requested scale
- provenance: `nesterov-spokoiny-2017`, `berahas-2022-gradient-approximations`, `ghadimi-lan-2013`, `flaxman-2005`, `duchi-2015`, `salimans-2017`, `maggiar-2018`
- equation: gaussian: x_new = x_best + scale * delta * u, u ~ N(0, S)
- equation: uniform_sphere: u drawn uniformly on the unit sphere, then scaled
- equation: smoothed objective F(x) = E_u[f(x + sigma u)] with grad F(x) = (1/sigma) E_u[f(x + sigma u) u]
- equation: the smoothing estimator's variance carries an explicit (n+2)(n+4) dimension factor, which is why it is weak evidence in high dimension at small sample counts

### `es_sample` (stochastic-zo-es)
Draw offspring from a weighted-recombination distribution over the best points seen so far — the rank-mu ingredient of CMA-ES, without an evolution path.
- output: batch, up to 3 ordered points
- evaluation cost: one evaluation per offspring, truncated to the remaining budget
- non-finite values: a point whose first value is non-finite (or an objective error) can be measured once more, at one more evaluation, before the action is settled
- parameters:
  - `count`(integer, in [1, 3]) — Number of offspring to evaluate this decision. [default 2]
  - `sigma`(number, in [0.25, 4]) — Step-size multiplier applied to the current radius. [default 1.0]
  - `mean`(choice, one of incumbent|weighted_recombination) — Distribution centre: the incumbent, or the weighted recombination mean of the best points. [default 'weighted_recombination']
  - `covariance`(choice, one of estimated|diagonal|identity) — Shape: the full shrunk estimate, its diagonal only (the separable variant, which needs far less data), or the identity. [default 'diagonal']
- example `execute_action` call (exact JSON):
  {"tool": "es_sample", "parameters": {"count": 2, "covariance": "diagonal", "sigma": 1.0}, "purpose": "explore", "rationale": "one short sentence saying why this move now"}
- preconditions: at least dimension+2 distinct valid points exist; read `covariance_state` and check `reliable` before relying on the shape
- controls: population size for this decision, step-size multiplier, the distribution centre, and how much covariance structure to trust
- regime: dimensions: any n (no cap), but the shape estimate is only credible in low dimension; noise: designed and tuned for deterministic objectives; a limitation of these methods, not a statement about the objective being solved; budget: honestly out of regime below roughly 100 evaluations per dimension
- read first: `covariance_state`, `history_digest`, `progress`
- use when:
  - the sample has clear anisotropic structure and enough points to estimate it
  - you want a population-style move whose centre is the weighted best, not the single incumbent
- success signal: an offspring improves the incumbent and the shape condition rises
- failure modes:
  - the headline risk: covariance adaptation needs about n^2/mu_eff generations to take effect. One time constant costs roughly 28 evaluations at n=2 and about 280 at n=10, so under a 50-evaluation budget this tool usually spends evaluations on a shape it never gets to exploit
  - using 'estimated' in dimension above about four with a handful of points, which fits noise rather than structure
  - treating this as a restart mechanism: it samples around the current best set and does not escape a basin
- safeguards (kernel-enforced):
  - the covariance is recomputed from the immutable ledger each decision and shrunk toward the identity by an amount driven by the effective sample size
  - 'estimated' degrades to 'diagonal' when the estimate reports itself unreliable
- on failure: an isotropic draw centred on the incumbent
- interacts with: not scored by the ratio test; the covariance estimate is kernel-owned and derived from the ledger, so this tool cannot steer persistent state
- determinism: stochastic; reproducible from the scoped child generator
- good: `{"count": 2, "covariance": "diagonal", "sigma": 1.0}` — low dimension, a dozen or more points, and a visibly axis-aligned valley
- avoid: `{"count": 3, "covariance": "estimated", "sigma": 4.0}` — the expensive way to discover that fifty evaluations is not a CMA-ES budget
- result fields: eval_id, value, source_tool
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: an isotropic draw centred on the incumbent
- provenance: `hansen-ostermeier-2001`, `hansen-2016-tutorial`, `wierstra-2014-nes`, `ollivier-2017-igo`, `ros-hansen-2008-sepcma`, `jastrebski-arnold-2006`, `auger-hansen-2005-ipop`, `nomura-2021-warm-starting-cmaes`, `hansen-2010-bbob-comparison`
- equation: recombination weights w_i proportional to ln(mu + 1/2) - ln i, normalised
- equation: mean m = sum_i w_i x_(i), over the best mu distinct points
- equation: rank-mu shape C = sum_i w_i (x_(i) - m)(x_(i) - m)^T, then shrunk toward the identity by a factor driven by the effective sample size
- equation: offspring x = m + sigma * delta * B diag(d) z, z ~ N(0, I)
- equation: effective sample size mu_eff = 1 / sum_i w_i^2

### `directional_probe` (stochastic-zo-es)
Spend one or two evaluations on an explicit finite-difference stencil along a chosen direction, to measure slope or curvature directly.
- output: batch, up to 2 ordered points
- evaluation cost: exactly one evaluation for 'forward' and exactly two for 'central'; if only one evaluation remains, a central stencil is truncated to its forward half
- non-finite values: a point whose first value is non-finite (or an objective error) can be measured once more, at one more evaluation, before the action is settled
- parameters:
  - `stencil`(choice, one of forward|central) — 'forward' costs one evaluation and reuses the incumbent; 'central' costs two and is an order more accurate. [default 'forward']
  - `reference`(choice, one of model_descent|coordinate|custom|principal_axis) — Where the probe direction comes from. 'model_descent' is the model's steepest-descent direction (a forward stencil then probes the downhill side; a central stencil measures both sides). [default 'model_descent']
  - `direction`(vector, length 1-n) — The probe direction. Required when reference is 'custom', and REJECTED with any other reference so the source of the direction is unambiguous; a vector of exactly the problem dimension. [default None]
  - `index`(integer, in [0, inf]) — Which coordinate to probe when reference is 'coordinate'; the kernel takes it modulo the problem dimension. [default 0]
  - `h`(number, in [0.05, 1]) — Stencil half-width as a fraction of the current radius. [default 0.5]
- example `execute_action` call (exact JSON):
  {"tool": "directional_probe", "parameters": {"stencil": "central", "reference": "model_descent", "h": 0.5}, "purpose": "explore", "rationale": "one short sentence saying why this move now"}
- conditional rule: `direction` is required when `reference` is 'custom', and must be omitted otherwise
- preconditions: 'custom' requires a direction vector of the problem dimension; 'model_descent' requires a usable local model
- controls: stencil order and therefore the exact evaluation cost, the probe direction, and the stencil width
- regime: dimensions: any n >= 1 (no library cap); guidance tuned on 1-50 variables; noise: designed and tuned for deterministic objectives; a limitation of these methods, not a statement about the objective being solved; budget: no inherent cap; defaults and guidance are tuned for small budgets (order 50-200 objective evaluations)
- read first: `local_model`, `directional_evidence`, `noise_evidence`
- use when:
  - you want curvature along one specific direction without paying for a full quadratic model
  - the model and the observed behaviour disagree along a direction and you want an independent measurement
  - you are deciding between two candidate directions and want their slopes
- success signal: evaluated probe points become historical evidence. A finite secant slope can be read with `directional_evidence`; a two-sided estimate exists only if completed samples still bracket the CURRENT incumbent on one line. A moved incumbent, budget-truncated stencil or floating-point collinearity loss can leave the two-sided estimate unavailable
- failure modes:
  - a stencil width far below the scale on which the function varies, which measures floating-point noise instead of slope
  - paying two evaluations for a central stencil when the extra accuracy will not change the next decision
  - probing a direction the local model already describes well
- safeguards (kernel-enforced):
  - the incumbent side of a forward stencil is never re-evaluated: it is already in the ledger, so a re-proposal would be answered from cache
  - h is clipped to the schema bounds
- on failure: a forward stencil along the first coordinate
- interacts with: the probe points enter the ledger and therefore the interpolation sample, so a well-placed stencil doubles as geometry improvement
- determinism: deterministic given the ledger and parameters
- good: `{"stencil": "central", "reference": "model_descent", "h": 0.5}` — the model keeps predicting reductions that do not materialise: measure the actual curvature along the step direction
- avoid: `{"stencil": "central", "h": 0.05}` — two evaluations spent on the narrowest stencil, which is the most cancellation-prone and the least informative
- result fields: eval_id, value, source_tool
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: a forward stencil along the first coordinate
- provenance: `nocedal-wright-2006`, `gill-1983-forward-difference`, `more-wild-2012-derivatives`, `more-wild-2011-noise`, `berahas-2022-gradient-approximations`, `shi-2022-fd-interval`, `kelley-1999`
- equation: forward: (f(x + h u) - f(x)) / h, one new evaluation, error of order h
- equation: central: (f(x + h u) - f(x - h u)) / 2h, two new evaluations, error of order h^2
- equation: second difference: (f(x + h u) - 2 f(x) + f(x - h u)) / h^2
- equation: under noise level eps the balanced steps are h ~ (eps/mu)^(1/2) for forward and h ~ (3 eps/mu)^(1/3) for central, giving errors of order eps^(1/2) and eps^(2/3) respectively

## Experimental-design capabilities

### `design_batch` (experimental-design)
Place `count` points from a space-filling `design` over a `region` you choose.
- output: batch, up to 3 ordered points
- evaluation cost: one evaluation per design point, truncated to the remaining budget
- non-finite values: a point whose first value is non-finite (or an objective error) can be measured once more, at one more evaluation, before the action is settled
- parameters:
  - `design`(choice, one of lhs|maximin_lhs|halton) — 'lhs' is a plain Latin hypercube, 'maximin_lhs' picks the best of several hypercubes by minimum pairwise distance, 'halton' is the deterministic low-discrepancy sequence. [default 'maximin_lhs']
  - `count`(integer, in [1, 3]) — How many design points to evaluate this decision. [default 3]
  - `scale`(number, in [0.5, 4]) — Half-width of the design region, in radius units. [default 1.0]
  - `region`(choice, one of incumbent_box|history_box) — Where to place the design: a box around the incumbent scaled by the radius, or the bounding box of the points evaluated so far. [default 'incumbent_box']
- example `execute_action` call (exact JSON):
  {"tool": "design_batch", "parameters": {"design": "maximin_lhs", "count": 3, "scale": 1.0}, "purpose": "geometry", "rationale": "one short sentence saying why this move now"}
- preconditions: at least one valid evaluation exists
- controls: design family, how many points to spend, the size of the region, and whether the region follows the incumbent or the whole sampled history
- regime: dimensions: most useful at low dimension; coverage degrades sharply as n grows; noise: designed and tuned for deterministic objectives; a limitation of these methods, not a statement about the objective being solved; budget: small budgets; at 50 evaluations, spend at most a few points here
- read first: `dispersion`, `history_digest`, `geometry`
- use when:
  - the opening of a solve, to build a sample the model classes can actually use
  - after a restart, when the local sample no longer describes the new region
  - when the dispersion diagnostic shows the sample collapsed into a small cluster
- success signal: `dispersion.fill_distance_proxy` falls and the model classes you want become supported on the next decision
- failure modes:
  - treating three points as a global search: the covering bound above says even 200 points cannot cover a 50-dimensional cube to any useful resolution
  - assuming a maximin design projects well onto the few coordinates that actually matter — it frequently does not
  - designing over 'history_box' late in a solve, which scatters evaluations back across territory already known to be worse
  - spending a design batch when a poll set or geometry repair would buy the same model support with better-placed points
- safeguards (kernel-enforced):
  - the region is always centred so that the step-norm guard can be satisfied
  - Sobol sequences are deliberately not offered: a correct implementation needs tabulated direction numbers from an optional dependency, and an action space that changes with the installed packages is not reproducible
- on failure: a single Latin hypercube point in the incumbent box
- interacts with: not scored by the ratio test; design points enter the ledger and therefore the interpolation sample, so a design directly changes what models become usable
- determinism: 'halton' is deterministic given the decision index; the Latin hypercube designs are reproducible from the scoped child generator
- good: `{"design": "maximin_lhs", "count": 3, "scale": 1.0}` — the opening: three well-separated points inside the trust region make a linear model usable in low dimension
- avoid: `{"design": "lhs", "count": 3, "scale": 4.0, "region": "history_box"}` — late in a converged solve this throws three evaluations far from the incumbent for no modelling benefit
- result fields: eval_id, value, source_tool
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: a single Latin hypercube point in the incumbent box
- provenance: `mckay-1979-lhs`, `morris-mitchell-1995`, `johnson-1990-maximin`, `halton-1960`, `sacks-1989`, `pronzato-2017`, `joseph-2015-maxpro`
- equation: Latin hypercube: one sample per stratum per axis, axes permuted independently
- equation: maximin criterion: maximise the minimum pairwise distance over candidate designs
- equation: Halton: the radical-inverse sequence in successive prime bases
- equation: covering-radius lower bound: no n points can cover a region better than R*_n = (vol(X) / (n V_d))^(1/d), where V_d is the unit-ball volume. In the unit cube at n=200 this is 0.040 at d=2 but 1.62 at d=50 — larger than the cube's own side. Space filling is not merely hard in high dimension, it is impossible at this budget

## Escape hatches

### `scale_restart` (escape-hatch)
Deliberate, recorded escape from a collapsed search scale: evaluate one point at a chosen multiple of a chosen reference scale (initial radius, current radius, or history spread) and reset the kernel radius to the distance actually stepped.
- output: point
- evaluation cost: exactly one objective evaluation
- non-finite values: a point whose first value is non-finite (or an objective error) can be measured once more, at one more evaluation, before the action is settled
- parameters:
  - `reference`(choice, one of initial_radius|current_radius|history_spread) — The scale the factor multiplies: 'current_radius' (a relative escape — useless when the radius has collapsed many orders of magnitude), 'initial_radius' (collapse-depth independent), or 'history_spread' (largest incumbent-to-sample distance; falls back to the initial radius when no other point exists). [default 'initial_radius']
  - `factor`(number, in [0.05, 50]) — Multiple of the chosen reference scale. Typical escapes: 0.5-2 of the initial radius, or 2-50 of a collapsed current radius. The executed step distance becomes the new radius, always clipped by the kernel's own caps. [default 1.0]
- example `execute_action` call (exact JSON):
  {"tool": "scale_restart", "parameters": {"reference": "initial_radius", "factor": 1.0}, "purpose": "explore", "rationale": "one short sentence saying why this move now"}
- controls: which reference scale to escape relative to, and one bounded scalar factor
- regime: dimensions: any n >= 1 (no library cap); guidance tuned on 1-50 variables; noise: designed and tuned for deterministic objectives; a limitation of these methods, not a statement about the objective being solved; budget: no inherent cap; defaults and guidance are tuned for small budgets (order 50-200 objective evaluations)
- read first: `trust_region`, `progress`, `history_digest`
- use when:
  - the radius has collapsed through repeated failures and every relative-scale action now proposes points indistinguishable from the incumbent
  - diagnostics say the incumbent basin is exhausted at the current resolution and you choose to pay one evaluation for a fresh scale
- success signal: the restart point lands in a better basin (improvement), or subsequent larger-scale actions start improving again
- failure modes:
  - restarting when the current basin still had descent at the current scale — check an incomplete poll sweep first
  - chaining restarts without evaluating anything between them: each costs an evaluation and resets the scale again
- safeguards (kernel-enforced):
  - factor is clipped into its documented bounds; the resulting radius is clipped into [rhoend, the kernel radius cap], so a restart can never blow up the scale beyond what any other action could reach
  - the restart spends a real evaluation and is recorded like every action — there is no free state mutation
- on failure: raises never; the point is validated like any other proposal
- interacts with: the kernel radius reset (reason 'scale_restart') is applied by the radius policy, not by this tool; an active poll sweep is invalidated like any other non-poll decision
- determinism: reproducible from the scoped per-decision generator
- good: `{"reference": "initial_radius", "factor": 1.0}` — search_scale has decayed to ~1e-4 of its initial value with no improvement for many actions: one evaluation buys back the original scale regardless of how deep the collapse went
- avoid: `{"reference": "current_radius", "factor": 2.0}` — doubling an already-collapsed radius changes almost nothing; escape relative to the initial radius or the history spread instead
- result fields: eval_id, value, source_tool, realized_step, radius_before, radius_after
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: raises never; the point is validated like any other proposal
- provenance: `auger-hansen-2005-ipop`, `audet-hare-2017`
- equation: x_new = x_best + factor * S * u, with u uniform on the unit sphere from the scoped generator and S the chosen reference scale: the current radius, the INITIAL radius (escape depth-independent of any collapse), or the largest distance from the incumbent to a sampled point (history spread)
- equation: after evaluation the kernel radius becomes clip(||x_new - x_best||, rhoend, radius cap) — reason 'scale_restart'; the kernel's configured caps are always authoritative

## hypothesis-test

### `explicit_points` (hypothesis-test)
Evaluate one to three points you name explicitly, in the order given: the test of a hypothesis about where the objective is low that no campaign expresses (the minimiser of a model you fitted to the sample, a point implied by a structure you inferred).
- output: batch, up to 3 ordered points
- evaluation cost: one objective evaluation per point, at most three
- non-finite values: a point whose first value is non-finite (or an objective error) can be measured once more, at one more evaluation, before the action is settled
- parameters:
  - `point`(vector, length 1-n) — The first point, of exactly the problem dimension. [required]
  - `point_2`(vector, length 1-n) — An optional second point, evaluated after the first. [default None]
  - `point_3`(vector, length 1-n) — An optional third point, evaluated after the second. [default None]
- example `execute_action` call (exact JSON):
  {"tool": "explicit_points", "parameters": {"point": [1.0, 2.0], "point_2": [0.98, 1.97]}, "purpose": "explore", "rationale": "one short sentence saying why this move now"}
- preconditions: every point has exactly the problem dimension
- controls: the points themselves: the hypothesis is yours, the evaluation is the test
- regime: dimensions: any n >= 1 (no library cap); guidance tuned on 1-50 variables; noise: designed and tuned for deterministic objectives; a limitation of these methods, not a statement about the objective being solved; budget: no inherent cap; defaults and guidance are tuned for small budgets (order 50-200 objective evaluations)
- use when:
  - verifying the minimiser of a model you fitted to the evaluated sample
  - testing a point implied by inferred structure: a symmetry, a separable coordinate, a scale, a point where a fitted residual vanishes
- success signal: the evaluated value improves on the incumbent and agrees with the prediction behind it
- failure modes:
  - guessing coordinates without evidence spends evaluations that a campaign would have used to learn the local model
  - a point from a model fitted far from where it is evaluated is an extrapolation
- safeguards (kernel-enforced):
  - the step-norm guard still applies; this is not an unbounded jump
  - the kernel radius is held whatever the outcome: a hypothesis test says nothing about the trust region's scale
- on failure: rejected like any other tool when a point is invalid; nothing is spent
- interacts with: the radius is held; the trust region keeps its scale and resumes from the incumbent
- determinism: deterministic
- good: `{"point": [1.0, 2.0], "point_2": [0.98, 1.97]}` — the stationary point of a polynomial fitted to every observation, and the same fit's second minimiser
- avoid: `{"point": [0.0, 0.0]}` — a guess with no evidence behind it, while the trust region is still making progress
- result fields: eval_id, value, source_tool
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: rejected like any other tool when a point is invalid; nothing is spent
- equation: x_new = point, point_2, point_3 as given, subject only to the kernel step-norm guard

## Kernel method campaigns

### `run_trust_region` (campaign)
Run up to `max_evaluations` iterations of the kernel's model-based trust-region method (minimum-Frobenius-norm quadratic models, ratio test, geometry repair, two-radius resolution control) and report every step. The run's initial radius is 1.0 (SciPy COBYQA's default); the resolution reduces by tenths down to rhoend. A fresh non-finite value is measured once more before the region concludes anything from it.
- output: campaign (a bounded sequence of kernel-chosen evaluations, reported step by step)
- evaluation cost: one evaluation per reported step, at most max_evaluations
- parameters:
  - `max_evaluations`(integer, in [1, 1000]) — Objective evaluations this campaign may spend (also capped by the run's campaign_max_evals and the remaining budget). [default 20]
  - `continuation`(choice, one of auto|resume|reset) — 'resume' continues the family's saved radius, resolution, curvature and interpolation set; 'reset' starts from the current kernel radius with no carried curvature; 'auto' resumes when saved state exists. [default 'auto']
  - `radius_factor`(number, in [0.05, 20]) — Initial trust-region radius as a multiple of the current kernel radius (reset only). [default 1.0]
  - `radius_reference`(choice, one of current_radius|initial_radius|history_spread) — What radius_factor multiplies on reset: the current kernel radius, the run's initial radius (collapse-independent), or the spread of the sample around the incumbent. [default 'current_radius']
  - `npt`(choice, one of auto|minimal|standard|full) — Interpolation-set size: 'minimal' n+2, 'standard' 2n+1, 'full' (n+1)(n+2)/2; 'auto' is standard (2n+1) in every dimension. [default 'auto']
  - `stall_limit`(integer, in [1, 200]) — Stop after this many consecutive non-improving model steps (default 2n+1). [default None]
  - `resolution_floor`(number, in [0, inf]) — Lowest resolution rho this campaign may reach (absolute; 0 means the run's rhoend). [default 0.0]
- example `run_trust_region` call (exact JSON):
  {"max_evaluations": 20, "continuation": "auto"}
- preconditions: at least one valid evaluation exists
- controls: campaign length, resume-or-reset, initial radius, interpolation-set size, stall limit, resolution floor
- regime: dimensions: any n >= 1; the trust-region campaign is the workhorse for 1-50 variables; noise: designed and tuned for deterministic objectives; a limitation of these methods, not a statement about the objective being solved; budget: any; each campaign is capped by max_evaluations and the run's campaign_max_evals
- read first: `situation`, `structure`
- use when:
  - the default engine for a smooth objective: run it in slices and check the situation between slices
  - resuming after a jump, restart or line search moved the incumbent
- success signal: the report's f_best_after is below f_best_before with ratios near 1 and delta growing; the report's `phase` (building, progressing, resolving, stalled) names what the slice spent its evaluations on
- failure modes:
  - negative ratios in a slice whose report says phase 'building' (build and geometry steps outnumber model steps) or before the first rho reduction are not evidence against the method: the set is still being established and the campaign reduces its own resolution; resume it
  - ratios stay negative after several rho reductions with no gain: the objective is not smooth at this scale or the model is fooled by the geometry — read `structure`, try a line search along the valley axis, or reset the region at the initial radius
  - stop_reason 'resolution_floor' with budget left: the local minimum at this resolution is found; only a reset at a larger radius or a jump elsewhere can help. This ends the campaign, not the task: the budget stays available and the strategist chooses what runs next, or finalizes
  - stop_reason 'radius_floor' (any campaign): the kernel search scale itself reached rhoend, so no step was evaluated at that scale; the task continues, and a campaign started at the floor takes the initial radius as its scale reference unless given one explicitly
  - stop_reason 'geometry_exhausted': every repair candidate at this scale is already evaluated; run a campaign that adds information (a line search, a poll sweep, or a reset at a different radius) before resuming
  - a sampled value many orders above the rest (get_situation reports it under value_landscape) names a steep wall inside the region: the campaign contains it on its own — placements the model predicts to be extreme are pulled closer (summary guarded_placements) and the extreme values leave the interpolation set first (summary extreme_evictions) — so resume the region rather than abandoning it for a direct search across the wall
  - invalid_evaluations in a slice's summary count objective calls that returned a non-finite value, re-measurements included (nonfinite_retries of them); they spend budget and accumulate toward the run's invalid-evaluation limit, so a slice that keeps producing invalid values that re-measurement confirms at one scale is evidence to resume at a smaller radius, not to re-run the same slice
- safeguards (kernel-enforced):
  - the campaign stops at the resolution floor, at the stall limit, at the evaluation cap, or when the budget ends
  - geometry steps replace the worst-poised point instead of stepping on a degenerate model
  - extreme values are contained automatically: a geometry placement the model predicts to be astronomically worse than the set is moved closer along the same direction (summary guarded_placements), a set value a million times the set's median deviation is evicted first (summary extreme_evictions), and the curvature carried between steps ignores fits over such values — the region can ride a flat valley beside a steep wall without the wall erasing the model
  - a repair whose every candidate point is already evaluated stops the campaign with stop_reason 'geometry_exhausted' instead of re-proposing cached points; resume after any other campaign has added information
  - a non-finite value or objective error can belong to the call rather than to the point: the region measures a fresh one once more as the same step (step label 'retry', summary nonfinite_retries) and changes nothing -- radius, counters, set, curvature -- until that measurement answers, while the run's own re-measurements have not shown failures to be persistent more often than transient (on a deterministic domain edge that costs one evaluation per run)
  - a failure that persists marks a region the objective cannot be sampled in: placements and steps stay within a quarter of the distance to the nearest such point (floored at the resolution floor), a point a re-measurement returned finite does not count, and the summary counts every invalid value as invalid_evaluations
- on failure: a campaign that cannot start returns a precondition error and spends nothing
- interacts with: writes the trust_region entry of the method book (delta, rho, carried curvature, interpolation set) for a later resume; the kernel radius follows delta
- determinism: deterministic given the ledger, the method book, the parameters and the run seed
- good: `{"max_evaluations": 20, "continuation": "auto"}` — the standard slice: twenty iterations, then reassess
- good: `{"max_evaluations": 10, "continuation": "reset", "radius_factor": 1.0, "radius_reference": "initial_radius"}` — after a stall at a tiny scale: rebuild the region at the run's initial radius
- avoid: `{"max_evaluations": 2}` — two-step slices spend a model call per evaluation for no strategic gain
- result fields: campaign_id, evaluations, f_best_before, f_best_after, steps, stop_reason, continuation
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: a campaign that cannot start returns a precondition error and spends nothing
- provenance: `powell-2004-frobenius`, `powell-2009-bobyqa`, `conn-scheinberg-vicente-2009`, `conn-gould-toint-2000`
- equation: model: minimise ||H - H_prev||_F subject to interpolating the current set
- equation: step: minimise the model over ||s|| <= delta; ratio rho = actual / predicted
- equation: delta: 0.5||s|| if rho < 0.1; max(0.5 delta, ||s||) if rho < 0.7; max(delta, 2||s||) otherwise
- equation: resolution: when the step is shorter than rho/2 and the geometry is fine, rho -> rho/10
- equation: point to drop: largest |Lagrange value| x max(1, (distance / max(0.1 delta, rho))^2)^3 (NEWUOA)

### `run_line_search` (campaign)
Bracketing plus safeguarded parabolic search along one direction: the model's valley axis, its descent direction, the last successful displacement, a coordinate, or a custom vector.
- output: campaign (a bounded sequence of kernel-chosen evaluations, reported step by step)
- evaluation cost: one evaluation per probe, at most max_evaluations
- parameters:
  - `direction`(choice, one of valley_axis|model_descent|last_successful_step|coordinate|custom) — Where the direction comes from. [default 'valley_axis']
  - `direction_vector`(vector, length 1-n) — The custom direction (orientation only; the kernel normalises it). Required for 'custom', rejected otherwise. [default None]
  - `index`(integer, in [0, inf]) — Coordinate to search when direction is 'coordinate' (modulo the dimension). [default 0]
  - `initial_step`(number, in [0.05, 10]) — First probe length as a multiple of the current kernel radius. [default 1.0]
  - `max_step_factor`(number, in [1, 1000]) — Largest probe as a multiple of the initial step. [default 32.0]
  - `max_evaluations`(integer, in [1, 50]) — Evaluations this search may spend. [default 6]
- example `run_line_search` call (exact JSON):
  {"direction": "valley_axis", "max_evaluations": 6}
- conditional rule: `direction_vector` is required when `direction` is 'custom', and must be omitted otherwise
- preconditions: 'valley_axis' and 'model_descent' need a usable quadratic model (n+1 poised points; the trust region campaign builds one); 'last_successful_step' needs one improving step in the history; 'custom' needs direction_vector of the problem dimension
- controls: direction source, custom vector, initial and maximal probe length, evaluation cap
- regime: dimensions: any n >= 1; the trust-region campaign is the workhorse for 1-50 variables; noise: designed and tuned for deterministic objectives; a limitation of these methods, not a statement about the objective being solved; budget: any; each campaign is capped by max_evaluations and the run's campaign_max_evals
- read first: `situation`, `structure`
- use when:
  - a curved valley: the trust region crawls, but a search along the low-curvature axis can move far
  - after a successful step, extend the same direction cheaply
- success signal: best_step nonzero and improved true; a large best_step means the valley was followed far
- failure modes:
  - searching a direction the model cannot support (no quadratic yet): precondition error
  - a search when the incumbent is already a local minimum along that line: two probes wasted
- safeguards (kernel-enforced):
  - stops when no descent is found on either side, when the bracket collapses, or at the cap
- on failure: a campaign that cannot start returns a precondition error and spends nothing
- interacts with: a successful long step raises the kernel radius to half its length so a following trust region resumes at the new scale
- determinism: deterministic given the ledger and the parameters
- good: `{"direction": "valley_axis", "max_evaluations": 6}` — trust-region ratios are fine but delta stays small and progress is slow: follow the valley
- good: `{"direction": "last_successful_step", "initial_step": 2.0, "max_evaluations": 4}` — extend a step that just worked
- avoid: `{"direction": "custom", "direction_vector": [1.0, 0.0]}` — a coordinate guess dressed as a custom direction; use 'coordinate' or the model
- result fields: campaign_id, evaluations, f_best_before, f_best_after, steps, stop_reason, continuation
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: a campaign that cannot start returns a precondition error and spends nothing
- provenance: `nocedal-wright-2006`, `kelley-1999`
- equation: probe t_k along u from the incumbent; double while descending; then minimise the parabola through the best triple
- equation: valley axis: eigenvector of the smallest model-Hessian eigenvalue, oriented downhill

### `run_poll_sweep` (campaign)
Classical direct search: poll a positive spanning basis around the incumbent, re-centre on any improvement, halve the length after a complete, all-valid unsuccessful sweep. A non-improving sweep containing invalid values returns control with stop_reason 'inconclusive_sweep' without shrinking.
- output: campaign (a bounded sequence of kernel-chosen evaluations, reported step by step)
- evaluation cost: one evaluation per polled direction, at most max_evaluations
- parameters:
  - `basis`(choice, one of maximal_positive|minimal_positive|orthogonal_random) — Direction family. [default 'maximal_positive']
  - `length`(number, in [0.05, 10]) — Initial poll length as a multiple of the current kernel radius. [default 1.0]
  - `opportunistic`(boolean) — Re-centre at the first improvement (true) or finish the sweep first (false). [default True]
  - `max_evaluations`(integer, in [1, 1000]) — Evaluations this sweep may spend (default: two full sweeps). [default None]
- example `run_poll_sweep` call (exact JSON):
  {"basis": "maximal_positive", "length": 1.0, "max_evaluations": 8}
- preconditions: at least one valid evaluation exists
- controls: basis, poll length, opportunistic or complete, evaluation cap
- regime: dimensions: any n >= 1; the trust-region campaign is the workhorse for 1-50 variables; noise: designed and tuned for deterministic objectives; a limitation of these methods, not a statement about the objective being solved; budget: any; each campaign is capped by max_evaluations and the run's campaign_max_evals
- read first: `situation`
- use when:
  - models are not credible (ratios negative, geometry poor) and direct probes are wanted
  - checking for improvement along the sampled directions at the chosen length
- success signal: improvements above zero; an all-valid unsuccessful sweep only says no sampled direction improved at that length, not that local or global optimality or stationarity has been certified
- failure modes:
  - polling in 2n directions in high dimension spends a whole budget on one sweep
  - one or more invalid values make a non-improving sweep inconclusive; the agent can choose a different length, basis, or method before spending further evaluations
- safeguards (kernel-enforced):
  - stops when the length falls below the resolution floor or at the cap
  - inconclusive_sweep ends only this campaign, not the episode; unused evaluation budget remains available to the agent and every attempted evaluation stays recorded
- on failure: a campaign that cannot start returns a precondition error and spends nothing
- interacts with: an improvement, including the final direction, raises the kernel radius to at least half the poll length; an all-valid failed sweep sets it to half that length; an inconclusive sweep leaves the scale unchanged
- determinism: deterministic except 'orthogonal_random', which draws one scoped frame
- good: `{"basis": "maximal_positive", "length": 1.0, "max_evaluations": 8}` — a cheap check for descent when models fail
- avoid: `{"basis": "maximal_positive", "max_evaluations": 200}` — a poll is a probe, not an engine
- result fields: campaign_id, evaluations, f_best_before, f_best_after, steps, stop_reason, continuation
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: a campaign that cannot start returns a precondition error and spends nothing
- provenance: `torczon-1997`, `audet-dennis-2006-mads`, `kolda-lewis-torczon-2003`
- equation: maximal positive basis {+e_i, -e_i}: 2n directions; minimal positive basis: n+1

### `run_coordinate_search` (campaign)
Compass search with one step size per coordinate: a success doubles that axis's step, a failure on both signs halves it; the step sizes persist across campaigns.
- output: campaign (a bounded sequence of kernel-chosen evaluations, reported step by step)
- evaluation cost: one evaluation per axis probe, at most max_evaluations
- parameters:
  - `continuation`(choice, one of auto|resume|reset) — 'resume' keeps the saved per-axis steps; 'reset' seeds every axis from length. [default 'auto']
  - `length`(number, in [0.05, 10]) — Seed step size as a multiple of the current kernel radius (reset only). [default 1.0]
  - `expansion`(number, in [1.1, 4]) — Growth factor of an axis step after a success. [default 2.0]
  - `max_evaluations`(integer, in [1, 1000]) — Evaluations this campaign may spend (default 2n). [default None]
- example `run_coordinate_search` call (exact JSON):
  {"continuation": "auto", "max_evaluations": 12}
- preconditions: at least one valid evaluation exists
- controls: resume-or-reset, seed length, expansion factor, evaluation cap
- regime: dimensions: any n >= 1; the trust-region campaign is the workhorse for 1-50 variables; noise: designed and tuned for deterministic objectives; a limitation of these methods, not a statement about the objective being solved; budget: any; each campaign is capped by max_evaluations and the run's campaign_max_evals
- read first: `situation`
- use when:
  - separable or axis-aligned structure suspected
  - very rough objectives where models fail
- success signal: improvements above zero; growing per-axis steps show a productive axis
- failure modes:
  - rotated valleys: coordinate steps cut across the valley walls and fail on every axis
- safeguards (kernel-enforced):
  - stops when every axis step falls below the floor or at the cap
- on failure: a campaign that cannot start returns a precondition error and spends nothing
- interacts with: writes the coordinate entry of the method book (per-axis steps)
- determinism: deterministic
- good: `{"continuation": "auto", "max_evaluations": 12}` — probe axis structure for a dozen evaluations
- avoid: `{"length": 10.0}` — seeding every axis ten radii out abandons the local picture
- result fields: campaign_id, evaluations, f_best_before, f_best_after, steps, stop_reason, continuation
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: a campaign that cannot start returns a precondition error and spends nothing
- provenance: `kolda-lewis-torczon-2003`, `torczon-1997`
- equation: x <- x +/- s_i e_i; s_i <- 2 s_i on success, s_i / 2 after both signs fail

### `newton_jump` (campaign)
One evaluation at the unconstrained minimiser of a determined, positive-definite quadratic model: the hypothesis test that the objective is (locally) a quadratic.
- output: campaign (a bounded sequence of kernel-chosen evaluations, reported step by step)
- evaluation cost: one objective evaluation per jump, at most max_evaluations; a chain stops at the first jump that fails to improve
- parameters:
  - `model`(choice, one of auto|quadratic|mfn_quadratic) — 'auto' prefers the determined least-squares quadratic, then the minimum-Frobenius model. [default 'auto']
  - `max_evaluations`(integer, in [1, 50]) — Chain length. After an improving jump the model is refitted on the enlarged sample around the new incumbent and the next jump is taken, until a jump fails to improve, the model stops being positive definite, the predicted gain reaches rounding level, or this many evaluations are spent. 1 is the single hypothesis test. [default 1]
- example `newton_jump` call (exact JSON):
  {"model": "auto", "max_evaluations": 8}
- preconditions: a determined quadratic model exists: either the least-squares quadratic over more than (n+1)(n+2)/2 points, or a usable minimum-Frobenius model over n+1 poised points; its Hessian is positive definite
- controls: which quadratic model to trust, and how long to chain
- regime: dimensions: any n >= 1; the trust-region campaign is the workhorse for 1-50 variables; noise: designed and tuned for deterministic objectives; a limitation of these methods, not a statement about the objective being solved; budget: any; each campaign is capped by max_evaluations and the run's campaign_max_evals
- read first: `structure`, `situation`
- use when:
  - `structure.quadratic.consistent` is true and positive_definite: the jump lands on the minimum in one evaluation
  - the trust-region model has accumulated curvature and its Newton point is far outside delta: test it once instead of crawling there
- success signal: actual_value close to predicted_value: the hypothesis held; a large miss means the objective is not quadratic at that scale; in a chain, `improvements` counts the jumps that moved the incumbent
- failure modes:
  - jumping on a minimum-Frobenius model with little curvature evidence: the prediction is a guess
- safeguards (kernel-enforced):
  - refused, at no cost, without a positive-definite determined model
  - refused, at no cost, when a jump from this incumbent already failed with the same sample
  - a chain stops by itself when a jump fails to improve, the refitted model is not positive definite, or the predicted gain is at rounding level
- on failure: a campaign that cannot start returns a precondition error and spends nothing
- interacts with: the kernel radius is held; resume the trust region afterwards to refine or to recover
- determinism: deterministic
- good: `{"model": "auto", "max_evaluations": 8}` — structure reports consistent=true and positive_definite=true: chain the Newton iteration while it improves
- good: `{"model": "mfn_quadratic", "max_evaluations": 1}` — a positive-definite trust-region model with a small gradient and ratios near 1: one test jump
- avoid: `{"model": "mfn_quadratic"}` — right after the first n+1 points, when the carried Hessian is still zero
- result fields: campaign_id, evaluations, f_best_before, f_best_after, steps, stop_reason, continuation
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: a campaign that cannot start returns a precondition error and spends nothing
- provenance: `nocedal-wright-2006`, `conn-scheinberg-vicente-2009`
- equation: x_new = x_best - H^{-1} g, clipped to the step guard

### `run_geometry_rebuild` (campaign)
Spend evaluations to make the sample determine a model class: each point is placed where it adds the most independent information to the design.
- output: campaign (a bounded sequence of kernel-chosen evaluations, reported step by step)
- evaluation cost: one evaluation per placed point, at most max_evaluations
- parameters:
  - `model`(choice, one of linear|quadratic) — Which class the design should determine. [default 'quadratic']
  - `length`(number, in [0.25, 4]) — Distance of the new points from the incumbent, in kernel radii. [default 1.0]
  - `max_evaluations`(integer, in [1, 200]) — Evaluations this rebuild may spend (default: the missing count). [default None]
- example `run_geometry_rebuild` call (exact JSON):
  {"model": "quadratic", "max_evaluations": 6}
- preconditions: at least one valid evaluation exists
- controls: target class, placement distance, evaluation cap
- regime: dimensions: any n >= 1; the trust-region campaign is the workhorse for 1-50 variables; noise: designed and tuned for deterministic objectives; a limitation of these methods, not a statement about the objective being solved; budget: any; each campaign is capped by max_evaluations and the run's campaign_max_evals
- read first: `situation`
- use when:
  - completing the (n+1)(n+2)/2 points that make `newton_jump` and `structure` decisive in low dimension
- success signal: rank equals parameter_count in the report
- failure modes:
  - rebuilding a full quadratic in high dimension costs (n+1)(n+2)/2 evaluations: 1326 at n=50
- safeguards (kernel-enforced):
  - stops as soon as the design is determined
- on failure: a campaign that cannot start returns a precondition error and spends nothing
- interacts with: the kernel radius is held
- determinism: reproducible from the per-campaign channel
- good: `{"model": "quadratic", "max_evaluations": 6}` — n=3, seven points exist, three more determine the quadratic
- avoid: `{"model": "quadratic"}` — in dimension 30 with a 100-evaluation budget
- result fields: campaign_id, evaluations, f_best_before, f_best_after, steps, stop_reason, continuation
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: a campaign that cannot start returns a precondition error and spends nothing
- provenance: `conn-scheinberg-vicente-2008-geometry`, `conn-scheinberg-vicente-2009`
- equation: choose the candidate whose feature row has the largest component outside the design's row space

### `run_global_surrogate` (campaign)
Fit ONE polynomial to every distinct valid point by least squares (total degree 2 or 4, whichever predicts a held-out fifth of the sample better); when it predicts those values to 1% of their spread, minimise it from the incumbent and from random starts in the sample's box and evaluate its lowest distinct minimisers that are not yet in the sample: a test of where a global fit puts the minimum.
- output: campaign (a bounded sequence of kernel-chosen evaluations, reported step by step)
- evaluation cost: one objective evaluation per candidate, at most max_evaluations
- parameters:
  - `max_evaluations`(integer, in [1, 10]) — Candidates to evaluate, lowest predicted value first. [default 3]
  - `starts`(integer, in [1, 200]) — Starts for minimising the fitted polynomial; the first is the incumbent. Costs no evaluations. [default 30]
- example `run_global_surrogate` call (exact JSON):
  {"max_evaluations": 3}
- preconditions: at least 2n+2 distinct valid points; a degree-2 fit is supported: its coefficient count is below 0.8 of the training points and at most 400; the fit is predictive: its held-out RMSE is at most 1% of the spread of the values; the fitted polynomial has a minimiser within the step guard that is not already evaluated
- controls: how many surrogate minimisers to test and how widely to search the fit
- regime: dimensions: small n: degree 2 needs more than (n+1)(n+2)/(2*0.8) distinct points and the fit stops at 400 coefficients (degree 2 up to n=26); noise: a regression over the whole sample, so moderate noise averages out; the predictions remain hypotheses; budget: a few evaluations per call; the fit and its minimisation cost no evaluations
- read first: `situation`
- use when:
  - between trust-region slices: a few evaluations test whether the whole sample points to a lower region than the one the local model is refining
  - an objective that is a low-degree polynomial (common for least-squares problems): the fitted minimiser can land on or next to the minimum in one evaluation
  - after the trust region stalls in one basin, before a scale restart
- success signal: an improving candidate whose actual value is close to its predicted_value: the polynomial explains the objective there
- failure modes:
  - the polynomial extrapolates to the box edge where the objective is not polynomial (an odd degree is unbounded below): the candidate is a wasted evaluation
  - a few huge values dominate the least-squares fit and it ignores the region of interest
- safeguards (kernel-enforced):
  - refused, at no cost, when the sample cannot support a degree-2 fit, the fit is not predictive, or it has no unevaluated minimiser within the step guard
  - already evaluated points and points beyond the step guard are never proposed
  - the kernel radius is held: a surrogate candidate never resizes the trust region
- on failure: a campaign that cannot start returns a precondition error and spends nothing
- interacts with: the kernel radius is held; a trust region resumed after an improving candidate rebuilds around the new incumbent
- determinism: reproducible from the per-campaign channel
- good: `{"max_evaluations": 3}` — n=3 with 60 distinct points after the trust region stalled: test the global fit's three lowest minimisers
- avoid: `{"max_evaluations": 10}` — n=8 with 40 points: too few points for even a quadratic fit
- result fields: campaign_id, evaluations, f_best_before, f_best_after, steps, stop_reason, continuation
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: a campaign that cannot start returns a precondition error and spends nothing
- equation: z = (x - mean) / spread, per coordinate, over the sample
- equation: m(z) = c_0 + sum_p c_p z^p over the monomials of total degree <= d; c by least squares
- equation: d in {2, 4}: the lower held-out RMSE among the degrees whose coefficient count is below 0.8 of the training points and at most 400 (an odd degree is unbounded below)
- equation: predictive: held-out RMSE <= 0.01 * std(f) over the sample; otherwise nothing is evaluated
- equation: candidates: minimisers of m over [min z - w, max z + w] within the step guard, lowest prediction first; w = 0.5, or 10 when the held-out RMSE is below 1e-9 of the value spread (the polynomial reproduces the objective)

### `run_analysis` (campaign)
Run your own Python code on a read-only copy of every evaluation so far (numpy; scipy when installed) and evaluate the candidate points it returns, in order. Use it to compute what the catalog does not: fit any model to the whole sample (polynomial, separable, sum of squares, ...) and test its minimiser, check a structural hypothesis, or queue several points from one script. Two helpers are predefined: `candidates = suggest(3)` alone is a complete call that fits a quartic and a quadratic to every valid evaluation and returns the minimisers of the better one when it predicts held-out values. The code's printed output comes back to you; with max_evaluations=0 nothing is evaluated.
- output: campaign (a bounded sequence of kernel-chosen evaluations, reported step by step)
- evaluation cost: no evaluations for the analysis; one objective evaluation per candidate, at most max_evaluations
- parameters:
  - `code`(text, at most 20000 characters) — Python source run once as a script with the names above, fit_poly and suggest included; print what you want to read and set `candidates` to the points to evaluate. [required]
  - `max_evaluations`(integer, in [0, 20]) — At most this many candidates are evaluated, in order; 0 = analysis only. [default 20]
  - `timeout_s`(number, in [1, 30]) — CPU seconds the code may use. [default 10]
- example `run_analysis` call (exact JSON):
  {"code": "candidates = suggest(3)", "max_evaluations": 3}
- preconditions: the code runs without an error within timeout_s; `candidates`, when set, is a list of finite points of length n
- controls: the code itself: which model, which hypothesis, which points
- regime: dimensions: any n; the code's own cost is bounded by timeout_s; noise: the code decides how to treat noise; repeated points in X expose it; budget: the analysis costs no evaluations; each candidate costs one
- use when:
  - the trust region converges slowly or stalls, a third and two thirds into the budget, and with the last evaluations: `candidates = suggest(3)` tests the polynomial hypothesis at the cost of at most three evaluations
  - a model of your own choice: fit_poly with another degree or neighbourhood, or any numpy (or scipy) code, and evaluate its minimisers
  - test an inferred structure (separability, symmetry, a scale per coordinate) by evaluating the points it predicts
  - analysis only (max_evaluations=0): residuals of a fit, noise estimates from repeated points, the spread of the best values, before deciding what to run
- success signal: an evaluated candidate improves on the incumbent as the analysis predicted
- failure modes:
  - an error or timeout in the code: a precondition error with its traceback; nothing is spent
  - a model fitted far from where its minimiser lies is an extrapolation
  - candidates beyond the step guard are skipped
- safeguards (kernel-enforced):
  - the code runs in a separate Python process with a cleared environment, a fresh working directory, CPU and file-size limits, a wall timeout and an audit hook that refuses files, network, subprocesses, threads and ctypes: best-effort isolation, not an operating-system sandbox
  - the code sees a copy of the ledger and cannot change kernel state; only its candidates are evaluated, each through the kernel transaction
  - the kernel radius is held: a candidate from agent code never resizes the trust region
- on failure: a call whose code fails returns a precondition error and spends nothing
- interacts with: the radius is held; a trust region resumed after an improving candidate rebuilds around the new incumbent
- determinism: the code's own; `rng` is seeded from the per-campaign channel
- good: `{"code": "candidates = suggest(3)", "max_evaluations": 3}` — a quartic and a quadratic fitted to every evaluation, printed; the better one's minimisers are evaluated when it predicts held-out values
- good: `{"code": "fit = fit_poly(2, nearest=(n + 1) * (n + 2))\nprint(fit)\nif fit.relative_error < 0.01:\n    candidates = fit.minimisers(2)", "max_evaluations": 2}` — a quadratic fitted to the twice-its-coefficients points nearest the incumbent; its two lowest minimisers are evaluated only when it predicts held-out values
- good: `{"code": "order = np.argsort(np.where(valid, F, np.inf))[:5]\nprint(X[order], F[order])", "max_evaluations": 0}` — analysis only: read the five best points before choosing a campaign
- avoid: `{"code": "candidates = rng.normal(size=(20, n))", "max_evaluations": 20}` — twenty random points with no hypothesis behind them
- avoid: `{"code": "print(fit_poly(4))", "max_evaluations": 0}` — a fit that predicts well, printed and never tested: only evaluated candidates can improve the incumbent
- result fields: campaign_id, evaluations, f_best_before, f_best_after, steps, stop_reason, continuation
- if a call is refused, the reply carries `rejection_category`: `schema` (arguments did not match this card), `precondition` (the tool cannot run in this state — see preconditions above), `unknown_tool` (wrong name for this surface), `budget` (a ceiling was reached) or `execution` (the tool ran and failed). Only `schema` is fixed by editing arguments.
- argument types are enforced exactly: send JSON numbers and arrays, never strings. A quoted number or a single-key-wrapped array may be repaired for you; the reply lists every repair under `coercions_applied` and each one still counts as a contract violation.
- recovery: a call whose code fails returns a precondition error and spends nothing
- equation: names given to the code: X (m x n, every evaluated point in call order), F (m values, NaN where the evaluation was not valid), valid (m booleans), tools (the source tool of each evaluation), x0, x_best, f_best, n, budget_total, budget_used, budget_remaining, search_scale, max_step, rng (a seeded numpy Generator), np, scipy (None when not installed), math
- equation: fit_poly(degree=2, nearest=None): least-squares polynomial of total degree 1-4 over the distinct valid evaluations (repeated points averaged), or over the `nearest` of them to x_best; it needs more points than coefficients. The fit prints a summary and has .predict(x), .gradient(x), .hessian(x), .relative_error (leave-one-out RMS over the spread of the fitted values) and .minimisers(k): its k lowest distinct, unevaluated minimisers predicted below its value at x_best, within max_step of x_best (within twice the farthest fitted point's distance unless the fit is exact), as points ready for `candidates`. numpy only
- equation: suggest(k=3, max_error=0.01): fits degree 4 and degree 2 to all distinct valid evaluations (each when there are more points than coefficients), prints both, and returns up to k minimisers of the one with the lower relative_error when that is at most max_error; an empty list otherwise
- equation: candidates: set `candidates` to a list of up to 20 points of length n; they are evaluated in that order, one evaluation each, at most max_evaluations
- equation: a candidate already evaluated, or farther than the step guard from the incumbent at its turn, is skipped and reported, not evaluated
- equation: limits: timeout_s seconds of CPU, no files, network, subprocesses or threads; printed output beyond 8000 characters is cut in the middle

## References

- `davis-1954` — C. Davis, "Theory of positive linear dependence", American Journal of Mathematics 76(4), 733-746, 1954. https://doi.org/10.2307/2372648
- `halton-1960` — J. H. Halton, "On the efficiency of certain quasi-random sequences of points in evaluating multi-dimensional integrals", Numerische Mathematik 2(1), 84-90, 1960. https://doi.org/10.1007/BF01386213
- `mckay-1979-lhs` — M. D. McKay, R. J. Beckman and W. J. Conover, "A comparison of three methods for selecting values of input variables in the analysis of output from a computer code", Technometrics 21(2), 239-245, 1979. https://doi.org/10.2307/1268522
  - The origin of Latin hypercube sampling.
- `gill-1983-forward-difference` — P. E. Gill, W. Murray, M. A. Saunders and M. H. Wright, "Computing forward-difference intervals for numerical optimization", SIAM Journal on Scientific and Statistical Computing 4(2), 310-321, 1983. https://doi.org/10.1137/0904025
  - The journal was 'SIAM J. Sci. Stat. Comput.' in 1983; it was renamed SISC in 1993, and many bibliographies propagate the anachronistic name.
- `sacks-1989` — J. Sacks, W. J. Welch, T. J. Mitchell and H. P. Wynn, "Design and analysis of computer experiments", Statistical Science 4(4), 409-423, 1989. https://doi.org/10.1214/ss/1177012413
- `johnson-1990-maximin` — M. E. Johnson, L. M. Moore and D. Ylvisaker, "Minimax and maximin distance designs", Journal of Statistical Planning and Inference 26(2), 131-148, 1990. https://doi.org/10.1016/0378-3758(90)90122-B
- `morris-mitchell-1995` — M. D. Morris and T. J. Mitchell, "Exploratory designs for computational experiments", Journal of Statistical Planning and Inference 43(3), 381-402, 1995. https://doi.org/10.1016/0378-3758(94)00035-T
  - Maximin Latin hypercube designs.
- `torczon-1997` — V. Torczon, "On the convergence of pattern search algorithms", SIAM Journal on Optimization 7(1), 1-25, 1997. https://doi.org/10.1137/S1052623493250780
- `bortz-kelley-1998` — D. M. Bortz and C. T. Kelley, "The simplex gradient and noisy optimization problems", Computational Methods for Optimal Design and Control, Progress in Systems and Control Theory 24, Birkhauser, 77-90, 1998. https://doi.org/10.1007/978-1-4612-1780-0_5
- `kelley-1999` — C. T. Kelley, "Iterative Methods for Optimization", Frontiers in Applied Mathematics 18, SIAM, 1999. https://doi.org/10.1137/1.9781611970920
  - Simplex gradients and their error bounds, Section 6.2.
- `conn-gould-toint-2000` — A. R. Conn, N. I. M. Gould and P. L. Toint, "Trust-Region Methods", MPS-SIAM Series on Optimization 1, SIAM, 2000. https://doi.org/10.1137/1.9780898719857
- `hansen-ostermeier-2001` — N. Hansen and A. Ostermeier, "Completely derandomized self-adaptation in evolution strategies", Evolutionary Computation 9(2), 159-195, 2001. https://doi.org/10.1162/106365601750190398
- `coope-price-2002` — I. D. Coope and C. J. Price, "Positive bases in numerical optimization", Computational Optimization and Applications 21(2), 169-175, 2002. https://doi.org/10.1023/A:1013760716801
- `powell-2002-uobyqa` — M. J. D. Powell, "UOBYQA: unconstrained optimization by quadratic approximation", Mathematical Programming 92(3), 555-582, 2002. https://doi.org/10.1007/s101070100290
- `audet-dennis-2003-gps` — C. Audet and J. E. Dennis, Jr., "Analysis of generalized pattern searches", SIAM Journal on Optimization 13(3), 889-903, 2003. https://doi.org/10.1137/S1052623400378742
  - zbMATH and the secondary literature use 2003; Crossref/DBLP report 2002.
- `kolda-lewis-torczon-2003` — T. G. Kolda, R. M. Lewis and V. Torczon, "Optimization by direct search: new perspectives on some classical and modern methods", SIAM Review 45(3), 385-482, 2003. https://doi.org/10.1137/S003614450242889
- `powell-2003-diagonal` — M. J. D. Powell, "On trust region methods for unconstrained minimization without derivatives", Mathematical Programming 97(3), 605-623, 2003. https://doi.org/10.1007/s10107-003-0430-6
  - Source for quadratic models with a diagonal Hessian (2n+1 coefficients).
- `powell-2004-frobenius` — M. J. D. Powell, "Least Frobenius norm updating of quadratic models that satisfy interpolation conditions", Mathematical Programming 100(1), 183-215, 2004. https://doi.org/10.1007/s10107-003-0490-7
  - Printed issue is 2004; Crossref reports the 2003 online-first date.
- `auger-hansen-2005-ipop` — A. Auger and N. Hansen, "A restart CMA evolution strategy with increasing population size", IEEE Congress on Evolutionary Computation (CEC 2005), vol. 2, 1769-1776, 2005. https://doi.org/10.1109/CEC.2005.1554902
- `flaxman-2005` — A. D. Flaxman, A. T. Kalai and H. B. McMahan, "Online convex optimization in the bandit setting: gradient descent without a gradient", Proceedings of the 16th Annual ACM-SIAM Symposium on Discrete Algorithms (SODA '05), 385-394, 2005
  - No registered DOI exists for this paper; the ACM 10.5555 identifier is a placeholder. Cite proceedings and pages.
- `audet-dennis-2006-mads` — C. Audet and J. E. Dennis, Jr., "Mesh adaptive direct search algorithms for constrained optimization", SIAM Journal on Optimization 17(1), 188-217, 2006. https://doi.org/10.1137/040603371
  - LTMADS has no separate paper; it is the first MADS instance, introduced here. See also the erratum, SIAM J. Optim. 18(4), 1501-1503, doi 10.1137/060671267.
- `jastrebski-arnold-2006` — G. A. Jastrebski and D. V. Arnold, "Improving evolution strategies through active covariance matrix adaptation", IEEE Congress on Evolutionary Computation (CEC 2006), 2814-2821, 2006. https://doi.org/10.1109/CEC.2006.1688662
- `nocedal-wright-2006` — J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd edition, Springer Series in Operations Research and Financial Engineering, 2006. https://doi.org/10.1007/978-0-387-40065-5
  - Trust-region framework in Chapter 4; derivative-free methods in Chapter 9.
- `conn-scheinberg-vicente-2008-geometry` — A. R. Conn, K. Scheinberg and L. N. Vicente, "Geometry of interpolation sets in derivative free optimization", Mathematical Programming 111(1-2), 141-172, 2008. https://doi.org/10.1007/s10107-006-0073-5
  - Printed issue is 2008; the frequently cited 2006/2007 dates are online-first artifacts.
- `conn-scheinberg-vicente-2008-underdetermined` — A. R. Conn, K. Scheinberg and L. N. Vicente, "Geometry of sample sets in derivative-free optimization: polynomial regression and underdetermined interpolation", IMA Journal of Numerical Analysis 28(4), 721-748, 2008. https://doi.org/10.1093/imanum/drn046
- `ros-hansen-2008-sepcma` — R. Ros and N. Hansen, "A simple modification in CMA-ES achieving linear time and space complexity", Parallel Problem Solving from Nature (PPSN X), LNCS 5199, 296-305, 2008. https://doi.org/10.1007/978-3-540-87700-4_30
- `abramson-2009-orthomads` — M. A. Abramson, C. Audet, J. E. Dennis, Jr. and S. Le Digabel, "OrthoMADS: a deterministic MADS instance with orthogonal directions", SIAM Journal on Optimization 20(2), 948-966, 2009. https://doi.org/10.1137/080716980
  - Source of the Householder construction used for orthogonal poll bases.
- `conn-scheinberg-vicente-2009` — A. R. Conn, K. Scheinberg and L. N. Vicente, "Introduction to Derivative-Free Optimization", MPS-SIAM Series on Optimization 8, SIAM, 2009. https://doi.org/10.1137/1.9780898718768
  - Standard reference for poisedness, sample-set geometry and model-based DFO.
- `powell-2009-bobyqa` — M. J. D. Powell, "The BOBYQA algorithm for bound constrained optimization without derivatives", Technical report DAMTP 2009/NA06, University of Cambridge, 2009. https://www.damtp.cam.ac.uk/user/na/NA_papers/NA2009_06.pdf
  - Section 6 gives the ratio thresholds 0.1 and 0.7 actually implemented in the NEWUOA/BOBYQA family, and the radius update anchored on the step length.
- `hansen-2010-bbob-comparison` — N. Hansen, A. Auger, R. Ros, S. Finck and P. Posik, "Comparing results of 31 algorithms from the black-box optimization benchmarking BBOB-2009", GECCO '10 Companion, 1689-1696, 2010. https://doi.org/10.1145/1830761.1830790
  - Budget-dependence evidence: below 500D, NEWUOA/MCS/GLOBAL lead; CMA-ES variants become superior only for larger budgets. In 2-D, Nelder-Mead leads except below roughly 20D evaluations.
- `audet-2011-positive-basis` — C. Audet, "A short proof on the cardinality of maximal positive bases", Optimization Letters 5(1), 191-194, 2011. https://doi.org/10.1007/s11590-010-0229-3
- `more-wild-2011-noise` — J. J. More and S. M. Wild, "Estimating computational noise", SIAM Journal on Scientific Computing 33(3), 1292-1314, 2011. https://doi.org/10.1137/100786125
  - The ECNoise procedure; defines the noise level used by the step-size rules.
- `more-wild-2012-derivatives` — J. J. More and S. M. Wild, "Estimating derivatives of noisy simulations", ACM Transactions on Mathematical Software 38(3), Article 19, 2012. https://doi.org/10.1145/2168773.2168777
  - Near-optimal difference parameters: forward h ~ (eps/mu)^(1/2) with error of order eps^(1/2); central h ~ (3 eps/mu)^(1/3) with error of order eps^(2/3).
- `ghadimi-lan-2013` — S. Ghadimi and G. Lan, "Stochastic first- and zeroth-order methods for nonconvex stochastic programming", SIAM Journal on Optimization 23(4), 2341-2368, 2013. https://doi.org/10.1137/120880811
- `wierstra-2014-nes` — D. Wierstra, T. Schaul, T. Glasmachers, Y. Sun, J. Peters and J. Schmidhuber, "Natural evolution strategies", Journal of Machine Learning Research 15(27), 949-980, 2014. https://www.jmlr.org/papers/v15/wierstra14a.html
- `duchi-2015` — J. C. Duchi, M. I. Jordan, M. J. Wainwright and A. Wibisono, "Optimal rates for zero-order convex optimization: the power of two function evaluations", IEEE Transactions on Information Theory 61(5), 2788-2806, 2015. https://doi.org/10.1109/TIT.2015.2409256
- `joseph-2015-maxpro` — V. R. Joseph, E. Gul and S. Ba, "Maximum projection designs for computer experiments", Biometrika 102(2), 371-380, 2015. https://doi.org/10.1093/biomet/asv002
  - Maximin and minimax designs can project poorly onto the low-dimensional subspaces that matter when only a few factors are active.
- `hansen-2016-tutorial` — N. Hansen, "The CMA evolution strategy: a tutorial", arXiv preprint (v2, 2023), 2016. https://arxiv.org/abs/1604.00772
  - Equation numbering and the default recombination weights differ between versions; the rank-mu update is Eq. (16) and lambda = 4 + floor(3 ln n) is Eq. (48) in v2. Section 3.2 gives the covariance learning horizon n^2/mu_eff.
- `regis-2016` — R. G. Regis, "On the properties of positive spanning sets and positive bases", Optimization and Engineering 17(1), 229-262, 2016. https://doi.org/10.1007/s11081-015-9286-x
- `audet-hare-2017` — C. Audet and W. Hare, "Derivative-Free and Blackbox Optimization", Springer Series in Operations Research and Financial Engineering, Springer, 2017. https://doi.org/10.1007/978-3-319-68913-5
  - A second edition (2026, doi 10.1007/978-3-032-00906-7) exists; chapter and theorem numbering differs between editions.
- `nesterov-spokoiny-2017` — Y. Nesterov and V. Spokoiny, "Random gradient-free minimization of convex functions", Foundations of Computational Mathematics 17(2), 527-566, 2017. https://doi.org/10.1007/s10208-015-9296-2
  - Printed issue 2017; the online-first date 2015 is widely miscited. The original CORE Discussion Paper 2011/1 is by Nesterov alone.
- `ollivier-2017-igo` — Y. Ollivier, L. Arnold, A. Auger and N. Hansen, "Information-geometric optimization algorithms: a unifying picture via invariance principles", Journal of Machine Learning Research 18(18), 1-65, 2017. https://jmlr.org/papers/v18/14-467.html
- `pronzato-2017` — L. Pronzato, "Minimax and maximin space-filling designs: some properties and methods for construction", Journal de la Societe Francaise de Statistique 158(1), 7-36, 2017. https://www.numdam.org/item/JSFS_2017__158_1_7_0/
  - Equation (4) gives the covering-radius lower bound R*_n = (vol(X) / (n V_d))^(1/d). The author scopes the space-filling literature to dimensions up to about ten.
- `salimans-2017` — T. Salimans, J. Ho, X. Chen, S. Sidor and I. Sutskever, "Evolution strategies as a scalable alternative to reinforcement learning", arXiv preprint, 2017. https://arxiv.org/abs/1703.03864
- `maggiar-2018` — A. Maggiar, A. Wachter, I. S. Dolinskaya and J. Staum, "A derivative-free trust-region algorithm for the optimization of functions smoothed via Gaussian convolution using adaptive multiple importance sampling", SIAM Journal on Optimization 28(2), 1478-1507, 2018. https://doi.org/10.1137/15M1031679
- `larson-menickelly-wild-2019` — J. Larson, M. Menickelly and S. M. Wild, "Derivative-free optimization methods", Acta Numerica 28, 287-404, 2019. https://doi.org/10.1017/S0962492919000060
  - Survey; source of the generic trust-region ratio test (Algorithm 3), the model coefficient counts, and the Lambda-poisedness statement used here.
- `nomura-2021-warm-starting-cmaes` — M. Nomura, S. Watanabe, Y. Akimoto, Y. Ozaki and M. Onishi, "Warm starting CMA-ES for hyperparameter optimization", Proceedings of the AAAI Conference on Artificial Intelligence 35(10), 9188-9196, 2021. https://doi.org/10.1609/aaai.v35i10.17109
  - States that under a severely limited evaluation budget CMA-ES exhausts the budget in its adaptation phase without improving.
- `berahas-2022-gradient-approximations` — A. S. Berahas, L. Cao, K. Choromanski and K. Scheinberg, "A theoretical and empirical comparison of gradient approximations in derivative-free optimization", Foundations of Computational Mathematics 22(2), 507-560, 2022. https://doi.org/10.1007/s10208-021-09513-z
  - Best single source for the Gaussian-smoothing estimator and its bias and variance as functions of the smoothing parameter and the dimension; the variance carries an explicit (n+2)(n+4) factor.
- `shi-2022-fd-interval` — H.-J. M. Shi, Y. Xie, M. Q. Xuan and J. Nocedal, "Adaptive finite-difference interval estimation for noisy derivative-free optimization", arXiv preprint, 2022. https://arxiv.org/abs/2110.06380
- `ragonneau-zhang-2024-interpolation-set` — T. M. Ragonneau and Z. Zhang, "An optimal interpolation set for model-based derivative-free optimization methods", Optimization Methods and Software 39(4), 898-910, 2024. https://doi.org/10.1080/10556788.2024.2330635
