"""Every tool manual of nexteval.toolset/1: the single source of schemas, prompts, and docs.

Editing a manual here changes the kernel's validation schema, the text the
agent sees, and `docs/tool-catalog.md` together. There is no second place
to update. Version fields record the catalog version a manual last changed in.
"""
from __future__ import annotations

from .spec import (
    ConditionalRequirement,
    Example,
    ObservationManual,
    ParamSpec,
    Regime,
    ToolManual,
)

#: The noise line of every regime. It states what the methods were designed
#: and tuned for -- a limitation of the tools, not a claim about the objective
#: being solved. What the user declared about observations is the run's
#: ``objective_noise``, stated separately to every agent.
_DETERMINISTIC_DESIGN = (
    "designed and tuned for deterministic objectives; a limitation "
    "of these methods, not a statement about the objective being solved"
)

_SMALL_BUDGET = Regime(
    dimensions="any n >= 1 (no library cap); guidance tuned on 1-50 variables",
    noise=_DETERMINISTIC_DESIGN,
    budget=(
        "no inherent cap; defaults and guidance are tuned for small budgets "
        "(order 50-200 objective evaluations)"
    ),
)


# =====================================================================
# Observation tools
# =====================================================================

PROGRESS = ObservationManual(
    tool_id="progress",
    summary="Cheap progress and stagnation counters, present in every observation.",
    provenance=(),
    eager=True,
    fields={
        "valid_requests": "number of finite objective values recorded so far",
        "improvements": "how many times the incumbent has improved",
        "stagnation": "evaluations since the last improvement",
        "best_value": "current incumbent value",
        "budget_fraction_used": "nfev / maxfev",
        "recent_relative_improvement": "relative gain over the last few evaluations",
    },
)

HISTORY_DIGEST = ObservationManual(
    tool_id="history_digest",
    summary="Bounded summary of the whole evaluated history, not just a recent window.",
    provenance=(),
    eager=False,
    fields={
        "total": "ledger length, and counts of valid / invalid / distinct points",
        "best_trajectory": "downsampled best-so-far series",
        "value_quantiles": "min / q25 / median / q75 / max of observed values",
        "coordinate_span": "per-coordinate min and max of sampled points (bounded)",
        "top_points": "the few best distinct points seen, with values",
        "incumbent_offset": "distance from the incumbent to the sample centroid",
    },
    caveats=(
        "Arrays are truncated in high dimension; absence of a field means it was "
        "omitted for size, not that it is zero.",
    ),
)

GEOMETRY = ObservationManual(
    tool_id="geometry",
    summary="Sample-set geometry around the incumbent, measured at several scales.",
    provenance=(
        "conn-scheinberg-vicente-2008-geometry",
        "conn-scheinberg-vicente-2009",
        "larson-menickelly-wild-2019",
    ),
    eager=False,
    fields={
        "scales": "for each of 0.5x, 1x and 2x the radius: point count, affine rank, "
        "singular values of the normalised displacement matrix, and a poisedness proxy",
        "affine_rank": "affine rank of the displacement set at the current radius",
        "poisedness_proxy": "smallest over largest singular value; 0 means degenerate, "
        "1 means perfectly balanced. A computable surrogate for Lambda-poisedness, "
        "not Lambda itself",
        "weak_direction": "unit direction least represented in the current sample",
        "min_pairwise_distance": "closest pair of sampled points, in radius units",
    },
    caveats=(
        "The poisedness proxy is a conditioning surrogate. True Lambda-poisedness is "
        "defined through Lagrange polynomials over a region and is more expensive; the "
        "surrogate is monotone in the same direction but is not a bound.",
    ),
)

LOCAL_MODEL = ObservationManual(
    tool_id="local_model",
    summary="Fitted local polynomial models with credibility evidence for each class.",
    provenance=(
        "conn-scheinberg-vicente-2009",
        "powell-2003-diagonal",
        "powell-2004-frobenius",
        "larson-menickelly-wild-2019",
    ),
    eager=False,
    fields={
        "linear": "n+1 coefficient fit: rank, condition, in_sample_rmse, "
        "predictive_rmse_loo, credibility label, gradient, gradient norm, usable flag",
        "diagonal_quadratic": "2n+1 coefficient fit, same report fields plus curvature",
        "quadratic": "(n+1)(n+2)/2 coefficient fit, same report fields plus Hessian "
        "eigenvalue range; absent when the sample cannot support it",
        "supported_classes": "classes whose parameter count the current sample meets",
        "selected_class": "the richest credible class — a fact about the data, not advice",
        "sample_count": "how many distinct valid points entered the fit",
        "credibility": "per usable class. With LOO: 'regression_with_loo' "
        "(predictive_rmse_loo estimates out-of-sample error). Without LOO the "
        "label is DYNAMIC, folding in `recent_realized_ratios` (realized step "
        "`ratio` values of recent model_step decisions attributed to this "
        "class; 'auto' attributes to the selected class): "
        "'interpolation_unvalidated' (no ratios yet — no empirical evidence), "
        "'interpolation_contradicted' (recent ratios weak or negative — do "
        "not rely on this model at this scale), or "
        "'interpolation_ratio_consistent' (recent ratios acceptable; "
        "scale-local support only, never trust). `predictive_evidence` is "
        "'none' or 'loo'",
        "geometry_adequate": "the fit sample has full rank, acceptable conditioning, "
        "and locality — a statement about the SAMPLE GEOMETRY (with smoothness "
        "assumptions, the premise of fully-linear model theory), never a claim that "
        "the model predicts the objective; empirical predictive evidence is realized "
        "step ratios or predictive_rmse_loo",
        "fit_sample": "geometry debt of the NEAREST fit sample per class (linear plus "
        "the selected class): points_used, parameter_count, rank, deficit "
        "(parameter_count - rank, 0 when fully determined), condition, and a "
        "well_poised flag. A sample can pass every count threshold and still "
        "carry a positive deficit; gate model steps on deficit, not on counts",
    },
    caveats=(
        "in_sample_rmse is the residual ON the fit sample: an interpolation fit "
        "drives it to ~0 no matter how wrong the model is away from the sample. "
        "Predictive claims need predictive_rmse_loo or realized step `ratio` "
        "evidence; a huge `condition` or negative realized ratios OVERRIDE a "
        "tiny in-sample residual.",
        "predictive_rmse_loo is undefined when a class exactly interpolates the "
        "sample (m == p); a null there means 'no held-out evidence', not 'bad model'.",
        "A usable flag reports numerical credibility only. It cannot tell you that the "
        "model is a good description of the function outside the sampled region.",
    ),
)

DECISION_LOG = ObservationManual(
    tool_id="decision_log",
    summary="Bounded record of settled decisions: what ran, what was rejected, what it produced.",
    provenance=(),
    eager=False,
    fields={
        "total_decisions": "how many decisions the kernel has settled this run",
        "window": "how many of them the bounded in-memory record still holds",
        "rejected_decisions": "settled decisions whose record carries a rejected attempt",
        "by_tool": "settled-decision counts per tool",
        "recent": "the last few decisions: tool, validated parameters, purpose, "
        "decided_by, fallback_kind, rejected_attempts (source + clipped error), "
        "produced eval_ids, cache_hits, improved, ratio, radius transition",
        "last_rejected": "the most recent decision that carried a rejection, in full",
    },
    caveats=(
        "This is the DECISION stream, not the evaluation ledger: point coordinates "
        "and observed values live in the ledger views. Rationales and error texts "
        "are clipped; the window is bounded and old entries fall off.",
    ),
)

TRUST_REGION = ObservationManual(
    tool_id="trust_region",
    summary="Kernel-owned trust-region state, including the ratio test history.",
    provenance=(
        "conn-gould-toint-2000",
        "powell-2009-bobyqa",
        "larson-menickelly-wild-2019",
    ),
    eager=False,
    fields={
        "radius": "current sampling radius",
        "initial_radius": "radius at the start of the solve",
        "ratio_history": "recent values of rho = actual reduction / predicted reduction",
        "last_ratio": "rho for the most recent model step, or null if the last step was "
        "not a model step",
        "consecutive_successes": "model steps in a row with rho above the upper threshold",
        "consecutive_failures": "model steps in a row with rho below the lower threshold",
        "last_step_norm": "length of the last step, in radius units",
        "hit_boundary": "whether the last step reached the trust-region boundary",
        "thresholds": "the eta_low / eta_high / shrink / expand constants in force",
    },
    caveats=(
        "rho is computed by the kernel from its own fitted model. A tool cannot supply, "
        "influence, or fake it.",
    ),
)

DIRECTIONAL_EVIDENCE = ObservationManual(
    tool_id="directional_evidence",
    summary="Directional slopes and curvature estimated from pairs already in the ledger.",
    provenance=(
        "kelley-1999",
        "bortz-kelley-1998",
        "nocedal-wright-2006",
        "more-wild-2012-derivatives",
    ),
    eager=False,
    fields={
        "directions": "for each examined direction: the unit vector (bounded), the step "
        "length used and the one-sided secant slope. When an opposite collinear sample "
        "exists, also central_derivative and second_difference from unequal-spacing "
        "quadratic interpolation at the current incumbent, opposite_step and "
        "collinearity_residual. The nearest opposite sample is used, not the first in history",
        "center": "the current incumbent used as the difference center (bounded vector)",
        "center_value": "the observed value at that center; not an averaged or noise-free value",
        "pairing_rule": "the geometric selection and unequal-spacing interpolation rule",
        "collinearity_tolerance": "maximum norm of the sum of opposite unit directions; "
        "64 times floating-point epsilon, not an approximate-angle acceptance rule",
        "note": "limits of observed-value estimates; not derivative or noise certificates",
        "model_gradient_alignment": "cosine between the steepest observed secant "
        "direction and the negative fitted-model gradient",
        "best_observed_direction": "the direction with the steepest observed decrease",
        "successful_displacements": "rotation/direction evidence mechanically "
        "derived from the ledger: the raw unit displacements between successive "
        "incumbents (bounded), their step norms, `turn_cosines` between "
        "consecutive displacements (near 1: straight travel; consistently below "
        "1: a curving path), `latest_successful_unit_direction` (always the raw "
        "latest improving direction), and `coherent_tail` — the normalized "
        "RESULTANT (explicitly not a tangent estimate) of the latest run of "
        "displacements whose consecutive turn cosines stay positive, with its "
        "`length`, the `rule` that built it, and `resultant_max_axis_alignment` "
        "(near 1: travel is axis-aligned; near 1/sqrt(n): oblique — a direction "
        "no coordinate/axis poll basis represents). A reversal ends the tail: "
        "judge from the raw sequence, not from any average across it. Read "
        "this after a complete unsuccessful poll before choosing the next "
        "strategy",
    },
    caveats=(
        "These estimates reuse existing evaluations and cost nothing. A one-sided "
        "sample can report a secant slope without a two-sided estimate; a partial "
        "stencil never invents a missing evaluation. Non-finite estimates are omitted.",
        "Opposite directions must be numerically collinear. Both actual distances "
        "enter the formula; it is exact for a quadratic restricted to that line, "
        "not a certified derivative for a general or noisy function. Large steps, "
        "unequal spacing and noisy observations can reduce accuracy. Changing the "
        "incumbent rebuilds every offset around the new center.",
        "Floating-point rounding may conservatively remove a two-sided estimate even "
        "for an intended central stencil. The sample retains the first valid observation "
        "per off-center location, whereas the center uses the best observed incumbent "
        "value. This selection can bias estimates under noise; no averaging or "
        "uncertainty estimate is provided.",
    ),
)

DISPERSION = ObservationManual(
    tool_id="dispersion",
    summary="Coverage and diversity of the sampled set, in radius units.",
    provenance=(),
    eager=False,
    fields={
        "min_pairwise": "minimum pairwise distance among distinct points",
        "mean_pairwise": "mean pairwise distance",
        "fill_distance_proxy": "largest distance from a probe direction to its nearest "
        "sample, a coarse covering radius",
        "coordinate_coverage": "per-coordinate spread relative to the radius (bounded)",
        "duplicate_count": "distinct points versus ledger length",
    },
)

NOISE_EVIDENCE = ObservationManual(
    tool_id="noise_evidence",
    summary="What the history says about whether the objective is noisy. Usually: nothing.",
    provenance=(
        "kelley-1999",
        "bortz-kelley-1998",
        "more-wild-2011-noise",
        "more-wild-2012-derivatives",
    ),
    eager=False,
    fields={
        "repeat_count": "exactly repeated points found in the ledger",
        "repeat_disagreement": "largest value spread across repeats of one point, or null",
        "collinear_triples": "number of finite two-sided collinear triples around the "
        "current incumbent, using both actual distances even when spacing is unequal",
        "second_difference_scale": "median magnitude of the unequal-spacing "
        "quadratic curvature estimates over those triples; mixes curvature and "
        "observation noise and is not a noise-level estimate",
        "status": "one of 'insufficient_evidence', 'consistent_with_deterministic', "
        "'repeats_disagree'",
    },
    caveats=(
        "With evaluation caching on (objective_noise='none', or an explicit "
        "cache_evaluations=True), a re-proposed point is answered from the ledger and never "
        "re-evaluated, so replicate evidence cannot accumulate: expect "
        "'insufficient_evidence'. With caching off (the automatic setting for 'unknown' and "
        "'present'), re-proposing a point spends one evaluation and adds a genuine "
        "replicate; 'consistent_with_deterministic' then only means the repeats agreed.",
        "Curvature triples use the best observed incumbent value and the first valid "
        "observation per off-center location. This selection can bias them under noise; "
        "they do not separate curvature from noise or estimate uncertainty.",
    ),
)

COVARIANCE_STATE = ObservationManual(
    tool_id="covariance_state",
    summary="Kernel-derived covariance/subspace estimate over the best points so far.",
    provenance=(
        "hansen-ostermeier-2001",
        "hansen-2016-tutorial",
        "ros-hansen-2008-sepcma",
        "nomura-2021-warm-starting-cmaes",
        "hansen-2010-bbob-comparison",
    ),
    eager=False,
    fields={
        "sample_count": "distinct valid points available to the estimator",
        "effective_sample_size": "1 / sum of squared recombination weights",
        "shrinkage": "weight given to the identity; 1 means no shape information",
        "condition": "ratio of largest to smallest axis variance",
        "axis_scales": "per-axis standard deviations of the normalised shape (bounded)",
        "principal_axis": "the highest-variance axis (bounded)",
        "mean": "weighted recombination mean of the selected points (bounded)",
        "reliable": "false whenever the effective sample size does not exceed the dimension",
    },
    caveats=(
        "Recomputed from the ledger every decision; there is no evolution path and no "
        "state carried between decisions, so this is weaker than a full CMA-ES covariance.",
        "Under a 50-evaluation budget 'reliable' is normally false in dimension above "
        "about four. Treat an unreliable shape as isotropic.",
        "The covariance learning horizon of CMA-ES is about n^2/mu_eff generations, so "
        "one time constant costs roughly 28 evaluations at n=2 but about 280 at n=10. "
        "At 50 evaluations there is not enough data for covariance adaptation to pay off.",
    ),
)

GEOMETRY_DEBT = ObservationManual(
    tool_id="geometry_debt",
    summary=(
        "How far the nearest fit sample is from determining a model class, "
        "in model-basis terms: rank, deficit, and what one repair could gain."
    ),
    provenance=(
        "conn-scheinberg-vicente-2008-geometry",
        "conn-scheinberg-vicente-2009",
        "larson-menickelly-wild-2019",
    ),
    eager=False,
    fields={
        "model_class": "which class the debt is measured against",
        "points_used": "how many nearest points the fit would actually see",
        "parameter_count": "coefficients the class needs",
        "rank": "numerical rank of the design matrix the fit will see",
        "deficit": "independent rows still missing (parameter_count - rank, "
        "never negative). Zero deficit does not imply a usable fit; see "
        "condition and well_poised",
        "condition": "condition number of the design, or null when undefined",
        "well_poised": "deficit zero AND a usable condition number",
        "classes": "the same measurements for every admissible model class, so "
        "a decision can compare what each would still cost",
    },
    caveats=(
        "A sample can satisfy every COUNT threshold and still carry a positive "
        "deficit: enough points is not the same as enough independent "
        "directions.",
        "This is measured on the CURRENT ledger. It states what is missing, "
        "not where to put a point -- and it spends no evaluations to say so.",
        "Rank is numerical, computed against a tolerance, so it can move by one "
        "near that tolerance without any point having changed meaningfully.",
    ),
)

OBSERVATION_MANUALS: tuple[ObservationManual, ...] = (
    PROGRESS,
    DECISION_LOG,
    HISTORY_DIGEST,
    GEOMETRY,
    LOCAL_MODEL,
    TRUST_REGION,
    DIRECTIONAL_EVIDENCE,
    DISPERSION,
    NOISE_EVIDENCE,
    COVARIANCE_STATE,
    GEOMETRY_DEBT,
)


# =====================================================================
# Local-model capabilities
# =====================================================================

MODEL_STEP = ToolManual(
    tool_id="model_step",
    category="local-model",
    summary=(
        "Fit a local polynomial `model` around the incumbent and take a `step` that "
        "minimises it inside the trust region, capped by `radius_fraction`."
    ),
    provenance=(
        "conn-scheinberg-vicente-2009",
        "conn-gould-toint-2000",
        "powell-2002-uobyqa",
        "powell-2003-diagonal",
        "powell-2004-frobenius",
        "larson-menickelly-wild-2019",
        "nocedal-wright-2006",
    ),
    equations=(
        "m(x_best + s) = f_best + g^T s + 1/2 s^T H s",
        "step: minimise m over ||s|| <= radius_fraction * delta (exact eigenvalue solve)",
        "coefficients: linear n+1, diagonal quadratic 2n+1, full quadratic (n+1)(n+2)/2",
        "kernel ratio test: rho = (f(x_best) - f(x_best+s)) / (m(x_best) - m(x_best+s))",
    ),
    use_cases=(
        "the local model is credible and you want the largest reduction it predicts",
        "curvature evidence exists and a plain descent direction keeps overshooting",
        "you are in a narrow valley where the gradient direction alone is a poor step",
    ),
    regime=_SMALL_BUDGET,
    preconditions=(
        "at least dimension+2 distinct valid points exist",
        "the requested model class is reported usable, or 'auto' is used",
    ),
    requires_observations=("local_model", "geometry", "trust_region"),
    parameters=(
        ParamSpec(
            name="model",
            kind="choice",
            description="Model class to fit. 'auto' takes the richest credible class.",
            choices=("auto", "linear", "diagonal_quadratic", "quadratic"),
            default="auto",
            freedom="choice",
        ),
        ParamSpec(
            name="step",
            kind="choice",
            description=(
                "How to move inside the trust region: 'trust_region' minimises the model "
                "exactly, 'cauchy' goes down the model gradient to the boundary, "
                "'gradient' is a plain normalised descent step."
            ),
            choices=("trust_region", "cauchy", "gradient"),
            default="trust_region",
            freedom="choice",
        ),
        ParamSpec(
            name="radius_fraction",
            kind="number",
            description="Fraction of the current radius to use as the step-length cap.",
            minimum=0.1,
            maximum=1.0,
            default=1.0,
            freedom="scalar",
        ),
        ParamSpec(
            name="ridge",
            kind="number",
            description=(
                "Relative Tikhonov regularisation on the fit. Raise it when the sample is "
                "underdetermined or ill-conditioned; it biases the model toward smaller "
                "coefficients."
            ),
            minimum=0.0,
            maximum=0.01,
            default=1e-8,
            freedom="scalar",
        ),
        ParamSpec(
            name="sample",
            kind="choice",
            description=(
                "Which points to fit: 'minimal' uses exactly as many nearest points as the "
                "class needs (interpolation), 'balanced' adds a margin, 'wide' fits a "
                "regression over more points and is more robust to a rough function."
            ),
            choices=("minimal", "balanced", "wide"),
            default="minimal",
            freedom="choice",
        ),
    ),
    degrees_of_freedom=(
        "model class, step geometry inside the region, step-length cap, regularisation "
        "strength, and interpolation-versus-regression sample width"
    ),
    output_kind="point",
    max_batch=1,
    budget_cost="exactly one objective evaluation",
    determinism="deterministic given the ledger and parameters; uses no randomness",
    rng_scope="none",
    validation=(
        "parameters are schema-checked before the tool runs",
        "the produced point is re-checked for shape, finiteness and the step-norm guard",
    ),
    safeguards=(
        "a non-finite or zero step falls back to a normalised descent step",
        "the step length is capped at radius_fraction times the current radius",
        "an unusable fit raises rather than returning a fabricated direction",
    ),
    success_signal=(
        "the ratio rho reported by `trust_region` on the next decision is above "
        "the upper threshold. What the radius then does depends on WHERE the step "
        "landed: a high-ratio step that reached the trust-region BOUNDARY expands "
        "the radius, while a high-ratio step that stopped in the INTERIOR HOLDs it "
        "— the value improved, but a step that never tested the edge of the region "
        "gives no evidence that a larger region is safe"
    ),
    failure_modes=(
        "a confident step from an ill-poised sample: the model interpolates the points and "
        "is still wrong between them — check `geometry.poisedness_proxy` first",
        "requesting 'quadratic' when the sample is far smaller than (n+1)(n+2)/2, which "
        "yields a heavily regularised and largely invented Hessian",
        "repeated low rho, which shrinks the radius toward the stopping threshold",
    ),
    fallback=(
        "raises when no usable model exists; the call is then refused as a precondition "
        "error and spends nothing"
    ),
    interactions=(
        "this is the only tool whose outcome is scored by the trust-region ratio "
        "test. This solver's REGISTERED radius contract for a scored model step: "
        "rho above the upper threshold AND boundary contact expands "
        "(`ratio_high_boundary`); rho above the upper threshold in the interior "
        "holds (`ratio_high_interior`); rho between the thresholds holds "
        "(`ratio_acceptable`); rho below the lower threshold shrinks "
        "(`ratio_low`), except that an uncertified model holds instead "
        "(`ratio_low_uncertified_hold`) because a bad step from an untrustworthy "
        "model is evidence about the model rather than about the region. "
        "Direct-search and other non-model actions are NOT ratio-scored and follow "
        "their own registered rule — improvement expands, no improvement shrinks, "
        "with documented holds — so this tool is not the only way the radius grows. "
        "Every settled action reports `scale_progress`, this solver's registered "
        "scale state afterwards: a run of `ratio_high_interior` steps is visible "
        "there as `decisions_since_scale_change` rising while `radius_now` stays "
        "put. `last_model_step_was_interior` is a boolean ONLY when the kernel "
        "actually measured the step against the region — a model action whose "
        "first candidate spent a FRESH objective evaluation that returned a "
        "valid value with a usable model — and is null otherwise: non-model "
        "actions, decisions that evaluated nothing, cache hits (which spend and "
        "measure nothing), invalid evaluations, and steps with no usable model. "
        "Null means unmeasured, never interior. It is a report of state, not a "
        "directive: what to do about it remains the caller's choice"
    ),
    good_examples=(
        Example(
            {"model": "auto", "step": "trust_region", "radius_fraction": 1.0},
            "the usual credible-model step: let the kernel pick the richest class the "
            "sample supports and minimise it over the whole region",
        ),
        Example(
            {"model": "linear", "step": "cauchy", "radius_fraction": 0.5},
            "curvature evidence is thin, so take a conservative descent step and keep the "
            "sample near the incumbent",
        ),
        Example(
            {"model": "quadratic", "ridge": 0.001, "sample": "wide"},
            "many points but a rough surface: regularise and fit a regression rather than "
            "interpolating noise",
        ),
    ),
    bad_examples=(
        Example(
            {"model": "quadratic", "sample": "minimal"},
            "immediately after a restart, when far fewer than (n+1)(n+2)/2 points exist — "
            "build geometry first",
        ),
        Example(
            {"radius_fraction": 0.1},
            "as a habit: it shrinks progress to a crawl and starves the ratio test of the "
            "boundary contact needed to expand the radius",
        ),
    ),
)

GEOMETRY_REPAIR = ToolManual(
    tool_id="geometry_repair",
    category="local-model",
    summary=(
        "Spend an evaluation to make the sample set support a model, by sampling where the "
        "current set carries the least information."
    ),
    provenance=(
        "conn-scheinberg-vicente-2008-geometry",
        "conn-scheinberg-vicente-2008-underdetermined",
        "conn-scheinberg-vicente-2009",
        "ragonneau-zhang-2024-interpolation-set",
        "larson-menickelly-wild-2019",
    ),
    equations=(
        "weak direction: the right singular vector of the normalised displacement matrix "
        "with the smallest singular value",
        "max_min_distance: choose the candidate maximising the distance to the nearest "
        "existing sample",
        "lagrange: choose the candidate whose polynomial feature row has the largest "
        "component orthogonal to the span of the NEAREST FIT SAMPLE — the subset the "
        "kernel's fit will actually use; a candidate with nonzero residual provably "
        "raises that design's rank. Falls back to the whole distinct set only when "
        "the fit sample is already full-rank",
    ),
    use_cases=(
        "the affine rank is below the dimension, or the poisedness proxy is near zero",
        "a model step just produced a very low rho and you suspect the model, not the step",
        "the sample has collapsed onto a line or a narrow cone after several shrinks",
    ),
    regime=_SMALL_BUDGET,
    preconditions=("at least one valid evaluation exists",),
    requires_observations=("geometry", "local_model"),
    parameters=(
        ParamSpec(
            name="strategy",
            kind="choice",
            description=(
                "How to pick the direction: 'weak_direction' fills the least-represented "
                "axis, 'max_min_distance' maximises separation from existing points, "
                "'lagrange' maximises the new point's independent contribution to the "
                "chosen model basis."
            ),
            choices=("weak_direction", "max_min_distance", "lagrange"),
            default="lagrange",
            freedom="choice",
        ),
        ParamSpec(
            name="model",
            kind="choice",
            description="Model basis the repair should serve.",
            choices=("auto", "linear", "diagonal_quadratic", "quadratic"),
            default="auto",
            freedom="choice",
        ),
        ParamSpec(
            name="length",
            kind="number",
            description="Distance from the incumbent, in radius units.",
            minimum=0.25,
            maximum=2.0,
            default=1.0,
            freedom="scalar",
        ),
        ParamSpec(
            name="count",
            kind="integer",
            description="How many geometry points to place this decision.",
            minimum=1,
            maximum=2,
            default=1,
            freedom="count",
        ),
        ParamSpec(
            name="sign",
            kind="choice",
            description="Which side of the direction to sample.",
            choices=("positive", "negative", "both"),
            default="positive",
            freedom="choice",
        ),
    ),
    degrees_of_freedom=(
        "repair strategy, target model basis, distance from the incumbent, how many points "
        "to spend, and which side of the direction to take"
    ),
    output_kind="batch",
    max_batch=2,
    budget_cost=(
        "one evaluation per requested point; truncated to the remaining budget, and a "
        "duplicate is answered from cache and costs nothing"
    ),
    determinism=(
        "deterministic for 'weak_direction'; 'max_min_distance' and 'lagrange' search a "
        "candidate set that includes scoped random directions"
    ),
    rng_scope="the per-decision proposal channel; identical seeds reproduce the candidates",
    validation=(
        "each point is validated independently; if any fails, the whole batch is rejected",
    ),
    safeguards=(
        "falls back to a coordinate direction when the geometry diagnostic is degenerate",
        "'both' with count 1 takes the positive side only",
    ),
    success_signal=(
        "on the next decision `local_model.fit_sample` shows a smaller deficit (and "
        "`geometry.affine_rank`/`poisedness_proxy` rise), and the model class you "
        "want becomes usable"
    ),
    failure_modes=(
        "repairing a direction that is already well represented, which spends evaluations "
        "for nothing",
        "confusing a small radius with bad geometry: after several shrinks the sample can "
        "be perfectly poised and simply small",
        "repairing repeatedly instead of stepping, which stalls progress at a fixed value",
    ),
    fallback="a coordinate-direction point at the requested length",
    interactions=(
        "classified by the kernel as a geometry move: it holds the radius instead of "
        "shrinking it on no improvement, and it is never scored by the ratio test"
    ),
    good_examples=(
        Example(
            {"strategy": "lagrange", "model": "quadratic", "count": 2},
            "you want a quadratic model and the sample is two points short of supporting it",
        ),
        Example(
            {"strategy": "weak_direction", "length": 1.0},
            "affine rank is below the dimension: fill the missing direction",
        ),
    ),
    bad_examples=(
        Example(
            {"strategy": "weak_direction", "count": 2, "sign": "both"},
            "when poisedness is already near 1 — there is no weak direction to fill",
        ),
    ),
)


# =====================================================================
# Direct-search capabilities
# =====================================================================

DIRECTION_STEP = ToolManual(
    tool_id="direction_step",
    category="direct-search",
    summary=(
        "Step along a direction you choose — given explicitly or named from solver state — "
        "with a step `length` in radius units."
    ),
    provenance=(
        "kolda-lewis-torczon-2003",
        "torczon-1997",
        "audet-hare-2017",
        "conn-scheinberg-vicente-2009",
    ),
    equations=(
        "x_new = x_best + length * delta * u / ||u||",
        "the kernel normalises u; the agent never controls the raw magnitude",
    ),
    use_cases=(
        "you have a specific hypothesis about a promising direction",
        "you want to continue along a direction that just worked, at a longer step",
        "you want to probe the model gradient without committing to a full model step",
    ),
    regime=_SMALL_BUDGET,
    preconditions=(
        "'custom' requires a `direction` vector of exactly the problem dimension with a "
        "nonzero norm",
        "'model_descent' requires a usable local model",
        "'last_successful_step' requires at least one improving step in the history",
    ),
    requires_observations=("local_model", "geometry", "directional_evidence"),
    parameters=(
        ParamSpec(
            name="reference",
            kind="choice",
            description=(
                "Where the direction comes from: an explicit vector, the model's "
                "steepest-DESCENT direction (already pointing downhill under the model "
                "— no extra negation needed), the last step that improved the "
                "incumbent, the least-represented geometry axis, or the "
                "highest-variance covariance axis."
            ),
            choices=(
                "custom",
                "model_descent",
                "last_successful_step",
                "weak_geometry_axis",
                "principal_axis",
            ),
            default="model_descent",
            freedom="choice",
        ),
        ParamSpec(
            name="direction",
            kind="vector",
            description=(
                "The direction. Required when reference is 'custom', and REJECTED "
                "with any other reference so the source of the direction is "
                "unambiguous. Any nonzero vector of exactly the problem dimension; "
                "the kernel normalises it, so only its orientation matters."
            ),
            min_items=1,
            freedom="vector",
        ),
        ParamSpec(
            name="length",
            kind="number",
            description=(
                "Step length as a multiple of the CURRENT radius: the "
                "physical step is length * radius_now, so the same value "
                "means different distances at different times. The radius "
                "is shared kernel state and moves on every action — it "
                "EXPANDS after an improvement and SHRINKS after a failure "
                "— so repeating a length after a success takes a longer "
                "physical step than the one that just worked. The result's "
                "`realized_step` reports the displacement actually taken "
                "and the radius before and after."
            ),
            minimum=0.05,
            maximum=4.0,
            default=1.0,
            freedom="scalar",
        ),
        ParamSpec(
            name="sign",
            kind="choice",
            description=(
                "Take the named direction as given ('positive') or reversed "
                "('negative'). 'model_descent' already points downhill: "
                "sign='negative' turns it into ASCENT and is almost never "
                "what you want."
            ),
            choices=("positive", "negative"),
            default="positive",
            freedom="choice",
        ),
    ),
    degrees_of_freedom=(
        "a full n-dimensional direction (orientation only — the kernel owns normalisation "
        "and scaling), the step length in radius units, and the sign"
    ),
    output_kind="point",
    max_batch=1,
    budget_cost="exactly one objective evaluation",
    determinism="deterministic given the ledger and parameters",
    rng_scope="none",
    validation=(
        "the direction length must equal the problem dimension and be finite and nonzero",
        "the resulting point is re-checked against the step-norm guard",
    ),
    safeguards=(
        "the direction is normalised before scaling, so an enormous input vector cannot "
        "produce an enormous step",
        "a zero or non-finite direction raises rather than silently defaulting",
    ),
    success_signal="the evaluated value improves on the incumbent",
    failure_modes=(
        "a long step along a stale direction — the surface may have curved since",
        "using 'custom' as a disguised free point: this tool is for directions, and its "
        "length is always relative to the kernel-owned radius",
        "repeating a length multiplier and expecting the same PHYSICAL step: an "
        "improvement EXPANDS the shared radius, so the identical parameters take a "
        "longer step next time — a frequent overshoot, and the reason "
        "'last_successful_step' at an unchanged length can fly past the point that "
        "just worked; check `realized_step.displacement_norm` and "
        "`realized_step.radius_before`, and lower `length` to keep the distance",
    ),
    fallback="raises when the named reference is unavailable; the call is then refused as a "
    "precondition error and spends nothing",
    interactions=(
        "not a model step, so it is not scored by the ratio test. It still moves the "
        "SHARED radius under the standard rule: improvement EXPANDS it, no improvement "
        "SHRINKS it. Because `length` multiplies the current radius, that update "
        "changes the PHYSICAL step of every later length-based action — the kernel "
        "reports the realized displacement, its norm, and the radius before and after "
        "in `realized_step`"
    ),
    good_examples=(
        Example(
            {"reference": "last_successful_step", "length": 2.0},
            "the previous step improved and the model is not credible enough for a model "
            "step: extend the same direction",
        ),
        Example(
            {"reference": "custom", "direction": [1.0, -1.0], "length": 0.5},
            "the diagnostics suggest a valley along a diagonal that no basis direction "
            "captures",
        ),
    ),
    bad_examples=(
        Example(
            {"reference": "custom", "direction": [0.0, 0.0]},
            "a zero direction is rejected; it is not a way to re-evaluate the incumbent",
        ),
        Example(
            {"reference": "model_descent", "length": 4.0},
            "a maximal step along a descent direction with no curvature evidence usually "
            "overshoots and wastes the evaluation",
        ),
        Example(
            {"reference": "model_descent", "sign": "negative"},
            "model_descent already points downhill; reversing it steps UPHILL under "
            "the model",
        ),
    ),
    conditional_requirements=(
        # Source-of-direction contract, enforced identically by the
        # provider-facing schema and the internal shape validator.
        ConditionalRequirement("reference", "custom", "direction"),
    ),
)

POLL_SET = ToolManual(
    tool_id="poll_set",
    category="direct-search",
    summary=(
        "Evaluate `count` poll directions drawn from a chosen `basis` — the "
        "classical direct-search move."
    ),
    provenance=(
        "torczon-1997",
        "audet-dennis-2003-gps",
        "audet-dennis-2006-mads",
        "abramson-2009-orthomads",
        "kolda-lewis-torczon-2003",
        "davis-1954",
        "audet-2011-positive-basis",
        "coope-price-2002",
        "regis-2016",
    ),
    equations=(
        "maximal positive basis {+e_1..+e_n, -e_1..-e_n}: 2n directions",
        "minimal positive basis {e_1..e_n, -sum e_i / ||.||}: n+1 directions",
        "orthogonal basis via the Householder reflection I - 2 q q^T for a unit q",
        "a positive spanning set guarantees a descent direction exists in the set unless "
        "the incumbent is stationary",
    ),
    use_cases=(
        "models are not credible and you want a guarantee rather than an extrapolation",
        "the trajectory is stagnant and you want to establish whether the incumbent is "
        "locally a minimum",
        "you want cheap, structured coverage of several directions in one decision",
    ),
    regime=_SMALL_BUDGET,
    preconditions=("at least one valid evaluation exists",),
    requires_observations=("geometry", "progress", "local_model"),
    parameters=(
        ParamSpec(
            name="basis",
            kind="choice",
            description=(
                "Direction family: 'coordinate' polls axes, 'maximal_positive' uses both "
                "signs of every axis, 'minimal_positive' is the n+1 simplex basis, "
                "'orthogonal_random' is a scoped random orthonormal frame, 'model_aligned' "
                "orders the model Hessian eigenvectors from least to most curvature."
            ),
            choices=(
                "coordinate",
                "maximal_positive",
                "minimal_positive",
                "orthogonal_random",
                "model_aligned",
            ),
            default="maximal_positive",
            freedom="choice",
        ),
        ParamSpec(
            name="count",
            kind="integer",
            description="How many directions from that basis to evaluate this decision.",
            minimum=1,
            maximum=3,
            default=2,
            freedom="count",
        ),
        ParamSpec(
            name="length",
            kind="number",
            description="Poll step length as a multiple of the current radius.",
            minimum=0.1,
            maximum=2.0,
            default=1.0,
            freedom="scalar",
        ),
        ParamSpec(
            name="start_index",
            kind="integer",
            description=(
                "Rotate the basis so polling does not always start on axis 0; "
                "the kernel takes it modulo the basis size."
            ),
            minimum=0,
            default=0,
            freedom="scalar",
        ),
    ),
    degrees_of_freedom=(
        "poll basis and therefore the geometry of the move, how many directions to spend, "
        "the poll radius, and where in the basis to start"
    ),
    output_kind="batch",
    max_batch=3,
    budget_cost=(
        "one evaluation per direction, up to `count`; truncated to the remaining budget"
    ),
    determinism=(
        "deterministic for every basis except 'orthogonal_random', which draws one scoped "
        "unit vector and derives the whole frame from it"
    ),
    rng_scope="the per-decision proposal channel",
    validation=("every point is validated; any failure rejects the whole batch",),
    safeguards=(
        "a degenerate model falls back to the maximal positive basis for "
        "'model_aligned' (the realized basis is reported as `basis_realized`)",
        "count is clipped to the number of directions the basis actually has",
        "the KERNEL owns the sweep: a partial unsuccessful poll freezes the "
        "center, radius, and basis as an active sweep (visible in the "
        "`trust_region` diagnostic) and HOLDS the radius; repeating the same "
        "basis and length continues the sweep — the kernel supplies the "
        "remaining directions automatically",
        "the result's kernel-computed `poll_sweep` block is the recorded "
        "truth: `covered_indices` (valid values only), "
        "`directions_remaining`, `full_basis_evaluated`, "
        "`complete_unsuccessful_poll`, `positive_spanning_evaluated` "
        "(geometry), and `no_descent_evidence` (complete AND unsuccessful "
        "AND positively spanning); a complete unsuccessful poll "
        "additionally carries `evidence_scope` (what exactly was shown: "
        "these basis directions, this finite length — nothing else) and "
        "`post_no_descent_options` (ways forward, listed without the "
        "kernel choosing one)",
    ),
    success_signal=(
        "at least one polled direction improves the incumbent (this "
        "invalidates the sweep — the center moved); otherwise "
        "`no_descent_evidence: true` states only that NONE of the "
        "evaluated basis directions descends at the polled length — "
        "basis- and scale-specific evidence, not generic stationarity: an "
        "improving direction may lie between the basis vectors (see "
        "`directional_evidence.successful_displacements`) or at another "
        "scale. The kernel shrinks the radius, the classical refinement"
    ),
    failure_modes=(
        "treating a PARTIAL poll as convergence evidence: with count <= 3 a "
        "2n maximal basis cannot complete in one call above dimension 1 — "
        "keep repeating the same basis and length until "
        "`directions_remaining` is 0 and read `no_descent_evidence`",
        "changing basis or length mid-sweep, or interleaving another action: "
        "the sweep is invalidated and the evaluations spent on it no longer "
        "add up to spanning evidence",
        "polling at a length far below the scale on which the function varies",
    ),
    fallback="a single coordinate poll at the requested length",
    interactions=(
        "not scored by the ratio test. Radius semantics: partial "
        "unsuccessful poll of an active sweep -> radius HELD "
        "(`poll_sweep_incomplete_hold`); COMPLETE unsuccessful sweep of a "
        "kernel-VERIFIED positive-spanning basis -> radius shrinks "
        "(`poll_complete_no_descent`, the classical direct-search "
        "refinement); a complete unsuccessful NON-spanning basis (e.g. "
        "coordinate) -> radius HELD (`poll_nonspanning_hold`) because "
        "nothing was proven about untried directions; a sweep whose "
        "remaining directions all returned invalid values ends blocked "
        "(`blocked_by_invalid` with `invalid_indices`) with an audited "
        "hold — change the length or strategy, the kernel will not "
        "re-evaluate known-invalid directions; any improvement -> standard "
        "improvement handling and the sweep ends"
    ),
    good_examples=(
        Example(
            {"basis": "maximal_positive", "count": 3, "length": 1.0},
            "stagnation with an untrustworthy model: start a positive-basis "
            "sweep (in 2D this covers 3 of 4 directions; repeat the call to "
            "finish the sweep and obtain no_descent_evidence)",
        ),
        Example(
            {"basis": "model_aligned", "count": 2, "length": 1.5},
            "a valley is suspected: poll the two lowest-curvature model axes further out",
        ),
    ),
    bad_examples=(
        Example(
            {"basis": "coordinate", "count": 1, "length": 0.1},
            "a single tiny axis step gathers almost no information and still costs a full "
            "evaluation",
        ),
    ),
)


# =====================================================================
# Stochastic zeroth-order / evolution-strategy capabilities
# =====================================================================

STOCHASTIC_PROBE = ToolManual(
    tool_id="stochastic_probe",
    category="stochastic-zo-es",
    summary=(
        "Sample one to three random points around the incumbent from a distribution and "
        "shape you choose."
    ),
    provenance=(
        "nesterov-spokoiny-2017",
        "berahas-2022-gradient-approximations",
        "ghadimi-lan-2013",
        "flaxman-2005",
        "duchi-2015",
        "salimans-2017",
        "maggiar-2018",
    ),
    equations=(
        "gaussian: x_new = x_best + scale * delta * u, u ~ N(0, S)",
        "uniform_sphere: u drawn uniformly on the unit sphere, then scaled",
        "smoothed objective F(x) = E_u[f(x + sigma u)] with "
        "grad F(x) = (1/sigma) E_u[f(x + sigma u) u]",
        "the smoothing estimator's variance carries an explicit (n+2)(n+4) dimension "
        "factor, which is why it is weak evidence in high dimension at small sample counts",
    ),
    use_cases=(
        "structured moves have stalled and you want an unbiased look around the incumbent",
        "you suspect the local model is trapped in a feature the sample cannot see",
        "you want to add spread to a sample that has collapsed, without a full restart",
    ),
    regime=Regime(
        dimensions="any n (no cap), but the estimator degrades quickly with dimension",
        noise=_DETERMINISTIC_DESIGN,
        budget="small budgets; at 50 evaluations spend these sparingly",
    ),
    preconditions=("at least one valid evaluation exists",),
    requires_observations=("progress", "dispersion", "covariance_state"),
    parameters=(
        ParamSpec(
            name="distribution",
            kind="choice",
            description=(
                "Sampling law: 'gaussian' concentrates near the incumbent with unbounded "
                "tails, 'uniform_sphere' puts every point at exactly the chosen radius, "
                "'uniform_ball' fills the interior."
            ),
            choices=("gaussian", "uniform_sphere", "uniform_ball"),
            default="gaussian",
            freedom="choice",
        ),
        ParamSpec(
            name="scale",
            kind="number",
            description="Sampling scale as a multiple of the current radius.",
            minimum=0.05,
            maximum=5.0,
            default=1.0,
            freedom="scalar",
        ),
        ParamSpec(
            name="count",
            kind="integer",
            description="How many points to draw this decision.",
            minimum=1,
            maximum=3,
            default=1,
            freedom="count",
        ),
        ParamSpec(
            name="anisotropy",
            kind="choice",
            description=(
                "Shape of the draw: 'isotropic' is a plain sphere, 'model_scaled' stretches "
                "along low-curvature model axes, 'covariance' uses the kernel's shrunk "
                "covariance estimate. The latter two silently reduce to isotropic when the "
                "supporting evidence is not credible."
            ),
            choices=("isotropic", "model_scaled", "covariance"),
            default="isotropic",
            freedom="choice",
        ),
        ParamSpec(
            name="subspace",
            kind="choice",
            description=(
                "Restrict the draw to a low-dimensional subspace: 'full' uses all "
                "coordinates, 'principal_2' uses the two highest-variance covariance "
                "axes, 'model_low_curvature' uses the two flattest model directions. "
                "Each supplies its own frame, and falls back to 'full' when the "
                "evidence for that frame is missing. Has no effect below dimension 3."
            ),
            choices=("full", "principal_2", "model_low_curvature"),
            default="full",
            freedom="choice",
        ),
    ),
    degrees_of_freedom=(
        "sampling law, scale, how many draws to spend, the covariance shape used to "
        "stretch the draw, and an optional low-dimensional subspace restriction"
    ),
    output_kind="batch",
    max_batch=3,
    budget_cost="one evaluation per drawn point, truncated to the remaining budget",
    determinism=(
        "stochastic, but reproducible: the draw is a pure function of the scoped child "
        "generator, which is derived from the run seed and the decision index"
    ),
    rng_scope="the per-decision proposal channel",
    validation=("every drawn point is validated; any failure rejects the whole batch",),
    safeguards=(
        "anisotropic shapes fall back to isotropic when the covariance estimate reports "
        "itself unreliable or the model has no usable curvature",
        "a subspace restriction falls back to the full space when the frame it is "
        "defined in has no supporting evidence; the annotations record which applied",
        "the scale is clipped to the schema bounds and the step-norm guard still applies",
    ),
    success_signal="a drawn point improves the incumbent, or clearly bounds a direction",
    failure_modes=(
        "using random draws as a substitute for a model: in the 50-evaluation regime the "
        "measured cost of replacing model steps with random probes is severe",
        "trusting an anisotropic shape that the data cannot support — check "
        "`covariance_state.reliable` first",
        "large scales that leave the region where the diagnostics were computed",
    ),
    fallback="an isotropic gaussian draw at the requested scale",
    interactions=(
        "not scored by the ratio test; an unsuccessful draw shrinks the radius under the "
        "standard rule"
    ),
    good_examples=(
        Example(
            {"distribution": "uniform_sphere", "count": 2, "scale": 1.0},
            "stagnant with a credible-but-unhelpful model: two points at exactly the "
            "radius sample the sphere without wasting draws on the interior",
        ),
        Example(
            {"anisotropy": "covariance", "count": 3, "scale": 0.75},
            "the covariance estimate reports itself reliable and the valley is clearly "
            "anisotropic",
        ),
    ),
    bad_examples=(
        Example(
            {"distribution": "gaussian", "count": 3, "scale": 5.0},
            "three maximal-scale draws is a third of a 50-evaluation budget spent on noise",
        ),
        Example(
            {"anisotropy": "covariance"},
            "when `covariance_state.reliable` is false — the shape is mostly the identity "
            "and the choice buys nothing",
        ),
    ),
)

ES_SAMPLE = ToolManual(
    tool_id="es_sample",
    category="stochastic-zo-es",
    summary=(
        "Draw offspring from a weighted-recombination distribution over the best points "
        "seen so far — the rank-mu ingredient of CMA-ES, without an evolution path."
    ),
    provenance=(
        "hansen-ostermeier-2001",
        "hansen-2016-tutorial",
        "wierstra-2014-nes",
        "ollivier-2017-igo",
        "ros-hansen-2008-sepcma",
        "jastrebski-arnold-2006",
        "auger-hansen-2005-ipop",
        "nomura-2021-warm-starting-cmaes",
        "hansen-2010-bbob-comparison",
    ),
    equations=(
        "recombination weights w_i proportional to ln(mu + 1/2) - ln i, normalised",
        "mean m = sum_i w_i x_(i), over the best mu distinct points",
        "rank-mu shape C = sum_i w_i (x_(i) - m)(x_(i) - m)^T, then shrunk toward the "
        "identity by a factor driven by the effective sample size",
        "offspring x = m + sigma * delta * B diag(d) z, z ~ N(0, I)",
        "effective sample size mu_eff = 1 / sum_i w_i^2",
    ),
    use_cases=(
        "the sample has clear anisotropic structure and enough points to estimate it",
        "you want a population-style move whose centre is the weighted best, not the "
        "single incumbent",
    ),
    regime=Regime(
        dimensions="any n (no cap), but the shape estimate is only credible in low dimension",
        noise=_DETERMINISTIC_DESIGN,
        budget="honestly out of regime below roughly 100 evaluations per dimension",
    ),
    preconditions=(
        "at least dimension+2 distinct valid points exist",
        "read `covariance_state` and check `reliable` before relying on the shape",
    ),
    requires_observations=("covariance_state", "history_digest", "progress"),
    parameters=(
        ParamSpec(
            name="count",
            kind="integer",
            description="Number of offspring to evaluate this decision.",
            minimum=1,
            maximum=3,
            default=2,
            freedom="count",
        ),
        ParamSpec(
            name="sigma",
            kind="number",
            description="Step-size multiplier applied to the current radius.",
            minimum=0.25,
            maximum=4.0,
            default=1.0,
            freedom="scalar",
        ),
        ParamSpec(
            name="mean",
            kind="choice",
            description=(
                "Distribution centre: the incumbent, or the weighted recombination mean of "
                "the best points."
            ),
            choices=("incumbent", "weighted_recombination"),
            default="weighted_recombination",
            freedom="choice",
        ),
        ParamSpec(
            name="covariance",
            kind="choice",
            description=(
                "Shape: the full shrunk estimate, its diagonal only (the separable variant, "
                "which needs far less data), or the identity."
            ),
            choices=("estimated", "diagonal", "identity"),
            default="diagonal",
            freedom="choice",
        ),
    ),
    degrees_of_freedom=(
        "population size for this decision, step-size multiplier, the distribution centre, "
        "and how much covariance structure to trust"
    ),
    output_kind="batch",
    max_batch=3,
    budget_cost="one evaluation per offspring, truncated to the remaining budget",
    determinism="stochastic; reproducible from the scoped child generator",
    rng_scope="the per-decision proposal channel",
    validation=("every offspring is validated; any failure rejects the whole batch",),
    safeguards=(
        "the covariance is recomputed from the immutable ledger each decision and shrunk "
        "toward the identity by an amount driven by the effective sample size",
        "'estimated' degrades to 'diagonal' when the estimate reports itself unreliable",
    ),
    success_signal="an offspring improves the incumbent and the shape condition rises",
    failure_modes=(
        "the headline risk: covariance adaptation needs about n^2/mu_eff generations to "
        "take effect. One time constant costs roughly 28 evaluations at n=2 and about 280 "
        "at n=10, so under a 50-evaluation budget this tool usually spends evaluations on "
        "a shape it never gets to exploit",
        "using 'estimated' in dimension above about four with a handful of points, which "
        "fits noise rather than structure",
        "treating this as a restart mechanism: it samples around the current best set and "
        "does not escape a basin",
    ),
    fallback="an isotropic draw centred on the incumbent",
    interactions=(
        "not scored by the ratio test; the covariance estimate is kernel-owned and derived "
        "from the ledger, so this tool cannot steer persistent state"
    ),
    good_examples=(
        Example(
            {"count": 2, "covariance": "diagonal", "sigma": 1.0},
            "low dimension, a dozen or more points, and a visibly axis-aligned valley",
        ),
    ),
    bad_examples=(
        Example(
            {"count": 3, "covariance": "estimated", "sigma": 4.0},
            "the expensive way to discover that fifty evaluations is not a CMA-ES budget",
        ),
    ),
)

DIRECTIONAL_PROBE = ToolManual(
    tool_id="directional_probe",
    category="stochastic-zo-es",
    summary=(
        "Spend one or two evaluations on an explicit finite-difference stencil along a "
        "chosen direction, to measure slope or curvature directly."
    ),
    provenance=(
        "nocedal-wright-2006",
        "gill-1983-forward-difference",
        "more-wild-2012-derivatives",
        "more-wild-2011-noise",
        "berahas-2022-gradient-approximations",
        "shi-2022-fd-interval",
        "kelley-1999",
    ),
    equations=(
        "forward: (f(x + h u) - f(x)) / h, one new evaluation, error of order h",
        "central: (f(x + h u) - f(x - h u)) / 2h, two new evaluations, error of order h^2",
        "second difference: (f(x + h u) - 2 f(x) + f(x - h u)) / h^2",
        "under noise level eps the balanced steps are h ~ (eps/mu)^(1/2) for forward "
        "and h ~ (3 eps/mu)^(1/3) for central, giving errors of order eps^(1/2) and "
        "eps^(2/3) respectively",
    ),
    use_cases=(
        "you want curvature along one specific direction without paying for a full "
        "quadratic model",
        "the model and the observed behaviour disagree along a direction and you want an "
        "independent measurement",
        "you are deciding between two candidate directions and want their slopes",
    ),
    regime=_SMALL_BUDGET,
    preconditions=(
        "'custom' requires a direction vector of the problem dimension",
        "'model_descent' requires a usable local model",
    ),
    requires_observations=("local_model", "directional_evidence", "noise_evidence"),
    parameters=(
        ParamSpec(
            name="stencil",
            kind="choice",
            description=(
                "'forward' costs one evaluation and reuses the incumbent; 'central' costs "
                "two and is an order more accurate."
            ),
            choices=("forward", "central"),
            default="forward",
            freedom="choice",
        ),
        ParamSpec(
            name="reference",
            kind="choice",
            description=(
                "Where the probe direction comes from. 'model_descent' is the "
                "model's steepest-descent direction (a forward stencil then probes "
                "the downhill side; a central stencil measures both sides)."
            ),
            choices=("model_descent", "coordinate", "custom", "principal_axis"),
            default="model_descent",
            freedom="choice",
        ),
        ParamSpec(
            name="direction",
            kind="vector",
            description=(
                "The probe direction. Required when reference is 'custom', and "
                "REJECTED with any other reference so the source of the direction "
                "is unambiguous; a vector of exactly the problem dimension."
            ),
            min_items=1,
            freedom="vector",
        ),
        ParamSpec(
            name="index",
            kind="integer",
            description=(
                "Which coordinate to probe when reference is 'coordinate'; "
                "the kernel takes it modulo the problem dimension."
            ),
            minimum=0,
            default=0,
            freedom="scalar",
        ),
        ParamSpec(
            name="h",
            kind="number",
            description="Stencil half-width as a fraction of the current radius.",
            minimum=0.05,
            maximum=1.0,
            default=0.5,
            freedom="scalar",
        ),
    ),
    degrees_of_freedom=(
        "stencil order and therefore the exact evaluation cost, the probe direction, and "
        "the stencil width"
    ),
    output_kind="batch",
    max_batch=2,
    budget_cost=(
        "exactly one evaluation for 'forward' and exactly two for 'central'; if only one "
        "evaluation remains, a central stencil is truncated to its forward half"
    ),
    determinism="deterministic given the ledger and parameters",
    rng_scope="none",
    validation=("both stencil points are validated; any failure rejects the batch",),
    safeguards=(
        "the incumbent side of a forward stencil is never re-evaluated: it is already in "
        "the ledger, so a re-proposal would be answered from cache",
        "h is clipped to the schema bounds",
    ),
    success_signal=(
        "evaluated probe points become historical evidence. A finite secant slope "
        "can be read with `directional_evidence`; a two-sided estimate exists only "
        "if completed samples still bracket the CURRENT incumbent on one line. "
        "A moved incumbent, budget-truncated stencil or floating-point collinearity "
        "loss can leave the two-sided estimate unavailable"
    ),
    failure_modes=(
        "a stencil width far below the scale on which the function varies, which measures "
        "floating-point noise instead of slope",
        "paying two evaluations for a central stencil when the extra accuracy will not "
        "change the next decision",
        "probing a direction the local model already describes well",
    ),
    fallback="a forward stencil along the first coordinate",
    interactions=(
        "the probe points enter the ledger and therefore the interpolation sample, so a "
        "well-placed stencil doubles as geometry improvement"
    ),
    good_examples=(
        Example(
            {"stencil": "central", "reference": "model_descent", "h": 0.5},
            "the model keeps predicting reductions that do not materialise: measure the "
            "actual curvature along the step direction",
        ),
    ),
    bad_examples=(
        Example(
            {"stencil": "central", "h": 0.05},
            "two evaluations spent on the narrowest stencil, which is the most "
            "cancellation-prone and the least informative",
        ),
    ),
    conditional_requirements=(
        # Same source-of-direction contract as direction_step.
        ConditionalRequirement("reference", "custom", "direction"),
    ),
)


# =====================================================================
# Experimental-design capabilities
# =====================================================================

DESIGN_BATCH = ToolManual(
    tool_id="design_batch",
    category="experimental-design",
    summary=(
        "Place `count` points from a space-filling `design` over a `region` you choose."
    ),
    provenance=(
        "mckay-1979-lhs",
        "morris-mitchell-1995",
        "johnson-1990-maximin",
        "halton-1960",
        "sacks-1989",
        "pronzato-2017",
        "joseph-2015-maxpro",
    ),
    equations=(
        "Latin hypercube: one sample per stratum per axis, axes permuted independently",
        "maximin criterion: maximise the minimum pairwise distance over candidate designs",
        "Halton: the radical-inverse sequence in successive prime bases",
        "covering-radius lower bound: no n points can cover a region better than "
        "R*_n = (vol(X) / (n V_d))^(1/d), where V_d is the unit-ball volume. In the unit "
        "cube at n=200 this is 0.040 at d=2 but 1.62 at d=50 — larger than the cube's own "
        "side. Space filling is not merely hard in high dimension, it is impossible at "
        "this budget",
    ),
    use_cases=(
        "the opening of a solve, to build a sample the model classes can actually use",
        "after a restart, when the local sample no longer describes the new region",
        "when the dispersion diagnostic shows the sample collapsed into a small cluster",
    ),
    regime=Regime(
        dimensions="most useful at low dimension; coverage degrades sharply as n grows",
        noise=_DETERMINISTIC_DESIGN,
        budget="small budgets; at 50 evaluations, spend at most a few points here",
    ),
    preconditions=("at least one valid evaluation exists",),
    requires_observations=("dispersion", "history_digest", "geometry"),
    parameters=(
        ParamSpec(
            name="design",
            kind="choice",
            description=(
                "'lhs' is a plain Latin hypercube, 'maximin_lhs' picks the best of several "
                "hypercubes by minimum pairwise distance, 'halton' is the deterministic "
                "low-discrepancy sequence."
            ),
            choices=("lhs", "maximin_lhs", "halton"),
            default="maximin_lhs",
            freedom="choice",
        ),
        ParamSpec(
            name="count",
            kind="integer",
            description="How many design points to evaluate this decision.",
            minimum=1,
            maximum=3,
            default=3,
            freedom="count",
        ),
        ParamSpec(
            name="scale",
            kind="number",
            description="Half-width of the design region, in radius units.",
            minimum=0.5,
            maximum=4.0,
            default=1.0,
            freedom="scalar",
        ),
        ParamSpec(
            name="region",
            kind="choice",
            description=(
                "Where to place the design: a box around the incumbent scaled by the "
                "radius, or the bounding box of the points evaluated so far."
            ),
            choices=("incumbent_box", "history_box"),
            default="incumbent_box",
            freedom="choice",
        ),
    ),
    degrees_of_freedom=(
        "design family, how many points to spend, the size of the region, and whether the "
        "region follows the incumbent or the whole sampled history"
    ),
    output_kind="batch",
    max_batch=3,
    budget_cost="one evaluation per design point, truncated to the remaining budget",
    determinism=(
        "'halton' is deterministic given the decision index; the Latin hypercube designs "
        "are reproducible from the scoped child generator"
    ),
    rng_scope="the per-decision proposal channel",
    validation=("every design point is validated; any failure rejects the whole batch",),
    safeguards=(
        "the region is always centred so that the step-norm guard can be satisfied",
        "Sobol sequences are deliberately not offered: a correct implementation needs "
        "tabulated direction numbers from an optional dependency, and an action space "
        "that changes with the installed packages is not reproducible",
    ),
    success_signal=(
        "`dispersion.fill_distance_proxy` falls and the model classes you want become "
        "supported on the next decision"
    ),
    failure_modes=(
        "treating three points as a global search: the covering bound above says even "
        "200 points cannot cover a 50-dimensional cube to any useful resolution",
        "assuming a maximin design projects well onto the few coordinates that actually "
        "matter — it frequently does not",
        "designing over 'history_box' late in a solve, which scatters evaluations back "
        "across territory already known to be worse",
        "spending a design batch when a poll set or geometry repair would buy the same "
        "model support with better-placed points",
    ),
    fallback="a single Latin hypercube point in the incumbent box",
    interactions=(
        "not scored by the ratio test; design points enter the ledger and therefore the "
        "interpolation sample, so a design directly changes what models become usable"
    ),
    good_examples=(
        Example(
            {"design": "maximin_lhs", "count": 3, "scale": 1.0},
            "the opening: three well-separated points inside the trust region make a "
            "linear model usable in low dimension",
        ),
    ),
    bad_examples=(
        Example(
            {"design": "lhs", "count": 3, "scale": 4.0, "region": "history_box"},
            "late in a converged solve this throws three evaluations far from the "
            "incumbent for no modelling benefit",
        ),
    ),
)


SCALE_RESTART = ToolManual(
    tool_id="scale_restart",
    category="escape-hatch",
    summary=(
        "Deliberate, recorded escape from a collapsed search scale: evaluate one point "
        "at a chosen multiple of a chosen reference scale (initial radius, current "
        "radius, or history spread) and reset the kernel radius to the distance "
        "actually stepped."
    ),
    # A trusted ENGINEERING escape inspired by restart/multistart practice —
    # no convergence guarantee is borrowed from either source: IPOP is cited
    # for restarting at an enlarged scale after stagnation, and Audet–Hare
    # for multistart re-seeding of a fresh search region.
    provenance=(
        "auger-hansen-2005-ipop",
        "audet-hare-2017",
    ),
    equations=(
        "x_new = x_best + factor * S * u, with u uniform on the unit sphere from the "
        "scoped generator and S the chosen reference scale: the current radius, the "
        "INITIAL radius (escape depth-independent of any collapse), or the largest "
        "distance from the incumbent to a sampled point (history spread)",
        "after evaluation the kernel radius becomes clip(||x_new - x_best||, rhoend, "
        "radius cap) — reason 'scale_restart'; the kernel's configured caps are always "
        "authoritative",
    ),
    use_cases=(
        "the radius has collapsed through repeated failures and every relative-scale "
        "action now proposes points indistinguishable from the incumbent",
        "diagnostics say the incumbent basin is exhausted at the current resolution and "
        "you choose to pay one evaluation for a fresh scale",
    ),
    regime=_SMALL_BUDGET,
    preconditions=(),
    requires_observations=("trust_region", "progress", "history_digest"),
    parameters=(
        ParamSpec(
            name="reference",
            kind="choice",
            description=(
                "The scale the factor multiplies: 'current_radius' (a relative "
                "escape — useless when the radius has collapsed many orders of "
                "magnitude), 'initial_radius' (collapse-depth independent), or "
                "'history_spread' (largest incumbent-to-sample distance; falls "
                "back to the initial radius when no other point exists)."
            ),
            choices=("initial_radius", "current_radius", "history_spread"),
            default="initial_radius",
            freedom="choice",
        ),
        ParamSpec(
            name="factor",
            kind="number",
            description=(
                "Multiple of the chosen reference scale. Typical escapes: "
                "0.5-2 of the initial radius, or 2-50 of a collapsed current "
                "radius. The executed step distance becomes the new radius, "
                "always clipped by the kernel's own caps."
            ),
            minimum=0.05,
            maximum=50.0,
            default=1.0,
            freedom="scalar",
        ),
    ),
    degrees_of_freedom=(
        "which reference scale to escape relative to, and one bounded scalar factor"
    ),
    output_kind="point",
    max_batch=1,
    budget_cost="exactly one objective evaluation",
    determinism="reproducible from the scoped per-decision generator",
    rng_scope="the per-decision proposal channel",
    validation=("the restart point passes the same finite/dimension checks as any point",),
    safeguards=(
        "factor is clipped into its documented bounds; the resulting radius is clipped "
        "into [rhoend, the kernel radius cap], so a restart can never blow up the scale "
        "beyond what any other action could reach",
        "the restart spends a real evaluation and is recorded like every action — there "
        "is no free state mutation",
    ),
    success_signal=(
        "the restart point lands in a better basin (improvement), or subsequent "
        "larger-scale actions start improving again"
    ),
    failure_modes=(
        "restarting when the current basin still had descent at the current scale — "
        "check an incomplete poll sweep first",
        "chaining restarts without evaluating anything between them: each costs an "
        "evaluation and resets the scale again",
    ),
    fallback="raises never; the point is validated like any other proposal",
    interactions=(
        "the kernel radius reset (reason 'scale_restart') is applied by the radius "
        "policy, not by this tool; an active poll sweep is invalidated like any other "
        "non-poll decision"
    ),
    good_examples=(
        Example(
            {"reference": "initial_radius", "factor": 1.0},
            "search_scale has decayed to ~1e-4 of its initial value with no "
            "improvement for many actions: one evaluation buys back the original "
            "scale regardless of how deep the collapse went",
        ),
    ),
    bad_examples=(
        Example(
            {"reference": "current_radius", "factor": 2.0},
            "doubling an already-collapsed radius changes almost nothing; escape "
            "relative to the initial radius or the history spread instead",
        ),
    ),
)


# =====================================================================
# Kernel method campaigns and strategist observations
# =====================================================================


_CAMPAIGN_REGIME = Regime(
    dimensions="any n >= 1; the trust-region campaign is the workhorse for 1-50 variables",
    noise=_DETERMINISTIC_DESIGN,
    budget="any; each campaign is capped by max_evaluations and the run's campaign_max_evals",
)

STRUCTURE = ObservationManual(
    tool_id="structure",
    summary=(
        "Zero-cost structural evidence from the whole sample: is a single quadratic "
        "consistent with every value, and if so where its minimiser lies."
    ),
    provenance=("conn-scheinberg-vicente-2009", "nocedal-wright-2006"),
    eager=False,
    fields={
        "quadratic": "least-squares full quadratic over all distinct points once more than "
        "(n+1)(n+2)/2 exist: relative_residual and loo_relative_error against the value "
        "spread, `consistent` (residual below 1e-6), positive_definite, hessian condition and "
        "eigenvalue range, newton_distance_over_radius, predicted_minimum, newton_point "
        "(dimension <= 12)",
        "recommendation": "none — this is evidence; a `consistent` positive-definite quadratic "
        "is exactly the precondition of `newton_jump`",
    },
    caveats=(
        "Consistency of the sample with a quadratic is not proof the objective is quadratic "
        "everywhere; the Newton jump is the one-evaluation test of that hypothesis.",
        "Until (n+1)(n+2)/2 + 1 distinct points exist the check reports `checked: false`.",
    ),
)

SITUATION = ObservationManual(
    tool_id="situation",
    summary=(
        "The strategist's one-page picture: budget, incumbent, progress rate, model "
        "credibility, curvature, geometry, scale per method family, campaign log, and which "
        "actions currently satisfy their preconditions."
    ),
    provenance=(),
    eager=False,
    fields={
        "budget": "used / ceiling / remaining / fraction_used",
        "incumbent": "f_best, x_best (dimension <= 12), eval_id, improvements so far",
        "progress": "evaluations since the last improvement, log10 gain over the last 10 and "
        "25 evaluations, downsampled best-so-far trajectory",
        "scale": "kernel radius, initial radius, rhoend, and the per-family method book "
        "(trust-region delta/rho, carried-curvature spectrum and noise_mode when it refines at "
        "a noise floor, coordinate step sizes, ...)",
        "model": "distinct points, the sample count each class needs, whether the "
        "minimum-Frobenius quadratic is usable, recent realized ratios, and the `structure` "
        "quadratic-consistency verdict",
        "campaigns": "the last campaigns: kind, evaluations, gain, stop reason",
        "readiness": "for every campaign and micro tool: whether its preconditions hold now, "
        "with the reason when they do not",
    },
    caveats=(
        "It ranks nothing. Readiness says what CAN run, never what SHOULD.",
    ),
)

RUN_TRUST_REGION = ToolManual(
    tool_id="run_trust_region",
    category="campaign",
    summary=(
        "Run up to `max_evaluations` iterations of the kernel's model-based trust-region "
        "method (minimum-Frobenius-norm quadratic models, ratio test, geometry repair, "
        "two-radius resolution control) and report every step. When repeated measurements "
        "show that a smaller resolution would only compare observation noise, the region "
        "keeps its resolution and refines a least-squares quadratic there instead of "
        "shrinking (summary noise_floor, phase 'noise_floor'); a fresh non-finite value is "
        "measured once more before the region concludes anything from it."
    ),
    provenance=(
        "powell-2004-frobenius",
        "powell-2009-bobyqa",
        "conn-scheinberg-vicente-2009",
        "conn-gould-toint-2000",
    ),
    equations=(
        "model: minimise ||H - H_prev||_F subject to interpolating the current set",
        "step: minimise the model over ||s|| <= delta; ratio rho = actual / predicted",
        "delta: 0.5||s|| if rho < 0.1; max(0.5 delta, ||s||) if rho < 0.7; max(delta, 2||s||) otherwise",
        "resolution: when the step is shorter than rho/2 and the geometry is fine, rho -> rho/10",
        "noise floor: sigma = pooled deviation of repeated measurements; rho is kept while the values within 2 rho of the incumbent span fewer than 300 sigma, and the region steps to the minimiser of the least-squares quadratic over the measurements within twice its noise radius",
    ),
    use_cases=(
        "the default engine for a smooth objective: run it in slices and check the situation between slices",
        "resuming after a jump, restart or line search moved the incumbent",
    ),
    regime=_CAMPAIGN_REGIME,
    preconditions=("at least one valid evaluation exists",),
    requires_observations=("situation", "structure"),
    parameters=(
        ParamSpec(
            name="max_evaluations",
            kind="integer",
            description="Objective evaluations this campaign may spend (also capped by the run's campaign_max_evals and the remaining budget).",
            minimum=1,
            maximum=1000,
            default=20,
            freedom="count",
        ),
        ParamSpec(
            name="continuation",
            kind="choice",
            description=(
                "'resume' continues the family's saved radius, resolution, curvature and "
                "interpolation set; 'reset' starts from the current kernel radius with no "
                "carried curvature; 'auto' resumes when saved state exists."
            ),
            choices=("auto", "resume", "reset"),
            default="auto",
            freedom="choice",
        ),
        ParamSpec(
            name="radius_factor",
            kind="number",
            description="Initial trust-region radius as a multiple of the current kernel radius (reset only).",
            minimum=0.05,
            maximum=20.0,
            default=1.0,
            freedom="scalar",
        ),
        ParamSpec(
            name="radius_reference",
            kind="choice",
            description=(
                "What radius_factor multiplies on reset: the current kernel radius, the "
                "run's initial radius (collapse-independent), or the spread of the sample "
                "around the incumbent."
            ),
            choices=("current_radius", "initial_radius", "history_spread"),
            default="current_radius",
            freedom="choice",
        ),
        ParamSpec(
            name="npt",
            kind="choice",
            description=(
                "Interpolation-set size: 'minimal' n+2, 'standard' 2n+1, 'full' "
                "(n+1)(n+2)/2; 'auto' is full up to six dimensions and standard above."
            ),
            choices=("auto", "minimal", "standard", "full"),
            default="auto",
            freedom="choice",
        ),
        ParamSpec(
            name="stall_limit",
            kind="integer",
            description="Stop after this many consecutive non-improving model steps (default 2n+4).",
            minimum=1,
            maximum=200,
            freedom="scalar",
        ),
        ParamSpec(
            name="resolution_floor",
            kind="number",
            description="Lowest resolution rho this campaign may reach (absolute; 0 means the run's rhoend).",
            minimum=0.0,
            default=0.0,
            freedom="scalar",
        ),
    ),
    degrees_of_freedom="campaign length, resume-or-reset, initial radius, interpolation-set size, stall limit, resolution floor",
    output_kind="campaign",
    max_batch=1,
    budget_cost="one evaluation per reported step, at most max_evaluations",
    determinism="deterministic given the ledger, the method book, the parameters and the run seed",
    rng_scope="the per-campaign channel (geometry candidate frames only)",
    validation=("every point is validated against kernel-owned state before evaluation",),
    safeguards=(
        "the campaign stops at the resolution floor, at the stall limit, at the evaluation cap, or when the budget ends; at a noise floor (below) only at the cap or when the budget ends",
        "geometry steps replace the worst-poised point instead of stepping on a degenerate model",
        "stop_reason 'quadratic_consistent' means the whole sample is explained by one positive-definite quadratic whose minimiser lies outside the region: newton_jump tests it in one evaluation; once a jump from the current incumbent has failed to improve, the region does not stop for consistency again until the incumbent moves",
        "extreme values are contained automatically: a geometry placement the model predicts to be astronomically worse than the set is moved closer along the same direction (summary guarded_placements), a set value a million times the set's median deviation is evicted first (summary extreme_evictions), and the curvature carried between steps ignores fits over such values — the region can ride a flat valley beside a steep wall without the wall erasing the model",
        "a repair whose every candidate point is already evaluated stops the campaign with stop_reason 'geometry_exhausted' instead of re-proposing cached points; resume after any other campaign has added information",
        "a non-finite value or objective error can belong to the call rather than to the point: the region measures a fresh one once more as the same step (step label 'retry', summary nonfinite_retries) and changes nothing -- radius, counters, set, curvature -- until that measurement answers, while the run's own re-measurements have not shown failures to be persistent more often than transient (on a deterministic domain edge that costs one evaluation per run)",
        "a failure that persists marks a region the objective cannot be sampled in: placements and steps stay within a quarter of the distance to the nearest such point (floored at the resolution floor), a point a re-measurement returned finite does not count, and the summary counts every invalid value as invalid_evaluations",
        "the region tells noise from resolution itself: about to reduce its resolution while the values within twice the resolution differ by less than a percent of max(1, |f_best|) and nothing has been measured twice, it first re-measures its incumbent (step label 'replicate'; one evaluation per run on a deterministic objective); if repeated measurements disagree and the values it holds within twice its resolution span fewer than 300 noise deviations, a smaller resolution would compare noise, so it keeps the resolution and refines instead -- a jump to the minimiser of the least-squares quadratic over the nearby measurements (step label 'noise_jump'), then two design points at that radius ('noise_design'), the radius doubling while the fit is not positive definite and contracting as the jumps settle. The summary's noise_floor {sigma, radius, jumps, designs} reports it, the phase reads 'noise_floor', and the state survives pauses and resumes (the method book's noise_mode)",
    ),
    success_signal="the report's f_best_after is below f_best_before with ratios near 1 and delta growing; the report's `phase` (building, progressing, resolving, stalled, noise_floor) names what the slice spent its evaluations on; at the noise floor, success is f_best_after settling while noise_floor.jumps grows",
    failure_modes=(
        "negative ratios in a slice whose report says phase 'building' (build and geometry steps outnumber model steps) or before the first rho reduction are not evidence against the method: the set is still being established and the campaign reduces its own resolution; resume it",
        "ratios stay negative after several rho reductions with no gain: the objective is not smooth at this scale or the model is fooled by the geometry — read `structure`, try a line search along the valley axis, or reset the region at the initial radius",
        "stop_reason 'resolution_floor' with budget left: the local minimum at this resolution is found; only a reset at a larger radius or a jump elsewhere can help. This ends the campaign, not the task: the budget stays available and the strategist chooses what runs next, or finalizes",
        "stop_reason 'radius_floor' (any campaign): the kernel search scale itself reached rhoend, so no step was evaluated at that scale; the task continues, and a campaign started at the floor takes the initial radius as its scale reference unless given one explicitly",
        "stop_reason 'geometry_exhausted': every repair candidate at this scale is already evaluated; run a campaign that adds information (a line search, a poll sweep, or a reset at a different radius) before resuming",
        "a sampled value many orders above the rest (get_situation reports it under value_landscape) names a steep wall inside the region: the campaign contains it on its own — placements the model predicts to be extreme are pulled closer (summary guarded_placements) and the extreme values leave the interpolation set first (summary extreme_evictions) — so resume the region rather than abandoning it for a direct search across the wall",
        "invalid_evaluations in a slice's summary count objective calls that returned a non-finite value, re-measurements included (nonfinite_retries of them); they spend budget and accumulate toward the run's invalid-evaluation limit, so a slice that keeps producing invalid values that re-measurement confirms at one scale is evidence to resume at a smaller radius, not to re-run the same slice",
        "phase 'noise_floor' (summary noise_floor set): the observations are noisy at this resolution and the region refines there by design; it stops only at its cap or the budget, so resume it with continuation auto -- a reset starts the region over at the new radius, and it re-detects the floor only when it next tries to reduce its resolution",
    ),
    fallback="a campaign that cannot start returns a precondition error and spends nothing",
    interactions="writes the trust_region entry of the method book (delta, rho, carried curvature, interpolation set, noise_mode) for a later resume; the kernel radius follows delta",
    good_examples=(
        Example({"max_evaluations": 20, "continuation": "auto"},
                "the standard slice: twenty iterations, then reassess"),
        Example({"max_evaluations": 10, "continuation": "reset", "radius_factor": 1.0,
                 "radius_reference": "initial_radius"},
                "after a stall at a tiny scale: rebuild the region at the run's initial radius"),
    ),
    bad_examples=(
        Example({"max_evaluations": 2}, "two-step slices spend a model call per evaluation for no strategic gain"),
    ),
)

RUN_LINE_SEARCH = ToolManual(
    tool_id="run_line_search",
    category="campaign",
    summary=(
        "Bracketing plus safeguarded parabolic search along one direction: the model's "
        "valley axis, its descent direction, the last successful displacement, a coordinate, "
        "or a custom vector."
    ),
    provenance=("nocedal-wright-2006", "kelley-1999"),
    equations=(
        "probe t_k along u from the incumbent; double while descending; then minimise the parabola through the best triple",
        "valley axis: eigenvector of the smallest model-Hessian eigenvalue, oriented downhill",
    ),
    use_cases=(
        "a curved valley: the trust region crawls, but a search along the low-curvature axis can move far",
        "after a successful step, extend the same direction cheaply",
    ),
    regime=_CAMPAIGN_REGIME,
    preconditions=(
        "'valley_axis' and 'model_descent' need a usable quadratic model (n+1 poised points; the trust region campaign builds one)",
        "'last_successful_step' needs one improving step in the history",
        "'custom' needs direction_vector of the problem dimension",
    ),
    requires_observations=("situation", "structure"),
    parameters=(
        ParamSpec(
            name="direction",
            kind="choice",
            description="Where the direction comes from.",
            choices=("valley_axis", "model_descent", "last_successful_step", "coordinate", "custom"),
            default="valley_axis",
            freedom="choice",
        ),
        ParamSpec(
            name="direction_vector",
            kind="vector",
            description="The custom direction (orientation only; the kernel normalises it). Required for 'custom', rejected otherwise.",
            min_items=1,
            freedom="vector",
        ),
        ParamSpec(
            name="index",
            kind="integer",
            description="Coordinate to search when direction is 'coordinate' (modulo the dimension).",
            minimum=0,
            default=0,
            freedom="scalar",
        ),
        ParamSpec(
            name="initial_step",
            kind="number",
            description="First probe length as a multiple of the current kernel radius.",
            minimum=0.05,
            maximum=10.0,
            default=1.0,
            freedom="scalar",
        ),
        ParamSpec(
            name="max_step_factor",
            kind="number",
            description="Largest probe as a multiple of the initial step.",
            minimum=1.0,
            maximum=1000.0,
            default=32.0,
            freedom="scalar",
        ),
        ParamSpec(
            name="max_evaluations",
            kind="integer",
            description="Evaluations this search may spend.",
            minimum=1,
            maximum=50,
            default=6,
            freedom="count",
        ),
    ),
    degrees_of_freedom="direction source, custom vector, initial and maximal probe length, evaluation cap",
    output_kind="campaign",
    max_batch=1,
    budget_cost="one evaluation per probe, at most max_evaluations",
    determinism="deterministic given the ledger and the parameters",
    rng_scope="none",
    validation=("every probe is validated against the step guard",),
    safeguards=("stops when no descent is found on either side, when the bracket collapses, or at the cap",),
    success_signal="best_step nonzero and improved true; a large best_step means the valley was followed far",
    failure_modes=(
        "searching a direction the model cannot support (no quadratic yet): precondition error",
        "a search when the incumbent is already a local minimum along that line: two probes wasted",
    ),
    fallback="a campaign that cannot start returns a precondition error and spends nothing",
    interactions="a successful long step raises the kernel radius to half its length so a following trust region resumes at the new scale",
    good_examples=(
        Example({"direction": "valley_axis", "max_evaluations": 6},
                "trust-region ratios are fine but delta stays small and progress is slow: follow the valley"),
        Example({"direction": "last_successful_step", "initial_step": 2.0, "max_evaluations": 4},
                "extend a step that just worked"),
    ),
    bad_examples=(
        Example({"direction": "custom", "direction_vector": [1.0, 0.0]},
                "a coordinate guess dressed as a custom direction; use 'coordinate' or the model"),
    ),
    conditional_requirements=(ConditionalRequirement("direction", "custom", "direction_vector"),),
)

RUN_POLL_SWEEP = ToolManual(
    tool_id="run_poll_sweep",
    category="campaign",
    summary=(
        "Classical direct search: poll a positive spanning basis around the incumbent, "
        "re-centre on any improvement, halve the length after a complete, all-valid "
        "unsuccessful sweep. A non-improving sweep containing invalid values returns "
        "control with stop_reason 'inconclusive_sweep' without shrinking."
    ),
    provenance=("torczon-1997", "audet-dennis-2006-mads", "kolda-lewis-torczon-2003"),
    equations=("maximal positive basis {+e_i, -e_i}: 2n directions; minimal positive basis: n+1",),
    use_cases=(
        "models are not credible (ratios negative, geometry poor) and direct probes are wanted",
        "checking for improvement along the sampled directions at the chosen length",
    ),
    regime=_CAMPAIGN_REGIME,
    preconditions=("at least one valid evaluation exists",),
    requires_observations=("situation",),
    parameters=(
        ParamSpec(
            name="basis",
            kind="choice",
            description="Direction family.",
            choices=("maximal_positive", "minimal_positive", "orthogonal_random"),
            default="maximal_positive",
            freedom="choice",
        ),
        ParamSpec(
            name="length",
            kind="number",
            description="Initial poll length as a multiple of the current kernel radius.",
            minimum=0.05,
            maximum=10.0,
            default=1.0,
            freedom="scalar",
        ),
        ParamSpec(
            name="opportunistic",
            kind="boolean",
            description="Re-centre at the first improvement (true) or finish the sweep first (false).",
            default=True,
            freedom="flag",
        ),
        ParamSpec(
            name="max_evaluations",
            kind="integer",
            description="Evaluations this sweep may spend (default: two full sweeps).",
            minimum=1,
            maximum=1000,
            freedom="count",
        ),
    ),
    degrees_of_freedom="basis, poll length, opportunistic or complete, evaluation cap",
    output_kind="campaign",
    max_batch=1,
    budget_cost="one evaluation per polled direction, at most max_evaluations",
    determinism="deterministic except 'orthogonal_random', which draws one scoped frame",
    rng_scope="the per-campaign channel",
    validation=("every poll point is validated against the step guard",),
    safeguards=(
        "stops when the length falls below the resolution floor or at the cap",
        "inconclusive_sweep ends only this campaign, not the episode; unused evaluation "
        "budget remains available to the agent and every attempted evaluation stays recorded",
    ),
    success_signal=("improvements above zero; an all-valid unsuccessful sweep only says no "
                    "sampled direction improved at that length, not that local or global "
                    "optimality or stationarity has been certified"),
    failure_modes=(
        "polling in 2n directions in high dimension spends a whole budget on one sweep",
        "one or more invalid values make a non-improving sweep inconclusive; the agent "
        "can choose a different length, basis, or method before spending further evaluations",
    ),
    fallback="a campaign that cannot start returns a precondition error and spends nothing",
    interactions=("an improvement, including the final direction, raises the kernel radius "
                  "to at least half the poll length; an all-valid failed sweep sets it to "
                  "half that length; an inconclusive sweep leaves the scale unchanged"),
    good_examples=(Example({"basis": "maximal_positive", "length": 1.0, "max_evaluations": 8}, "a cheap check for descent when models fail"),),
    bad_examples=(Example({"basis": "maximal_positive", "max_evaluations": 200}, "a poll is a probe, not an engine"),),
)

RUN_COORDINATE_SEARCH = ToolManual(
    tool_id="run_coordinate_search",
    category="campaign",
    summary=(
        "Compass search with one step size per coordinate: a success doubles that axis's "
        "step, a failure on both signs halves it; the step sizes persist across campaigns."
    ),
    provenance=("kolda-lewis-torczon-2003", "torczon-1997"),
    equations=("x <- x +/- s_i e_i; s_i <- 2 s_i on success, s_i / 2 after both signs fail",),
    use_cases=("separable or axis-aligned structure suspected", "very rough objectives where models fail"),
    regime=_CAMPAIGN_REGIME,
    preconditions=("at least one valid evaluation exists",),
    requires_observations=("situation",),
    parameters=(
        ParamSpec(
            name="continuation",
            kind="choice",
            description="'resume' keeps the saved per-axis steps; 'reset' seeds every axis from length.",
            choices=("auto", "resume", "reset"),
            default="auto",
            freedom="choice",
        ),
        ParamSpec(
            name="length",
            kind="number",
            description="Seed step size as a multiple of the current kernel radius (reset only).",
            minimum=0.05,
            maximum=10.0,
            default=1.0,
            freedom="scalar",
        ),
        ParamSpec(
            name="expansion",
            kind="number",
            description="Growth factor of an axis step after a success.",
            minimum=1.1,
            maximum=4.0,
            default=2.0,
            freedom="scalar",
        ),
        ParamSpec(
            name="max_evaluations",
            kind="integer",
            description="Evaluations this campaign may spend (default 2n).",
            minimum=1,
            maximum=1000,
            freedom="count",
        ),
    ),
    degrees_of_freedom="resume-or-reset, seed length, expansion factor, evaluation cap",
    output_kind="campaign",
    max_batch=1,
    budget_cost="one evaluation per axis probe, at most max_evaluations",
    determinism="deterministic",
    rng_scope="none",
    validation=("every probe is validated against the step guard",),
    safeguards=("stops when every axis step falls below the floor or at the cap",),
    success_signal="improvements above zero; growing per-axis steps show a productive axis",
    failure_modes=("rotated valleys: coordinate steps cut across the valley walls and fail on every axis",),
    fallback="a campaign that cannot start returns a precondition error and spends nothing",
    interactions="writes the coordinate entry of the method book (per-axis steps)",
    good_examples=(Example({"continuation": "auto", "max_evaluations": 12}, "probe axis structure for a dozen evaluations"),),
    bad_examples=(Example({"length": 10.0}, "seeding every axis ten radii out abandons the local picture"),),
)

NEWTON_JUMP = ToolManual(
    tool_id="newton_jump",
    category="campaign",
    summary=(
        "One evaluation at the unconstrained minimiser of a determined, positive-definite "
        "quadratic model: the hypothesis test that the objective is (locally) a quadratic."
    ),
    provenance=("nocedal-wright-2006", "conn-scheinberg-vicente-2009"),
    equations=("x_new = x_best - H^{-1} g, clipped to the step guard",),
    use_cases=(
        "`structure.quadratic.consistent` is true and positive_definite: the jump lands on the minimum in one evaluation",
        "the trust-region model has accumulated curvature and its Newton point is far outside delta: test it once instead of crawling there",
    ),
    regime=_CAMPAIGN_REGIME,
    preconditions=(
        "a determined quadratic model exists: either the least-squares quadratic over more than (n+1)(n+2)/2 points, or a usable minimum-Frobenius model over n+1 poised points",
        "its Hessian is positive definite",
    ),
    requires_observations=("structure", "situation"),
    parameters=(
        ParamSpec(
            name="model",
            kind="choice",
            description="'auto' prefers the determined least-squares quadratic, then the minimum-Frobenius model.",
            choices=("auto", "quadratic", "mfn_quadratic"),
            default="auto",
            freedom="choice",
        ),
        ParamSpec(
            name="max_evaluations",
            kind="integer",
            description=(
                "Chain length. After an improving jump the model is refitted on the enlarged "
                "sample around the new incumbent and the next jump is taken, until a jump fails "
                "to improve, the model stops being positive definite, the predicted gain reaches "
                "rounding level, or this many evaluations are spent. 1 is the single hypothesis test."
            ),
            minimum=1,
            maximum=50,
            default=1,
            freedom="count",
        ),
    ),
    degrees_of_freedom="which quadratic model to trust, and how long to chain",
    output_kind="campaign",
    max_batch=1,
    budget_cost="one objective evaluation per jump, at most max_evaluations; a chain stops at the first jump that fails to improve",
    determinism="deterministic",
    rng_scope="none",
    validation=("every jump is clipped to the step guard and validated like any point",),
    safeguards=(
        "refused, at no cost, without a positive-definite determined model",
        "refused, at no cost, when a jump from this incumbent already failed with the same sample",
        "a chain stops by itself when a jump fails to improve, the refitted model is not positive definite, or the predicted gain is at rounding level",
    ),
    success_signal="actual_value close to predicted_value: the hypothesis held; a large miss means the objective is not quadratic at that scale; in a chain, `improvements` counts the jumps that moved the incumbent",
    failure_modes=("jumping on a minimum-Frobenius model with little curvature evidence: the prediction is a guess",),
    fallback="a campaign that cannot start returns a precondition error and spends nothing",
    interactions="the kernel radius is held; resume the trust region afterwards to refine or to recover; after a jump that failed to improve, the trust region does not stop with quadratic_consistent again until the incumbent moves",
    good_examples=(
        Example({"model": "auto", "max_evaluations": 8},
                "structure reports consistent=true and positive_definite=true: chain the Newton iteration while it improves"),
        Example({"model": "mfn_quadratic", "max_evaluations": 1},
                "a positive-definite trust-region model with a small gradient and ratios near 1: one test jump"),
    ),
    bad_examples=(Example({"model": "mfn_quadratic"}, "right after the first n+1 points, when the carried Hessian is still zero"),),
)

RUN_GEOMETRY_REBUILD = ToolManual(
    tool_id="run_geometry_rebuild",
    category="campaign",
    summary=(
        "Spend evaluations to make the sample determine a model class: each point is placed "
        "where it adds the most independent information to the design."
    ),
    provenance=("conn-scheinberg-vicente-2008-geometry", "conn-scheinberg-vicente-2009"),
    equations=("choose the candidate whose feature row has the largest component outside the design's row space",),
    use_cases=("completing the (n+1)(n+2)/2 points that make `newton_jump` and `structure` decisive in low dimension",),
    regime=_CAMPAIGN_REGIME,
    preconditions=("at least one valid evaluation exists",),
    requires_observations=("situation",),
    parameters=(
        ParamSpec(
            name="model",
            kind="choice",
            description="Which class the design should determine.",
            choices=("linear", "quadratic"),
            default="quadratic",
            freedom="choice",
        ),
        ParamSpec(
            name="length",
            kind="number",
            description="Distance of the new points from the incumbent, in kernel radii.",
            minimum=0.25,
            maximum=4.0,
            default=1.0,
            freedom="scalar",
        ),
        ParamSpec(
            name="max_evaluations",
            kind="integer",
            description="Evaluations this rebuild may spend (default: the missing count).",
            minimum=1,
            maximum=200,
            freedom="count",
        ),
    ),
    degrees_of_freedom="target class, placement distance, evaluation cap",
    output_kind="campaign",
    max_batch=1,
    budget_cost="one evaluation per placed point, at most max_evaluations",
    determinism="reproducible from the per-campaign channel",
    rng_scope="the per-campaign channel (candidate frames)",
    validation=("every point is validated against the step guard",),
    safeguards=("stops as soon as the design is determined",),
    success_signal="rank equals parameter_count in the report",
    failure_modes=("rebuilding a full quadratic in high dimension costs (n+1)(n+2)/2 evaluations: 1326 at n=50",),
    fallback="a campaign that cannot start returns a precondition error and spends nothing",
    interactions="the kernel radius is held",
    good_examples=(Example({"model": "quadratic", "max_evaluations": 6}, "n=3, seven points exist, three more determine the quadratic"),),
    bad_examples=(Example({"model": "quadratic"}, "in dimension 30 with a 100-evaluation budget"),),
)

CAMPAIGN_MANUALS: tuple[ToolManual, ...] = (
    RUN_TRUST_REGION,
    RUN_LINE_SEARCH,
    RUN_POLL_SWEEP,
    RUN_COORDINATE_SEARCH,
    NEWTON_JUMP,
    RUN_GEOMETRY_REBUILD,
)

TOOLSET_OBSERVATION_MANUALS: tuple[ObservationManual, ...] = OBSERVATION_MANUALS + (STRUCTURE,)


# =====================================================================
# A global polynomial surrogate and explicit hypothesis points
# =====================================================================


RUN_GLOBAL_SURROGATE = ToolManual(
    tool_id="run_global_surrogate",
    category="campaign",
    summary=(
        "Fit ONE polynomial to every distinct valid point by least squares (total degree 2 or "
        "4, whichever predicts a held-out fifth of the sample better); when it predicts those "
        "values to 1% of their spread, minimise it from the incumbent and from random starts "
        "in the sample's box and evaluate its lowest distinct minimisers that are not yet in "
        "the sample: a test of where a global fit puts the minimum."
    ),
    provenance=(),
    equations=(
        "z = (x - mean) / spread, per coordinate, over the sample",
        "m(z) = c_0 + sum_p c_p z^p over the monomials of total degree <= d; c by least squares",
        "d in {2, 4}: the lower held-out RMSE among the degrees whose coefficient count is "
        "below 0.8 of the training points and at most 400 (an odd degree is unbounded below)",
        "predictive: held-out RMSE <= 0.01 * std(f) over the sample; otherwise nothing is "
        "evaluated",
        "candidates: minimisers of m over [min z - w, max z + w] within the step guard, lowest "
        "prediction first; w = 0.5, or 10 when the held-out RMSE is below 1e-9 of the value "
        "spread (the polynomial reproduces the objective)",
    ),
    use_cases=(
        "between trust-region slices: a few evaluations test whether the whole sample points to "
        "a lower region than the one the local model is refining",
        "an objective that is a low-degree polynomial (common for least-squares problems): the "
        "fitted minimiser can land on or next to the minimum in one evaluation",
        "after the trust region stalls in one basin, before a scale restart",
    ),
    regime=Regime(
        dimensions=(
            "small n: degree 2 needs more than (n+1)(n+2)/(2*0.8) distinct points and the fit "
            "stops at 400 coefficients (degree 2 up to n=26)"
        ),
        noise=(
            "a regression over the whole sample, so moderate noise averages out; the "
            "predictions remain hypotheses"
        ),
        budget="a few evaluations per call; the fit and its minimisation cost no evaluations",
    ),
    preconditions=(
        "at least 2n+2 distinct valid points",
        "a degree-2 fit is supported: its coefficient count is below 0.8 of the training points "
        "and at most 400",
        "the fit is predictive: its held-out RMSE is at most 1% of the spread of the values",
        "the fitted polynomial has a minimiser within the step guard that is not already evaluated",
    ),
    requires_observations=("situation",),
    parameters=(
        ParamSpec(
            name="max_evaluations",
            kind="integer",
            description="Candidates to evaluate, lowest predicted value first.",
            minimum=1,
            maximum=10,
            default=3,
            freedom="count",
        ),
        ParamSpec(
            name="starts",
            kind="integer",
            description=(
                "Starts for minimising the fitted polynomial; the first is the incumbent. "
                "Costs no evaluations."
            ),
            minimum=1,
            maximum=200,
            default=30,
            freedom="count",
        ),
    ),
    degrees_of_freedom="how many surrogate minimisers to test and how widely to search the fit",
    output_kind="campaign",
    max_batch=1,
    budget_cost="one objective evaluation per candidate, at most max_evaluations",
    determinism="reproducible from the per-campaign channel",
    rng_scope="the per-campaign channel (holdout split and multistart points)",
    validation=("every candidate is validated against the step guard like any point",),
    safeguards=(
        "refused, at no cost, when the sample cannot support a degree-2 fit, the fit is not "
        "predictive, or it has no unevaluated minimiser within the step guard",
        "already evaluated points and points beyond the step guard are never proposed",
        "the kernel radius is held: a surrogate candidate never resizes the trust region",
    ),
    success_signal=(
        "an improving candidate whose actual value is close to its predicted_value: the "
        "polynomial explains the objective there"
    ),
    failure_modes=(
        "the polynomial extrapolates to the box edge where the objective is not polynomial "
        "(an odd degree is unbounded below): the candidate is a wasted evaluation",
        "a few huge values dominate the least-squares fit and it ignores the region of interest",
    ),
    fallback="a campaign that cannot start returns a precondition error and spends nothing",
    interactions=(
        "the kernel radius is held; a trust region resumed after an improving candidate "
        "rebuilds around the new incumbent"
    ),
    good_examples=(
        Example({"max_evaluations": 3},
                "n=3 with 60 distinct points after the trust region stalled: test the global "
                "fit's three lowest minimisers"),
    ),
    bad_examples=(
        Example({"max_evaluations": 10},
                "n=8 with 40 points: too few points for even a quadratic fit"),
    ),
)


EXPLICIT_POINTS = ToolManual(
    tool_id="explicit_points",
    category="hypothesis-test",
    summary=(
        "Evaluate one to three points you name explicitly, in the order given: the test of a "
        "hypothesis about where the objective is low that no campaign expresses (the minimiser "
        "of a model you fitted to the sample, a point implied by a structure you inferred)."
    ),
    provenance=(),
    equations=("x_new = point, point_2, point_3 as given, subject only to the kernel step-norm guard",),
    use_cases=(
        "verifying the minimiser of a model you fitted to the evaluated sample",
        "testing a point implied by inferred structure: a symmetry, a separable coordinate, a "
        "scale, a point where a fitted residual vanishes",
    ),
    regime=_SMALL_BUDGET,
    preconditions=("every point has exactly the problem dimension",),
    requires_observations=(),
    parameters=(
        ParamSpec(
            name="point",
            kind="vector",
            description="The first point, of exactly the problem dimension.",
            min_items=1,
            required=True,
            freedom="vector",
        ),
        ParamSpec(
            name="point_2",
            kind="vector",
            description="An optional second point, evaluated after the first.",
            min_items=1,
            freedom="vector",
        ),
        ParamSpec(
            name="point_3",
            kind="vector",
            description="An optional third point, evaluated after the second.",
            min_items=1,
            freedom="vector",
        ),
    ),
    degrees_of_freedom="the points themselves: the hypothesis is yours, the evaluation is the test",
    output_kind="batch",
    max_batch=3,
    budget_cost="one objective evaluation per point, at most three",
    determinism="deterministic",
    rng_scope="none",
    validation=(
        "dimension, finiteness and the step-norm guard relative to the incumbent; one invalid "
        "point rejects the whole batch",
    ),
    safeguards=(
        "the step-norm guard still applies; this is not an unbounded jump",
        "the kernel radius is held whatever the outcome: a hypothesis test says nothing about "
        "the trust region's scale",
    ),
    success_signal="the evaluated value improves on the incumbent and agrees with the prediction behind it",
    failure_modes=(
        "guessing coordinates without evidence spends evaluations that a campaign would have "
        "used to learn the local model",
        "a point from a model fitted far from where it is evaluated is an extrapolation",
    ),
    fallback="rejected like any other tool when a point is invalid; nothing is spent",
    interactions="the radius is held; the trust region keeps its scale and resumes from the incumbent",
    good_examples=(
        Example({"point": [1.0, 2.0], "point_2": [0.98, 1.97]},
                "the stationary point of a polynomial fitted to every observation, and the same "
                "fit's second minimiser"),
    ),
    bad_examples=(
        Example({"point": [0.0, 0.0]},
                "a guess with no evidence behind it, while the trust region is still making progress"),
    ),
)

# =====================================================================
# Agent-written analysis code over the whole ledger
# =====================================================================


def _run_analysis_manual(helpers: bool) -> ToolManual:
    """The ``run_analysis`` manual, with or without what it says about
    ``fit_poly`` and ``suggest`` (``engine/analysis_helpers.py``)."""

    if helpers:
        helper_summary = (
            "Two helpers are predefined: `candidates = suggest(3)` alone is a complete call that "
            "fits a quartic and a quadratic to every valid evaluation and returns the minimisers "
            "of the better one when it predicts held-out values. "
        )
        helper_equations = (
            "fit_poly(degree=2, nearest=None): least-squares polynomial of total degree 1-4 over "
            "the distinct valid evaluations (repeated points averaged), or over the `nearest` of "
            "them to x_best; it needs more points than coefficients. The fit prints a summary and "
            "has .predict(x), .gradient(x), .hessian(x), .relative_error (leave-one-out RMS over "
            "the spread of the fitted values) and .minimisers(k): its k lowest distinct, "
            "unevaluated minimisers predicted below its value at x_best, within max_step of "
            "x_best (within twice the farthest fitted point's distance unless the fit is exact), "
            "as points ready for `candidates`. numpy only",
            "suggest(k=3, max_error=0.01): fits degree 4 and degree 2 to all distinct valid "
            "evaluations (each when there are more points than coefficients), prints both, and "
            "returns up to k minimisers of the one with the lower relative_error when that is at "
            "most max_error; an empty list otherwise",
        )
        model_use_cases = (
            "the trust region converges slowly or stalls, a third and two thirds into the budget, "
            "and with the last evaluations: `candidates = suggest(3)` tests the polynomial "
            "hypothesis at the cost of at most three evaluations",
            "a model of your own choice: fit_poly with another degree or neighbourhood, or any "
            "numpy (or scipy) code, and evaluate its minimisers",
        )
        code_names = "with the names above, fit_poly and suggest included;"
        model_examples = (
            Example({"code": "candidates = suggest(3)", "max_evaluations": 3},
                    "a quartic and a quadratic fitted to every evaluation, printed; the better "
                    "one's minimisers are evaluated when it predicts held-out values"),
            Example({"code": "fit = fit_poly(2, nearest=(n + 1) * (n + 2))\nprint(fit)\n"
                             "if fit.relative_error < 0.01:\n    candidates = fit.minimisers(2)",
                     "max_evaluations": 2},
                    "a quadratic fitted to the twice-its-coefficients points nearest the "
                    "incumbent; its two lowest minimisers are evaluated only when it predicts "
                    "held-out values"),
        )
        helper_bad_examples = (
            Example({"code": "print(fit_poly(4))", "max_evaluations": 0},
                    "a fit that predicts well, printed and never tested: only evaluated "
                    "candidates can improve the incumbent"),
        )
    else:
        helper_summary = ""
        helper_equations = ()
        model_use_cases = (
            "the trust region converges slowly: fit a global model to all evaluations, minimise "
            "it with scipy and evaluate its minimisers",
        )
        code_names = "with the names above;"
        model_examples = (
            Example({"code": "import itertools\nfrom scipy.optimize import minimize\nok = valid\n"
                             "Z = X[ok] - x_best\nP = [np.ones(len(Z))] + [Z[:, i] for i in range(n)] + "
                             "[Z[:, i] * Z[:, j] for i, j in itertools.combinations_with_replacement(range(n), 2)]\n"
                             "A = np.column_stack(P)\nc, *_ = np.linalg.lstsq(A, F[ok], rcond=None)\n"
                             "print('rms residual', np.sqrt(np.mean((A @ c - F[ok]) ** 2)))\n"
                             "def m(z):\n    q = [1.0, *z] + [z[i] * z[j] for i, j in "
                             "itertools.combinations_with_replacement(range(n), 2)]\n    return float(np.dot(c, q))\n"
                             "r = minimize(m, np.zeros(n))\ncandidates = [x_best + r.x]",
                     "max_evaluations": 1},
                    "a quadratic fitted to every valid evaluation around the incumbent; its "
                    "minimiser is evaluated once"),
        )
        helper_bad_examples = ()
    return ToolManual(
        tool_id="run_analysis",
        category="campaign",
        summary=(
            "Run your own Python code on a read-only copy of every evaluation so far (numpy; scipy "
            "when installed) and evaluate the candidate points it returns, in order. Use it to "
            "compute what the catalog does not: fit any model to the whole sample (polynomial, "
            "separable, sum of squares, ...) and test its minimiser, check a structural "
            "hypothesis, or queue several points from one script. " + helper_summary
            + "The code's printed output comes back to you; with max_evaluations=0 nothing is "
            "evaluated."
        ),
        provenance=(),
        equations=(
            "names given to the code: X (m x n, every evaluated point in call order), F (m "
            "values, NaN where the evaluation was not valid), valid (m booleans), tools (the "
            "source tool of each evaluation), x0, x_best, f_best, n, budget_total, budget_used, "
            "budget_remaining, search_scale, max_step, rng (a seeded numpy Generator), np, scipy "
            "(None when not installed), math",
            *helper_equations,
            "candidates: set `candidates` to a list of up to 20 points of length n; they are "
            "evaluated in that order, one evaluation each, at most max_evaluations",
            "a candidate already evaluated, or farther than the step guard from the incumbent at "
            "its turn, is skipped and reported, not evaluated",
            "limits: timeout_s seconds of CPU, no files, network, subprocesses or threads; "
            "printed output beyond 8000 characters is cut in the middle",
        ),
        use_cases=(
            *model_use_cases,
            "test an inferred structure (separability, symmetry, a scale per coordinate) by "
            "evaluating the points it predicts",
            "analysis only (max_evaluations=0): residuals of a fit, noise estimates from repeated "
            "points, the spread of the best values, before deciding what to run",
        ),
        regime=Regime(
            dimensions="any n; the code's own cost is bounded by timeout_s",
            noise="the code decides how to treat noise; repeated points in X expose it",
            budget="the analysis costs no evaluations; each candidate costs one",
        ),
        preconditions=(
            "the code runs without an error within timeout_s",
            "`candidates`, when set, is a list of finite points of length n",
        ),
        requires_observations=(),
        parameters=(
            ParamSpec(
                name="code",
                kind="text",
                description=(
                    f"Python source run once as a script {code_names} print what you want to "
                    "read and set `candidates` to the points to evaluate."
                ),
                required=True,
                freedom="program",
                max_length=20_000,
            ),
            ParamSpec(
                name="max_evaluations",
                kind="integer",
                description="At most this many candidates are evaluated, in order; 0 = analysis only.",
                minimum=0,
                maximum=20,
                default=20,
                freedom="count",
            ),
            ParamSpec(
                name="timeout_s",
                kind="number",
                description="CPU seconds the code may use.",
                minimum=1,
                maximum=30,
                default=10,
            ),
        ),
        degrees_of_freedom="the code itself: which model, which hypothesis, which points",
        output_kind="campaign",
        max_batch=1,
        budget_cost="no evaluations for the analysis; one objective evaluation per candidate, at most max_evaluations",
        determinism="the code's own; `rng` is seeded from the per-campaign channel",
        rng_scope="the per-campaign channel seeds the code's `rng`",
        validation=(
            "every candidate is validated against the step guard like any point; a candidate of "
            "the wrong length or not finite refuses the whole call at no cost",
        ),
        safeguards=(
            "the code runs in a separate Python process with a cleared environment, a fresh "
            "working directory, CPU and file-size limits, a wall timeout and an audit hook that "
            "refuses files, network, subprocesses, threads and ctypes: best-effort isolation, "
            "not an operating-system sandbox",
            "the code sees a copy of the ledger and cannot change kernel state; only its "
            "candidates are evaluated, each through the kernel transaction",
            "the kernel radius is held: a candidate from agent code never resizes the trust region",
        ),
        success_signal="an evaluated candidate improves on the incumbent as the analysis predicted",
        failure_modes=(
            "an error or timeout in the code: a precondition error with its traceback; nothing is "
            "spent",
            "a model fitted far from where its minimiser lies is an extrapolation",
            "candidates beyond the step guard are skipped",
        ),
        fallback="a call whose code fails returns a precondition error and spends nothing",
        interactions=(
            "the radius is held; a trust region resumed after an improving candidate rebuilds "
            "around the new incumbent"
        ),
        good_examples=(
            *model_examples,
            Example({"code": "order = np.argsort(np.where(valid, F, np.inf))[:5]\nprint(X[order], F[order])",
                     "max_evaluations": 0},
                    "analysis only: read the five best points before choosing a campaign"),
        ),
        bad_examples=(
            Example({"code": "candidates = rng.normal(size=(20, n))", "max_evaluations": 20},
                    "twenty random points with no hypothesis behind them"),
            *helper_bad_examples,
        ),
    )


RUN_ANALYSIS = _run_analysis_manual(helpers=True)
RUN_ANALYSIS_NO_HELPERS = _run_analysis_manual(helpers=False)


# =====================================================================
# The shared decision space (nexteval.toolset/1)
# =====================================================================

#: The toolset catalog: the method tools above, with the trust-region and
#: Newton-jump manuals describing the textbook kernel defaults nexteval.toolset/1 runs
#: with; two versions under the ``analysis_helpers`` option.
TOOLSET_CATALOG_VERSION = "1.0"
TOOLSET_NO_HELPERS_CATALOG_VERSION = "1.0-nohelpers"


def _textbook_trust_region_manual() -> ToolManual:
    from dataclasses import replace

    def param(spec: ParamSpec) -> ParamSpec:
        if spec.name == "npt":
            return replace(spec, description=(
                "Interpolation-set size: 'minimal' n+2, 'standard' 2n+1, 'full' (n+1)(n+2)/2; "
                "'auto' is standard (2n+1) in every dimension."))
        if spec.name == "stall_limit":
            return replace(spec, description=(
                "Stop after this many consecutive non-improving model steps (default 2n+1)."))
        return spec

    base = RUN_TRUST_REGION
    return replace(
        base,
        summary=(
            "Run up to `max_evaluations` iterations of the kernel's model-based trust-region "
            "method (minimum-Frobenius-norm quadratic models, ratio test, geometry repair, "
            "two-radius resolution control) and report every step. The run's initial radius is "
            "1.0 (SciPy COBYQA's default); the resolution reduces by tenths down to rhoend. A "
            "fresh non-finite value is measured once more before the region concludes anything "
            "from it."
        ),
        equations=tuple(e for e in base.equations if not e.startswith("noise floor")) + (
            "point to drop: largest |Lagrange value| x max(1, (distance / max(0.1 delta, rho))^2)^3 "
            "(NEWUOA)",
        ),
        parameters=tuple(param(spec) for spec in base.parameters),
        safeguards=tuple(
            s.replace("; at a noise floor (below) only at the cap or when the budget ends", "")
            for s in base.safeguards
            if "quadratic_consistent" not in s and "tells noise from resolution" not in s),
        success_signal=("the report's f_best_after is below f_best_before with ratios near 1 and "
                        "delta growing; the report's `phase` (building, progressing, resolving, "
                        "stalled) names what the slice spent its evaluations on"),
        failure_modes=tuple(f for f in base.failure_modes if "noise_floor" not in f),
        interactions=("writes the trust_region entry of the method book (delta, rho, carried "
                      "curvature, interpolation set) for a later resume; the kernel radius follows "
                      "delta"),
    )


RUN_TRUST_REGION_TEXTBOOK = _textbook_trust_region_manual()


def _textbook_newton_jump_manual() -> ToolManual:
    from dataclasses import replace

    return replace(NEWTON_JUMP, interactions=(
        "the kernel radius is held; resume the trust region afterwards to refine or to recover"))


NEWTON_JUMP_TEXTBOOK = _textbook_newton_jump_manual()
_TEXTBOOK_REPLACED = {RUN_TRUST_REGION.tool_id: RUN_TRUST_REGION_TEXTBOOK, NEWTON_JUMP.tool_id: NEWTON_JUMP_TEXTBOOK}
TOOLSET_CAMPAIGN_MANUALS: tuple[ToolManual, ...] = tuple(
    _TEXTBOOK_REPLACED.get(manual.tool_id, manual)
    for manual in CAMPAIGN_MANUALS + (RUN_GLOBAL_SURROGATE, RUN_ANALYSIS))
TOOLSET_NO_HELPERS_CAMPAIGN_MANUALS: tuple[ToolManual, ...] = tuple(
    _TEXTBOOK_REPLACED.get(manual.tool_id, manual)
    for manual in CAMPAIGN_MANUALS + (RUN_GLOBAL_SURROGATE, RUN_ANALYSIS_NO_HELPERS))
