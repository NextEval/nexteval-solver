# Curved valleys and anisotropic curvature

## Evidence, not identity

Suspect a curved narrow valley when the EVIDENCE says so: the quadratic
model's Hessian eigenvalue range spans orders of magnitude, coordinate
polls fail while oblique directions still improve, successful step
directions keep rotating, or the covariance estimate's principal axes are
far from the coordinate axes.

## Conditional guidance

IF that evidence is present, axis-aligned frames tend to cut across the
valley walls, and curvature-informed actions become worth testing:
`poll_set` with `basis="model_aligned"` (directions ordered from least to
most curvature), `direction_step` along `model_descent` with a modest
length, or `stochastic_probe` with `anisotropy="model_scaled"` or
`subspace="model_low_curvature"`. Where realized ratios show a
full-radius step over-shooting, a smaller `radius_fraction`/`length` is
the evidence-driven adjustment to try before abandoning the model.

## Failure modes

Judging the model by its in-sample residual: interpolation drives that to
zero regardless of how wrong the model is away from the sample.
`geometry_adequate` states only that the fit sample has rank,
conditioning, and locality — a premise, not predictive evidence; the
empirical predictive evidence is `predictive_rmse_loo` and the realized
step `ratio`. When those disagree with a confident-looking model, believe
the ratios.
