# Local model selection

## When to use

Use a local model only when its sample geometry and numerical fit are both credible at the current
radius.

## Budget-aware model complexity

A linear model has n+1 coefficients. A diagonal quadratic model has 2n+1 coefficients. A full
quadratic model has (n+1)(n+2)/2 coefficients, which is 1326 in dimension 50 and is therefore not a
generic option under a 200-evaluation budget.

## Required diagnostics

- Parameter count, sample count, rank, and design-matrix condition number.
- Fit residual and, when possible, held-out or leave-one-out prediction error.
- Predicted versus actual reduction after a model step.

## Failure modes

Do not take a large model step from a rank-deficient fit. Prefer a simpler model, geometry repair, or
direct search when the data do not support the desired model class.
