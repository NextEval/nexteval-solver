# Geometry repair

## When to use

Use geometry repair when normalized displacement vectors around the incumbent are rank deficient,
strongly anisotropic, or nearly linearly dependent.

## Required diagnostics

- Affine rank of the local point set.
- Singular values of the normalized displacement matrix.
- Current sampling radius and duplicate-point count.

## Preferred actions

Sample along a weak or missing direction before trusting a fitted local model. Normalize coordinates
by the current radius before judging conditioning.

## Failure modes

Do not confuse a small physical radius with bad geometry. Do not repeatedly add points in a direction
that is already well represented.
