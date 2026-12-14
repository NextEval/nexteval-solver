"""Trusted numerical library shared by the kernel and the tools.

Everything here is a pure function of explicit arguments: no solver state, no
I/O, no randomness beyond an explicitly passed generator. Both the kernel
(radius policy, model-quality probe) and the proposal tools consume the *same*
implementations, so the model the policy inspects is exactly the model the
kernel scores a step against.
"""
from .bases import (
    coordinate_basis,
    maximal_positive_basis,
    minimal_positive_basis,
    model_aligned_basis,
    orthogonal_random_basis,
)
from .covariance import CovarianceEstimate, estimate_covariance
from .design import design_points
from .estimators import central_difference, forward_difference, smoothing_gradient
from .model import (
    FitReport,
    PolynomialModel,
    fit_model,
    model_classes,
    parameter_count,
    select_model_class,
)
from .trust_region import cauchy_step, trust_region_step

__all__ = [
    "CovarianceEstimate",
    "FitReport",
    "PolynomialModel",
    "cauchy_step",
    "central_difference",
    "coordinate_basis",
    "design_points",
    "estimate_covariance",
    "fit_model",
    "forward_difference",
    "maximal_positive_basis",
    "minimal_positive_basis",
    "model_aligned_basis",
    "model_classes",
    "orthogonal_random_basis",
    "parameter_count",
    "select_model_class",
    "smoothing_gradient",
    "trust_region_step",
]
