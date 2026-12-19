"""Core result dataclasses for APSIDAL."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class FineMapResult:
    """Output container for single-locus and multi-ancestry fine-mapping."""

    pip: np.ndarray
    alpha: np.ndarray
    mu: np.ndarray
    mu2: np.ndarray
    lbf: np.ndarray
    lbf_variable: np.ndarray
    credible_sets: list[dict[str, Any]]
    prior_weights: np.ndarray
    beta_mean: np.ndarray
    sigma2: float
    s_mismatch: float
    tau2_inf: float
    outlier_prob: np.ndarray
    flip_prob: np.ndarray
    elbo: float
    converged: bool
    n_iter: int
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class ColocResult:
    """Output container for pairwise empirical-Bayes colocalization."""

    pp_h0: float
    pp_h1: float
    pp_h2: float
    pp_h3: float
    pp_h4: float
    snp_pp_h4: np.ndarray
    rho_overlap: float
    priors: dict[str, float]
    diagnostics: dict[str, Any] = field(default_factory=dict)
