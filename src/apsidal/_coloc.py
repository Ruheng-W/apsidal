"""Overlap-adjusted empirical-Bayes multi-trait colocalization."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import rankdata

from ._finemap import (
    _solve_single_locus,
)
from . import _native
from ._spectral import (
    logsumexp_1d,
    prepare_spectral_ld,
    softmax_1d,
    spectral_variance,
    validate_optional_n,
    validate_runtime_args,
    validate_z_R,
)
from ._types import ColocResult, FineMapResult

# Bounded symmetric single-locus default prior (used only when no batch EM is supplied)
def _validate_rho(rho_overlap: float | None) -> float | None:
    if rho_overlap is None:
        return None
    if isinstance(rho_overlap, bool):
        raise ValueError("rho_overlap must be finite and in (-1, 1)")
    rv = float(rho_overlap)
    if not math.isfinite(rv) or abs(rv) >= 1.0:
        raise ValueError(f"rho_overlap must be finite and in (-1, 1), got {rho_overlap!r}")
    return rv


def _default_locus_priors(p: int) -> dict[str, float]:
    # Per-SNP probability scale p1_snp = 1e-4 -> per-locus ~ p*1e-4, smooth & bounded
    p1 = float(np.clip(p * 1e-4, 1e-3, 0.25))
    p2 = p1
    p3 = p1 * p2
    p4 = 0.05 * p1
    p0 = max(1e-6, 1.0 - p1 - p2 - p3 - p4)
    tot = p0 + p1 + p2 + p3 + p4
    return {"p0": p0 / tot, "p1": p1 / tot, "p2": p2 / tot, "p3": p3 / tot, "p4": p4 / tot}


def _estimate_rho_overlap(
    z1: np.ndarray,
    z2: np.ndarray,
    R: np.ndarray,
    fit1: FineMapResult,
    fit2: FineMapResult,
    device: str | None = None,
) -> float:
    """Robust empirical-Bayes sample-overlap correlation from whitened spectral residuals."""
    spec = prepare_spectral_ld(R, device=device)
    U, lam = spec.U, spec.lam
    r1 = z1 - spec.R @ fit1.beta_mean
    r2 = z2 - spec.R @ fit2.beta_mean
    d1 = spectral_variance(lam, max(1.0, fit1.sigma2), fit1.s_mismatch, fit1.tau2_inf, float(fit1.diagnostics.get('s_half', 0.0)))
    d2 = spectral_variance(lam, max(1.0, fit2.sigma2), fit2.s_mismatch, fit2.tau2_inf, float(fit2.diagnostics.get('s_half', 0.0)))

    pos = lam > 1e-6 * max(1.0, float(np.max(lam)))
    m = int(np.sum(pos))
    if m < 10:
        return 0.0
    u1 = (U.T @ r1)[pos] / np.sqrt(d1[pos])
    u2 = (U.T @ r2)[pos] / np.sqrt(d2[pos])
    if float(np.std(u1)) < 1e-12 or float(np.std(u2)) < 1e-12:
        return 0.0

    # Moran's exact Spearman-to-Pearson transform for bivariate normal (robust to residual outliers)
    rk1 = rankdata(u1)
    rk2 = rankdata(u2)
    rk1 -= np.mean(rk1)
    rk2 -= np.mean(rk2)
    den = float(np.sqrt(np.sum(rk1 * rk1) * np.sum(rk2 * rk2)))
    if den <= 1e-12:
        return 0.0
    rs = float(np.clip(np.sum(rk1 * rk2) / den, -0.999, 0.999))
    rho_raw = float(np.clip(2.0 * math.sin(math.pi * rs / 6.0), -0.95, 0.95))

    # James-Stein positive-part empirical-Bayes shrinkage toward 0 (var(rho_hat) ~ 1 / m)
    snr2 = m * rho_raw * rho_raw
    shrink = max(0.0, 1.0 - 1.0 / max(snr2, 1e-12))
    return float(np.clip(rho_raw * shrink, -0.95, 0.95))


def _probe_single_effect(
    z: np.ndarray,
    R: np.ndarray,
    fit: FineMapResult,
    v_alt_prior: float = 64.0,
    device: str | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Evaluate proper non-null single-effect log-BF under alternative variance V_alt > 0.

    Using a strictly positive alternative prior variance avoids the degenerate V = 0 tie
    where H1/H2 collapse onto H0 in empirical-Bayes colocalization EM.
    """
    spec = prepare_spectral_ld(R, device=device)
    d = spectral_variance(spec.lam, max(1.0, fit.sigma2), fit.s_mismatch, fit.tau2_inf, float(fit.diagnostics.get('s_half', 0.0)))
    inv_d = 1.0 / d
    a = np.maximum(spec.U2 @ ((spec.lam * spec.lam) * inv_d), 0.0)
    uz = spec.U.T @ z
    c = spec.U @ ((spec.lam * inv_d) * uz)
    vl = max(16.0, float(v_alt_prior))
    pos = a > 1e-12
    lv = np.full(z.shape[0], -0.5 * math.log1p(vl), dtype=np.float64)
    if np.any(pos):
        av = a[pos] * vl
        z2 = (c[pos] * c[pos]) / a[pos]
        lv[pos] = 0.5 * (-np.log1p(av) + z2 * (av / (1.0 + av)))
    return lv, vl, uz


def _pair_lbfs_independent(
    lv1: np.ndarray,
    lv2: np.ndarray,
    lp1: np.ndarray,
    lp2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Wallace-SuSiE log-BFs (H0..H4) and conditional log snp_pp_h4 for rho = 0."""
    lp1 = lp1 - logsumexp_1d(lp1)
    lp2 = lp2 - logsumexp_1d(lp2)
    lp_h4 = lp1 + lp2
    lp_h4 = lp_h4 - logsumexp_1d(lp_h4)

    lbf1 = logsumexp_1d(lp1 + lv1)
    lbf2 = logsumexp_1d(lp2 + lv2)

    joint_h4 = lp_h4 + lv1 + lv2
    lbf4 = logsumexp_1d(joint_h4)

    # H3: i != j under independent prior pi1_i * pi2_j / (1 - sum_j pi1_j * pi2_j)
    diag_log = logsumexp_1d(lp1 + lp2 + lv1 + lv2)
    tot_log = lbf1 + lbf2
    if tot_log > diag_log + 1e-12:
        num_h3 = tot_log + math.log(-math.expm1(diag_log - tot_log))
    else:
        num_h3 = -1e12
    pi1 = np.exp(lp1)
    pi2 = np.exp(lp2)
    denom_h3 = max(1e-12, 1.0 - float(np.sum(pi1 * pi2)))
    lbf3 = (num_h3 - math.log(denom_h3)) if math.isfinite(num_h3) else -1e12

    return np.array([0.0, lbf1, lbf2, lbf3, lbf4], dtype=np.float64), joint_h4


def _pair_lbfs_overlap(
    R: np.ndarray,
    ur1: np.ndarray,
    ur2: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    v1: float,
    v2: float,
    rho: float,
    lp1: np.ndarray,
    lp2: np.ndarray,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2x2 overlap-adjusted bivariate log-BFs (H0..H4) under common H0 denominator."""
    spec = prepare_spectral_ld(R, device=device)
    U, U2, lam = spec.U, spec.U2, spec.lam
    p = lam.shape[0]
    lp1 = lp1 - logsumexp_1d(lp1)
    lp2 = lp2 - logsumexp_1d(lp2)
    lp_h4 = lp1 + lp2
    lp_h4 = lp_h4 - logsumexp_1d(lp_h4)

    inv_1m = 1.0 / max(1e-6, 1.0 - rho * rho)
    w1 = lam / d1
    w2 = lam / d2
    w12 = rho * lam / np.sqrt(d1 * d2)

    a11 = inv_1m * np.maximum(U2 @ (lam * w1), 0.0)
    a22 = inv_1m * np.maximum(U2 @ (lam * w2), 0.0)
    c1 = inv_1m * (U @ (w1 * ur1 - w12 * ur2))
    c2 = inv_1m * (U @ (w2 * ur2 - w12 * ur1))

    # H1 (V2 = 0)
    if v1 > 1e-12:
        av1 = a11 * v1
        lv1 = 0.5 * (-np.log1p(av1) + (c1 * c1) * v1 / (1.0 + av1))
    else:
        lv1 = np.zeros(p, dtype=np.float64)
    lbf1 = logsumexp_1d(lp1 + lv1)

    # H2 (V1 = 0)
    if v2 > 1e-12:
        av2 = a22 * v2
        lv2 = 0.5 * (-np.log1p(av2) + (c2 * c2) * v2 / (1.0 + av2))
    else:
        lv2 = np.zeros(p, dtype=np.float64)
    lbf2 = logsumexp_1d(lp2 + lv2)

    if v1 <= 1e-12 or v2 <= 1e-12:
        joint_h4 = lp_h4 + lv1 + lv2
        return np.array([0.0, lbf1, lbf2, lbf1 + lbf2, logsumexp_1d(joint_h4)], dtype=np.float64), joint_h4

    # H4 (i == j)
    a12_diag = -inv_1m * (U2 @ (lam * w12))
    m11 = a11 * v1 + 1.0
    m22 = a22 * v2 + 1.0
    m12 = a12_diag * math.sqrt(v1 * v2)
    det_s = np.maximum(m11 * m22 - m12 * m12, 1e-12)
    # Scaled score s1 = sqrt(v1)*c1, s2 = sqrt(v2)*c2
    s1 = math.sqrt(v1) * c1
    s2 = math.sqrt(v2) * c2
    quad_h4 = (m22 * s1 * s1 + m11 * s2 * s2 - 2.0 * m12 * s1 * s2) / det_s
    lv4 = 0.5 * (-np.log(det_s) + quad_h4)
    joint_h4 = lp_h4 + lv4
    lbf4 = logsumexp_1d(joint_h4)

    # H3 (i != j): restrict exact off-diagonal 2x2 interaction to top candidate SNPs for speed
    # Evaluate exact full p x p for p <= 2048; top-512 candidates per trait above 2048
    k_top = p if p <= 2048 else min(p, 512)
    if k_top == p:
        idx1 = np.arange(p, dtype=np.int64)
        idx2 = idx1
    else:
        idx1 = np.argsort(-(lp1 + lv1), kind="mergesort")[:k_top].astype(np.int64)
        idx2 = np.argsort(-(lp2 + lv2), kind="mergesort")[:k_top].astype(np.int64)
    lw12 = lam * w12
    A12_sub = -inv_1m * ((U[idx1] * lw12[None, :]) @ U[idx2].T)
    sqrt_v12 = math.sqrt(v1 * v2)
    row_lse = None
    if backend != "numpy":
        nt = 4 if (n_threads is None and k_top >= 256) else max(1, int(n_threads or 1))
        row_lse = _native.coloc_h3_rows(
            m11[idx1], m22[idx2], s1[idx1], s2[idx2], lp1[idx1], lp2[idx2],
            A12_sub, idx1, idx2, sqrt_v12, n_threads=nt,
        )
    if row_lse is not None:
        num_h3 = logsumexp_1d(row_lse)
    else:
        m11_s = m11[idx1][:, None]
        m22_s = m22[idx2][None, :]
        m12_s = A12_sub * sqrt_v12
        det_sub = np.maximum(m11_s * m22_s - m12_s * m12_s, 1e-12)
        s1_s = s1[idx1][:, None]
        s2_s = s2[idx2][None, :]
        quad_sub = (m22_s * s1_s * s1_s + m11_s * s2_s * s2_s - 2.0 * m12_s * s1_s * s2_s) / det_sub
        lv3_sub = 0.5 * (-np.log(det_sub) + quad_sub) + lp1[idx1][:, None] + lp2[idx2][None, :]
        same = idx1[:, None] == idx2[None, :]
        lv3_sub = np.where(same, -np.inf, lv3_sub)
        num_h3 = logsumexp_1d(lv3_sub.ravel())
    pi1 = np.exp(lp1)
    pi2 = np.exp(lp2)
    denom_h3 = max(1e-12, 1.0 - float(np.sum(pi1 * pi2)))
    lbf3 = (num_h3 - math.log(denom_h3)) if math.isfinite(num_h3) else -1e12

    return np.array([0.0, lbf1, lbf2, lbf3, lbf4], dtype=np.float64), joint_h4


def _compute_pair_components(
    z1: np.ndarray,
    z2: np.ndarray,
    R: np.ndarray,
    R2: np.ndarray | None,
    fit1: FineMapResult,
    fit2: FineMapResult,
    rho_override: float | None,
    v_alt1: float = 64.0,
    v_alt2: float = 64.0,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], float]:
    """Compute list of (lbf_5vec, joint_log_snp_h4) across all active component pairs (l, m)."""
    same_ld = R2 is None
    if not same_ld:
        rho = 0.0 if rho_override is None else float(np.clip(rho_override, -0.95, 0.95))
    elif rho_override is not None:
        rho = float(np.clip(rho_override, -0.95, 0.95))
    else:
        rho = _estimate_rho_overlap(z1, z2, R, fit1, fit2, device=device)

    p = z1.shape[0]
    lp1 = np.log(np.maximum(fit1.prior_weights, 1e-300))
    lp2 = np.log(np.maximum(fit2.prior_weights, 1e-300))

    # Extract active components (or 1 fallback probe when no component entered)
    def get_comps(z: np.ndarray, R_m: np.ndarray, fit: FineMapResult, v_alt: float):
        spec = prepare_spectral_ld(R_m, device=device)
        d = spectral_variance(spec.lam, max(1.0, fit.sigma2), fit.s_mismatch, fit.tau2_inf, float(fit.diagnostics.get('s_half', 0.0)))
        uz = spec.U.T @ z
        L = fit.alpha.shape[0]
        comps = []
        if L > 0:
            b_all = fit.alpha * fit.mu  # (L, p)
            b_tot = np.sum(b_all, axis=0)
            for l in range(L):
                lv = fit.lbf_variable[l]
                b_other = b_tot - b_all[l]
                ur_l = uz - spec.lam * (spec.U.T @ b_other)
                # Recover approximate prior variance V_l from E[beta^2 | gamma]
                vl = float(np.sum(fit.alpha[l] * fit.mu2[l]))
                comps.append((lv, max(16.0, vl), ur_l))
        if not comps:
            lv, vl, ur_0 = _probe_single_effect(z, R_m, fit, v_alt_prior=v_alt, device=device)
            comps.append((lv, vl, ur_0))
        return comps, d

    c1_list, d1 = get_comps(z1, R, fit1, v_alt1)
    c2_list, d2 = get_comps(z2, R if R2 is None else R2, fit2, v_alt2)

    # Keep top 8 components per trait by max lbf for speed while staying exact for typical loci
    if len(c1_list) > 8:
        c1_list.sort(key=lambda t: -float(np.max(t[0])))
        c1_list = c1_list[:8]
    if len(c2_list) > 8:
        c2_list.sort(key=lambda t: -float(np.max(t[0])))
        c2_list = c2_list[:8]

    use_overlap = same_ld and abs(rho) > 1e-3
    pair_entries: list[tuple[np.ndarray, np.ndarray]] = []
    for lv1, v1, ur1 in c1_list:
        for lv2, v2, ur2 in c2_list:
            if use_overlap:
                lbf5, jh4 = _pair_lbfs_overlap(R, ur1, ur2, d1, d2, v1, v2, rho, lp1, lp2, device=device, backend=backend, n_threads=n_threads)
            else:
                lbf5, jh4 = _pair_lbfs_independent(lv1, lv2, lp1, lp2)
            pair_entries.append((lbf5, jh4))
    return pair_entries, rho


def _select_best_pair(
    pair_entries: list[tuple[np.ndarray, np.ndarray]],
    log_priors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select the component pair with highest PP.H4 (ties broken by highest non-null evidence)."""
    best_pp = None
    best_lbf5 = None
    best_jh4 = None
    best_key = (-1.0, -np.inf)
    for lbf5, jh4 in pair_entries:
        post = softmax_1d(log_priors + lbf5)
        key = (float(post[4]), float(1.0 - post[0]))
        if key > best_key:
            best_key = key
            best_pp = post
            best_lbf5 = lbf5
            best_jh4 = jh4
    assert best_pp is not None and best_lbf5 is not None and best_jh4 is not None
    return best_pp, best_lbf5, best_jh4


def coloc(
    z1: np.ndarray,
    z2: np.ndarray,
    R: np.ndarray,
    n1: float | None = None,
    n2: float | None = None,
    R2: np.ndarray | None = None,
    fit1: FineMapResult | None = None,
    fit2: FineMapResult | None = None,
    rho_overlap: float | None = None,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
) -> ColocResult:
    """Zero-tuning-knob overlap-adjusted pairwise colocalization."""
    device, be, nt = validate_runtime_args(device, backend, n_threads)
    n1 = validate_optional_n(n1, "n1")
    n2 = validate_optional_n(n2, "n2")
    rho_overlap = _validate_rho(rho_overlap)
    z1_a, R1_a = validate_z_R(z1, R)
    if R2 is not None:
        z2_a, R2_a = validate_z_R(z2, R2)
    else:
        z2_a = np.asarray(z2, dtype=np.float64)
        if z2_a.shape != z1_a.shape or not np.all(np.isfinite(z2_a)) or np.any(np.abs(z2_a) > 1e100):
            raise ValueError("z2 must match z1 shape and contain finite values <= 1e100")
        R2_a = None

    if z1_a.shape != z2_a.shape:
        raise ValueError("z1 and z2 must have identical length")
    p = z1_a.shape[0]

    f1 = fit1 if fit1 is not None else _solve_single_locus(z1_a, R1_a, n=n1, device=device, backend=be, n_threads=nt)
    f2 = fit2 if fit2 is not None else _solve_single_locus(z2_a, R1_a if R2_a is None else R2_a, n=n2, device=device, backend=be, n_threads=nt)

    priors = _default_locus_priors(p)
    lp = np.log(np.array([priors[f"p{k}"] for k in range(5)], dtype=np.float64))
    pair_entries, rho = _compute_pair_components(z1_a, z2_a, R1_a, R2_a, f1, f2, rho_overlap, device=device, backend=be, n_threads=n_threads)
    pp, lbf5, jh4 = _select_best_pair(pair_entries, lp)
    snp_pp = softmax_1d(jh4)

    return ColocResult(
        pp_h0=float(pp[0]),
        pp_h1=float(pp[1]),
        pp_h2=float(pp[2]),
        pp_h3=float(pp[3]),
        pp_h4=float(pp[4]),
        snp_pp_h4=snp_pp,
        rho_overlap=float(rho),
        priors=priors,
        diagnostics={
            "n_component_pairs": int(len(pair_entries)),
            "lbf_h1": float(np.clip(lbf5[1], -1e12, 1e12)) if math.isfinite(float(lbf5[1])) else -1e12,
            "lbf_h2": float(np.clip(lbf5[2], -1e12, 1e12)) if math.isfinite(float(lbf5[2])) else -1e12,
            "lbf_h3": float(np.clip(lbf5[3], -1e12, 1e12)) if math.isfinite(float(lbf5[3])) else -1e12,
            "lbf_h4": float(np.clip(lbf5[4], -1e12, 1e12)) if math.isfinite(float(lbf5[4])) else -1e12,
            "rho_estimated": bool(rho_overlap is None),
        },
    )


def coloc_batch(
    pairs: list[dict[str, Any]],
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
) -> dict[str, Any]:
    """Batch empirical-Bayes colocalization learning (p0..p4) directly via EM."""
    device, be, nt = validate_runtime_args(device, backend, n_threads)
    n_pairs = len(pairs)
    if n_pairs == 0:
        return {
            "results": [],
            "learned_priors": {"p0": 0.2, "p1": 0.2, "p2": 0.2, "p3": 0.2, "p4": 0.2},
            "diagnostics": {"n_pairs": 0, "em_iters": 0},
        }

    prepared = []
    active_v1: list[float] = []
    active_v2: list[float] = []
    for idx_p, item in enumerate(pairs):
        if not isinstance(item, dict) or "z1" not in item or "z2" not in item or "R" not in item:
            raise ValueError(f"pairs[{idx_p}] must be a dict containing 'z1', 'z2', and 'R'")
        z1_a, R1_a = validate_z_R(item["z1"], item["R"])
        R2_in = item.get("R2")
        if R2_in is not None:
            z2_a, R2_a = validate_z_R(item["z2"], R2_in)
        else:
            z2_a = np.asarray(item["z2"], dtype=np.float64)
            if not np.all(np.isfinite(z2_a)) or np.any(np.abs(z2_a) > 1e100):
                raise ValueError("z2 contains non-finite or extreme values in coloc_batch")
            R2_a = None
        if z2_a.ndim != 1 or z2_a.shape != z1_a.shape:
            raise ValueError("z1 and z2 must have identical 1D shape in coloc_batch")
        validate_optional_n(item.get("n1"), "n1")
        validate_optional_n(item.get("n2"), "n2")
        _validate_rho(item.get("rho_overlap"))
        f1 = item["fit1"] if item.get("fit1") is not None else _solve_single_locus(z1_a, R1_a, n=item.get("n1"), device=device, backend=be, n_threads=nt)
        f2 = item["fit2"] if item.get("fit2") is not None else _solve_single_locus(z2_a, R1_a if R2_a is None else R2_a, n=item.get("n2"), device=device, backend=be, n_threads=nt)
        prepared.append((z1_a, z2_a, R1_a, R2_a, f1, f2, item.get("rho_overlap")))
        if f1.alpha.shape[0] > 0:
            active_v1.extend(float(np.sum(f1.alpha[l] * f1.mu2[l])) for l in range(f1.alpha.shape[0]))
        if f2.alpha.shape[0] > 0:
            active_v2.extend(float(np.sum(f2.alpha[l] * f2.mu2[l])) for l in range(f2.alpha.shape[0]))

    v_alt1 = float(np.clip(np.median(active_v1), 16.0, 1e4)) if active_v1 else 64.0
    v_alt2 = float(np.clip(np.median(active_v2), 16.0, 1e4)) if active_v2 else 64.0

    all_entries: list[list[tuple[np.ndarray, np.ndarray]]] = []
    all_rhos: list[float] = []
    all_ps: list[int] = []
    for z1_a, z2_a, R1_a, R2_a, f1, f2, rho_ov in prepared:
        entries, rho = _compute_pair_components(
            z1_a, z2_a, R1_a, R2_a, f1, f2, rho_ov, v_alt1=v_alt1, v_alt2=v_alt2,
            device=device, backend=be, n_threads=n_threads,
        )
        all_entries.append(entries)
        all_rhos.append(rho)
        all_ps.append(z1_a.shape[0])

    # EM with weak symmetric Dirichlet regularization (alpha_k = 0.25) so sparse/dense batches adapt sharply
    pi = np.array([0.4, 0.2, 0.2, 0.1, 0.1], dtype=np.float64)
    pseudo = np.array([0.25, 0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    em_iters = 0
    for em_iters in range(1, 51):
        lp = np.log(np.maximum(pi, 1e-12))
        counts = pseudo.copy()
        for entries in all_entries:
            pp, _, _ = _select_best_pair(entries, lp)
            counts += pp
        pi_new = counts / np.sum(counts)
        if float(np.max(np.abs(pi_new - pi))) < 1e-5:
            pi = pi_new
            break
        pi = pi_new

    learned = {f"p{k}": float(pi[k]) for k in range(5)}
    lp = np.log(np.maximum(pi, 1e-12))
    results: list[ColocResult] = []
    for entries, rho in zip(all_entries, all_rhos):
        pp, lbf5, jh4 = _select_best_pair(entries, lp)
        results.append(
            ColocResult(
                pp_h0=float(pp[0]),
                pp_h1=float(pp[1]),
                pp_h2=float(pp[2]),
                pp_h3=float(pp[3]),
                pp_h4=float(pp[4]),
                snp_pp_h4=softmax_1d(jh4),
                rho_overlap=float(rho),
                priors=dict(learned),
                diagnostics={
                    "n_component_pairs": int(len(entries)),
                    "lbf_h1": float(np.clip(lbf5[1], -1e12, 1e12)) if math.isfinite(float(lbf5[1])) else -1e12,
                    "lbf_h2": float(np.clip(lbf5[2], -1e12, 1e12)) if math.isfinite(float(lbf5[2])) else -1e12,
                    "lbf_h3": float(np.clip(lbf5[3], -1e12, 1e12)) if math.isfinite(float(lbf5[3])) else -1e12,
                    "lbf_h4": float(np.clip(lbf5[4], -1e12, 1e12)) if math.isfinite(float(lbf5[4])) else -1e12,
                },
            )
        )

    return {
        "results": results,
        "learned_priors": learned,
        "diagnostics": {
            "n_pairs": int(n_pairs),
            "em_iters": int(em_iters),
            "mean_rho_overlap": float(np.mean(all_rhos)),
        },
    }


def coloc_multi(
    z_list: list[np.ndarray],
    R: np.ndarray,
    n_list: list[float] | None = None,
    trait_names: list[str] | None = None,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
) -> dict[str, Any]:
    """Multi-trait colocalization returning colocalized trait clusters, pairwise PP.H4, and rho."""
    device, be, nt_arg = validate_runtime_args(device, backend, n_threads)
    T = len(z_list)
    if T < 2:
        raise ValueError("coloc_multi requires at least 2 traits")
    names: list[str | int] = list(trait_names) if trait_names is not None else list(range(T))
    if len(names) != T:
        raise ValueError("trait_names length mismatch")
    if n_list is not None and len(n_list) != T:
        raise ValueError("n_list length mismatch")

    R_a = np.asarray(R, dtype=np.float64)
    z_arrs = []
    fits = []
    for t in range(T):
        zt, _ = validate_z_R(z_list[t], R_a)
        z_arrs.append(zt)
        n_t = validate_optional_n(n_list[t], f"n_list[{t}]") if (n_list is not None and n_list[t] is not None) else None
        fits.append(_solve_single_locus(zt, R_a, n=n_t, device=device, backend=be, n_threads=nt_arg))

    p = z_arrs[0].shape[0]
    pw_h4 = np.eye(T, dtype=np.float64)
    rho_mat = np.eye(T, dtype=np.float64)
    pair_res: dict[tuple[int, int], ColocResult] = {}

    for i in range(T):
        for j in range(i + 1, T):
            ni = float(n_list[i]) if (n_list is not None and n_list[i] is not None) else None
            nj = float(n_list[j]) if (n_list is not None and n_list[j] is not None) else None
            cr = coloc(z_arrs[i], z_arrs[j], R_a, n1=ni, n2=nj, fit1=fits[i], fit2=fits[j], device=device, backend=be, n_threads=n_threads)
            pw_h4[i, j] = pw_h4[j, i] = cr.pp_h4
            rho_mat[i, j] = rho_mat[j, i] = cr.rho_overlap
            pair_res[(i, j)] = cr

    # Complete-linkage / minimum-pairwise-PP.H4 greedy clustering
    # Start with singleton clusters; merge pair (C1, C2) maximizing min_{a in C1, b in C2} pw_h4[a, b]
    active: list[list[int]] = [[t] for t in range(T)]
    while len(active) >= 2:
        best_score = 0.0
        best_pair = (-1, -1)
        for ci in range(len(active)):
            for cj in range(ci + 1, len(active)):
                vals = [pw_h4[a, b] for a in active[ci] for b in active[cj]]
                sc = float(min(vals))
                if sc > best_score:
                    best_score = sc
                    best_pair = (ci, cj)
        if best_score < 0.5 or best_pair[0] < 0:
            break
        ci, cj = best_pair
        merged = sorted(active[ci] + active[cj])
        active[ci] = merged
        del active[cj]

    # Build output cluster dicts for multi-trait clusters (and compute combined snp_pp)
    lp = np.full(p, -math.log(p), dtype=np.float64)
    clusters: list[dict[str, Any]] = []
    for clu in active:
        if len(clu) < 2:
            continue
        pair_vals = [pw_h4[a, b] for idx_a, a in enumerate(clu) for b in clu[idx_a + 1 :]]
        post = float(np.clip(min(pair_vals), 0.0, 1.0))
        # Aggregate log-probabilities of shared SNP across member pairs
        log_sp = lp.copy()
        for idx_a, a in enumerate(clu):
            for b in clu[idx_a + 1 :]:
                sp_ab = np.maximum(pair_res[(a, b)].snp_pp_h4, 1e-300)
                log_sp += np.log(sp_ab)
        snp_pp = softmax_1d(log_sp)
        clusters.append({
            "traits": [names[t] for t in clu],
            "trait_indices": [int(t) for t in clu],
            "posterior": post,
            "mean_pairwise_pp_h4": float(np.mean(pair_vals)),
            "top_snp": int(np.argmax(snp_pp)),
            "snp_pp": snp_pp.tolist(),
        })
    clusters.sort(key=lambda d: (-d["posterior"], -len(d["traits"])))

    return {
        "clusters": clusters,
        "pairwise_pp_h4": pw_h4.tolist(),
        "rho_matrix": rho_mat.tolist(),
        "diagnostics": {
            "n_traits": int(T),
            "n_clusters": int(len(clusters)),
            "n_variants": int(p),
        },
    }
