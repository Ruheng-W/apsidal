"""Spectral-tempered infinitesimal dynamic SuSiE fine-mapping solver."""
from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import exp1

from . import _native
from ._spectral import (
    FactoredLD,
    SpectralLD,
    apply_isolated_ld_variance,
    logsumexp_1d,
    pool_nullspace_summary,
    prepare_spectral_ld,
    sigmoid,
    softmax_1d,
    spectral_variance,
    _STUDENT_T3_GAUSS_SCALE,
    _chi2_median_vec,
    _student_t3_scale_vec,
    fit_spectral_basis_is,
    matern32_pool_log_lam,
    spectral_variance_scalar,
    validate_optional_n,
    validate_runtime_args,
    validate_z_R,
)
from ._types import FineMapResult

_CHI2_1_MEDIAN = 0.454936423119572
_SER_U25 = np.linspace(0.0, 1.0, 25, dtype=np.float64)
_SER_U13 = np.linspace(0.0, 1.0, 13, dtype=np.float64)
_SER_U13_INNER = _SER_U13[np.array([1, 2, 3, 4, 5, 7, 8, 9, 10, 11], dtype=np.int64)]
_SER_U13_EDGE = _SER_U13[1:-1]
_SER_NATIVE_MIN_P = 4096  # SIMD NumPy beats scalar-loop C++ below 4096 SNPs


def _ser_step(
    a: np.ndarray,
    c: np.ndarray,
    log_pi: np.ndarray,
    use_native: bool = True,
    n_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Exact empirical-Bayes single-effect regression in precision-weighted coordinates.

    Returns (alpha, mu, mu2, lbf_var, lbf_model, V_opt).
    """
    if use_native:
        nat = _native.ser_step(a, c, log_pi, _SER_U25, _SER_U13, n_threads)
        if nat is not None:
            return nat
    p = a.shape[0]
    a_min = float(a.min()) if p > 0 else 0.0
    lp_min = float(log_pi.min()) if p > 0 else -np.inf
    lp_max = float(log_pi.max()) if p > 0 else -np.inf
    all_pos = (
        p > 0
        and a_min > 1e-12
        and lp_min > -1e9
        and math.isfinite(lp_min)
        and math.isfinite(lp_max)
    )
    if all_pos:
        a_pos = a
        c_pos = c
        lp_pos = log_pi
        z2_pos = (c_pos * c_pos) / a_pos
        v_max = float((np.maximum(0.0, z2_pos - 1.0) / a_pos).max())
        if v_max <= 1e-12:
            alpha = softmax_1d(log_pi)
            zeros = np.zeros(p, dtype=np.float64)
            return alpha, zeros, zeros, zeros, 0.0, 0.0
        a_min_pos = a_min
        pos = None
    else:
        a_safe = np.maximum(a, 0.0)
        pos = (a_safe > 1e-12) & np.isfinite(log_pi) & (log_pi > -1e9)
        if not np.any(pos):
            alpha = softmax_1d(log_pi)
            zeros = np.zeros(p, dtype=np.float64)
            return alpha, zeros, zeros, zeros, 0.0, 0.0
        a_pos = a_safe[pos]
        c_pos = c[pos]
        lp_pos = log_pi[pos]
        z2_pos = (c_pos * c_pos) / a_pos
        v_max = float((np.maximum(0.0, z2_pos - 1.0) / a_pos).max())
        if v_max <= 1e-12:
            alpha = softmax_1d(log_pi)
            zeros = np.zeros(p, dtype=np.float64)
            return alpha, zeros, zeros, zeros, 0.0, 0.0
        a_min_pos = float(a_pos.min())

    v_hi = max(v_max * 4.0, 1.0 / max(a_min_pos, 1e-6))
    v_lo = max(1e-6, v_hi * 1e-8)

    # Coarse log-grid over V > 0 (in-place SIMD NumPy, zero redundant temporaries)
    v_grid = v_lo * np.exp(_SER_U25 * math.log(v_hi / v_lo))
    lp_norm = logsumexp_1d(lp_pos)

    def _eval_grid_inplace(vg: np.ndarray) -> np.ndarray:
        av = np.outer(vg, a_pos)
        tmp = np.log1p(av)
        one_p = av + 1.0
        av /= one_p
        av *= z2_pos
        av -= tmp
        av *= 0.5
        av += lp_pos
        mx = av.max(axis=1)
        av -= mx[:, None]
        np.exp(av, out=av)
        return (mx + np.log(av.sum(axis=1))) - lp_norm

    obj_g = _eval_grid_inplace(v_grid)
    best_i = int(np.argmax(obj_g))
    best_obj = float(obj_g[best_i])
    best_v = float(v_grid[best_i])

    # Fine local log-grid refinement around best_v (skip endpoints/center already in v_grid)
    lo_i = max(0, best_i - 1)
    hi_i = min(len(v_grid) - 1, best_i + 1)
    v_f0 = float(v_grid[lo_i])
    log_fr = math.log(max(float(v_grid[hi_i]) / v_f0, 1.0))
    u_f = _SER_U13_INNER if (0 < best_i < 24) else _SER_U13_EDGE
    v_fine = v_f0 * np.exp(u_f * log_fr)
    obj_f = _eval_grid_inplace(v_fine)
    bf_i = int(np.argmax(obj_f))
    if float(obj_f[bf_i]) > best_obj:
        best_obj = float(obj_f[bf_i])
        best_v = float(v_fine[bf_i])

    # Compare against null V = 0 (lbf = 0)
    if best_obj <= 1e-10 or best_v <= 0.0:
        alpha = softmax_1d(log_pi)
        zeros = np.zeros(p, dtype=np.float64)
        return alpha, zeros, zeros, zeros, 0.0, 0.0

    av_opt = a_pos * best_v
    inv1p = 1.0 / (1.0 + av_opt)
    lbf_p = 0.5 * (-np.log1p(av_opt) + z2_pos * (av_opt * inv1p))
    pv_p = best_v * inv1p
    mu_p = pv_p * c_pos
    mu2_p = mu_p * mu_p + pv_p
    logit_p = lp_pos + lbf_p
    mx_l = float(logit_p.max())
    if not math.isfinite(mx_l):
        al_p = np.full_like(logit_p, 1.0 / max(1, logit_p.size), dtype=np.float64)
        lbf_model = mx_l - lp_norm
    else:
        ex_l = np.exp(logit_p - mx_l)
        s_l = float(ex_l.sum())
        lbf_model = (mx_l + math.log(s_l)) - lp_norm
        al_p = ex_l / s_l if (s_l > 0.0 and math.isfinite(s_l)) else np.full_like(logit_p, 1.0 / max(1, logit_p.size), dtype=np.float64)

    if all_pos:
        return al_p, mu_p, mu2_p, lbf_p, float(lbf_model), float(best_v)
    assert pos is not None
    alpha = np.zeros(p, dtype=np.float64)
    alpha[pos] = al_p
    mu = np.zeros(p, dtype=np.float64)
    mu[pos] = mu_p
    mu2 = np.zeros(p, dtype=np.float64)
    mu2[pos] = mu2_p
    lbf_var = np.zeros(p, dtype=np.float64)
    lbf_var[pos] = lbf_p
    return alpha, mu, mu2, lbf_var, float(lbf_model), float(best_v)


def _estimate_noise_4(
    lam: np.ndarray,
    q: np.ndarray,
    allow_tau: bool = True,
    robust_sigma: bool = False,
    is_isolated: np.ndarray | None = None,
    lam_min_raw: float = 0.0,
    use_native: bool = True,
    n_threads: int = 1,
    n_null_implicit: int = 0,
    q_null_implicit: float = 0.0,
    lam_tail: float = 0.0,
) -> tuple[float, float, float, float]:
    """Exact 4-parameter Stieltjes-resolvent spectral MLE with smooth Hill-2 mismatch coupling."""
    p_tot = lam.shape[0] + max(0, int(n_null_implicit))
    if p_tot <= 1:
        return 1.0, 0.0, 0.0, 0.0

    lam_p, q_p, has_null, q0_bar_pool, d0_imp = pool_nullspace_summary(
        lam,
        q,
        lam_min_raw=lam_min_raw,
        is_isolated=is_isolated,
        n_null_implicit=n_null_implicit,
        q_null_implicit=q_null_implicit,
        lam_tail=lam_tail,
    )
    pos = lam_p > 0.0
    if is_isolated is not None:
        cpl = pos & (~np.asarray(is_isolated, dtype=bool))
        if int(np.sum(cpl)) >= 4:
            pos = cpl

    la = lam_p[pos]
    qa = q_p[pos]
    n_imp_null_act = d0_imp
    n_imp_pos_act = (int(n_null_implicit) - d0_imp) if (n_null_implicit > 0 and lam_tail > 0.0) else 0
    if la.size + (1 if n_imp_pos_act > 0 else 0) < 4:
        s2, s, t2 = _estimate_noise_params(
            lam, q, allow_tau=allow_tau, robust_sigma=robust_sigma,
            is_isolated=is_isolated, lam_min_raw=lam_min_raw,
            use_native=use_native, n_threads=n_threads,
            n_null_implicit=n_null_implicit, q_null_implicit=q_null_implicit, lam_tail=lam_tail,
        )
        return s2, s, t2, 0.0

    wa = np.ones_like(la)
    is_null_v = np.zeros(la.size, dtype=bool)

    if n_imp_pos_act > 0:
        q_tail_bar = max(1e-10, max(0.0, float(q_null_implicit)) / float(n_imp_pos_act))
        la = np.concatenate((la, [float(lam_tail)]))
        qa = np.concatenate((qa, [q_tail_bar]))
        wa = np.concatenate((wa, [float(n_imp_pos_act)]))
        is_null_v = np.concatenate((is_null_v, [False]))

    null_m = lam_p == 0.0
    if is_isolated is not None:
        null_m = null_m & (~np.asarray(is_isolated, dtype=bool))
    n_null_exp = int(np.sum(null_m))
    n_null_tot = n_null_exp + n_imp_null_act
    q0_val = 0.0
    if n_null_tot > 0:
        q0_val = q0_bar_pool if n_imp_null_act > 0 else float(np.mean(q_p[null_m]))
        la = np.concatenate(([0.0], la))
        qa = np.concatenate(([max(0.0, q0_val)], qa))
        wa = np.concatenate(([float(n_null_tot)], wa))
        is_null_v = np.concatenate(([True], is_null_v))

    # During robust Init/Phase 1 (allow_tau=False), include nuisance tau2*lam^2 in the fit so
    # dense unexplained causal signals (which scale as lam^2) do not bias the linear noise floor a1.
    fit_tau = bool(allow_tau or robust_sigma)
    th = fit_spectral_basis_is(
        la, qa, wa, allow_tau=fit_tau, is_null=is_null_v, robust=robust_sigma,
        p_tot=float(p_tot), use_native=use_native,
    )
    a0, a_res, a1 = float(th[0]), float(th[1]), float(th[2])
    t2 = float(th[3]) if allow_tau else 0.0
    s2 = a0 + a1
    s = a0 / s2 if s2 > 0.0 else 0.0
    if s <= 0.0 and a_res <= 1e-12 and (n_null_tot == 0 or q0_val <= 0.0):
        s = 0.0
        s2 = a1
        a_res = 0.0
    return s2, s, t2, a_res


def _estimate_noise_params(
    lam: np.ndarray,
    q: np.ndarray,
    allow_tau: bool = True,
    robust_sigma: bool = False,
    is_isolated: np.ndarray | None = None,
    lam_min_raw: float = 0.0,
    use_native: bool = True,
    n_threads: int = 1,
    n_null_implicit: int = 0,
    q_null_implicit: float = 0.0,
    lam_tail: float = 0.0,
) -> tuple[float, float, float]:
    """Exact profile marginal-likelihood MLE for (sigma2, s, tau2) with sigma2 >= 1."""
    p_tot = lam.shape[0] + max(0, int(n_null_implicit))
    if p_tot <= 1:
        return 1.0, 0.0, 0.0

    lam_pool, q_pool, _, q0_bar_pool, d0_imp = pool_nullspace_summary(
        lam,
        q,
        lam_min_raw=lam_min_raw,
        is_isolated=is_isolated,
        n_null_implicit=n_null_implicit,
        q_null_implicit=q_null_implicit,
        lam_tail=lam_tail,
    )
    pos = lam_pool > 0.0
    if is_isolated is not None:
        pos = pos | np.asarray(is_isolated, dtype=bool)
    null_m = ~pos
    n_pos = int(np.sum(pos))
    n_null_exp = int(np.sum(null_m))
    n_imp_null_act = d0_imp
    n_imp_pos_act = (int(n_null_implicit) - d0_imp) if (n_null_implicit > 0 and lam_tail > 0.0) else 0
    q_tail_pos_bar = (max(0.0, float(q_null_implicit)) / float(n_imp_pos_act)) if n_imp_pos_act > 0 else 0.0
    n_null = n_null_exp + n_imp_null_act

    if n_pos == 0:
        if n_imp_pos_act > 0 and lam_tail > 1e-12:
            return max(1.0, float(q_null_implicit) / (float(n_imp_pos_act) * float(lam_tail))), 0.0, 0.0
        return 1.0, 0.0, 0.0

    la_r = lam_pool[pos]
    qa_r = q_pool[pos]
    la2_r = la_r * la_r
    q0_bar = max(0.0, q0_bar_pool if n_imp_null_act > 0 else (float(np.mean(q_pool[null_m])) if n_null_exp > 0 else 0.0))

    if not robust_sigma:
        # Exact continuous 3-parameter Gaussian IS-MLE in (a0, a1, tau2) with unconditional
        # ker(R) pooling (reuses fit_spectral_basis_is 3-mode Newton solver; zero tol_q or s floor).
        la = la_r
        qa = qa_r
        wa = np.ones_like(la)
        is_null_v = np.zeros(la.size, dtype=bool)
        if n_imp_pos_act > 0:
            la = np.concatenate((la, [float(lam_tail)]))
            qa = np.concatenate((qa, [max(1e-10, q_tail_pos_bar)]))
            wa = np.concatenate((wa, [float(n_imp_pos_act)]))
            is_null_v = np.concatenate((is_null_v, [False]))
        if n_null > 0:
            la = np.concatenate(([0.0], la))
            qa = np.concatenate(([q0_bar], qa))
            wa = np.concatenate(([float(n_null)], wa))
            is_null_v = np.concatenate(([True], is_null_v))
        th = fit_spectral_basis_is(
            la, qa, wa, allow_tau=allow_tau, is_null=is_null_v, robust=False,
            p_tot=float(p_tot), allow_res=False, use_native=use_native,
        )
        a0, a1 = float(th[0]), float(th[2])
        tau2_out = float(th[3]) if allow_tau else 0.0
        s2_out = a0 + a1
        s_out = a0 / s2_out if s2_out > 0.0 else 0.0
        if s_out <= 0.0 and (n_null == 0 or q0_bar <= 0.0):
            s_out = 0.0
            s2_out = a1
        return float(s2_out), float(s_out), tau2_out

    # Exact O(m)-invariant, C^infty Matern-3/2 kernel-pooled robust profile likelihood
    # over coupled modes (strictly isolated SNPs are canonical unit vectors, never mixed by eigh),
    # with continuous Gamma(nu/2, 2/nu) median and Gaussian-consistent Student-t3 scale.
    qb_r = qa_r.copy()
    lb_r = la_r.copy()
    l2b_r = la2_r.copy()
    nu_r = np.ones_like(la_r)
    cpl_r = (~np.asarray(is_isolated, dtype=bool)[pos]) if is_isolated is not None else np.ones(la_r.shape, dtype=bool)
    if int(np.sum(cpl_r)) >= 2:
        (qb_c, lb_c, l2b_c), nu_c = matern32_pool_log_lam(
            la_r[cpl_r], [qa_r[cpl_r], la_r[cpl_r], la2_r[cpl_r]], use_native=use_native,
        )
        qb_r[cpl_r] = qb_c
        lb_r[cpl_r] = lb_c
        l2b_r[cpl_r] = l2b_c
        nu_r[cpl_r] = nu_c
    med_nu = _chi2_median_vec(nu_r)
    c3_ratio = _student_t3_scale_vec(nu_r) / _STUDENT_T3_GAUSS_SCALE
    m_tot = float(n_pos + n_null + n_imp_pos_act)

    def eval_grid_robust(s_vals: np.ndarray, g_vals: np.ndarray) -> tuple[float, float, float, float]:
        s3 = s_vals[:, None, None]
        g3 = g_vals[None, :, None]
        gk = np.maximum((1.0 - s3) * lb_r[None, None, :] + s3 + g3 * l2b_r[None, None, :], 1e-12)
        rk = qb_r[None, None, :] / gk
        ratio = np.median(rk / med_nu[None, None, :], axis=2)
        s2_floor = 1.0 / np.maximum(1e-3, 1.0 - s3[:, :, 0])  # enforces sigma2 * (1 - s) >= 1
        s2 = np.maximum(s2_floor, ratio)
        sum_pos = (
            np.sum(np.log(gk), axis=2)
            + float(n_pos) * np.log(s2)
            + 4.0 * np.sum(np.log1p(rk / (3.0 * c3_ratio[None, None, :] * s2[:, :, None])), axis=2)
        )
        if n_imp_pos_act > 0:
            gk_t = np.maximum((1.0 - s_vals[:, None]) * lam_tail + s_vals[:, None] + g_vals[None, :] * (lam_tail * lam_tail), 1e-12)
            at = np.maximum(s2 * gk_t, 1e-12)
            sum_pos = sum_pos + float(n_imp_pos_act) * (np.log(at) + q_tail_pos_bar / at)
        if n_null > 0:
            a0 = np.maximum(s2 * s_vals[:, None], 1e-12)
            sum_null = float(n_null) * (np.log(a0) + q0_bar / a0)
        else:
            sum_null = 0.0
        nll = (sum_pos + sum_null) / m_tot
        flat_idx = int(np.argmin(nll))
        si, gi = divmod(flat_idx, len(g_vals))
        return (
            float(s2[si, gi]),
            float(s_vals[si]),
            float(g_vals[gi]),
            float(nll[si, gi]),
        )

    base_s = np.concatenate(([1e-5], np.geomspace(3e-5, 0.5, 11), [0.8, 0.99]))
    if n_null > 0:
        s2_med0 = max(1.0, float(np.median((qb_r / np.maximum(lb_r, 1e-12)) / med_nu)))
        s_q0 = float(np.clip(q0_bar / s2_med0, 0.0, 0.99))
        s_coarse = np.unique(np.concatenate(([0.0, s_q0], base_s)))
    else:
        s_coarse = base_s
    if allow_tau:
        g_coarse = np.concatenate(([0.0], np.geomspace(1e-5, 1e2, 11)))
    else:
        g_coarse = np.array([0.0], dtype=np.float64)

    s2_b, s_b, g_b, nll_b = eval_grid_robust(s_coarse, g_coarse)

    si = int(np.argmin(np.abs(s_coarse - s_b)))
    s_lo = float(s_coarse[max(0, si - 1)])
    s_hi = float(s_coarse[min(len(s_coarse) - 1, si + 1)])
    if n_null == 0:
        s_fine = np.geomspace(max(1e-6, s_lo), min(0.999, s_hi), 9)
    elif s_lo <= 0.0:
        s_fine = np.concatenate(([0.0], np.geomspace(1e-15, max(1e-14, s_hi), 8)))
    else:
        s_fine = np.geomspace(max(1e-15, s_lo), min(0.999, max(s_lo * 1.01, s_hi)), 9)

    if allow_tau:
        gi = int(np.argmin(np.abs(g_coarse - g_b)))
        if gi == 0:
            g_fine = np.concatenate(([0.0], np.geomspace(1e-7, float(g_coarse[1]), 6)))
        else:
            g_lo = max(1e-7, float(g_coarse[gi - 1]))
            g_hi = float(g_coarse[min(len(g_coarse) - 1, gi + 1)]) * (4.0 if gi == len(g_coarse) - 1 else 1.0)
            g_fine = np.geomspace(g_lo, g_hi, 7)
    else:
        g_fine = np.array([0.0], dtype=np.float64)

    s2_f, s_f, g_f, nll_f = eval_grid_robust(s_fine, g_fine)
    if nll_f < nll_b:
        s2_b, s_b, g_b = s2_f, s_f, g_f

    s_out = 0.0 if (s_b <= 0.0 and (n_null == 0 or q0_bar <= 0.0)) else float(np.clip(s_b, 0.0, 1.0))
    tau2_out = 0.0 if (not allow_tau or g_b <= 0.0) else float(s2_b * g_b)
    return float(s2_b), s_out, tau2_out

def _estimate_robust_s_loo(
    spec: SpectralLD,
    uz: np.ndarray,
    sigma2_gc: float,
    z: np.ndarray | None = None,
) -> float:
    """Unique root s_rob where median tagged-SNP LOO chi2 equals median chi2_1 * sigma2_gc."""
    p = spec.p
    if p <= 2:
        return 1e-2
    lam = spec.lam

    def med_ratio(s_val: float) -> float:
        d = sigma2_gc * ((1.0 - s_val) * lam + s_val)
        inv_d = 1.0 / np.maximum(d, 1e-10)
        if spec.is_thin:
            d_t = max(sigma2_gc * ((1.0 - s_val) * spec.lam_tail + s_val), 1e-10)
            inv_dt = 1.0 / d_t
        else:
            inv_dt = 0.0
        p_diag = spec.precision_diag(inv_d, inv_dt)
        # Continuous tagging weights (0 for untagged variants with r^2_loo <= 1 - 1/1.4 ~= 0.286;
        # invariant to adding unlinked variants) plus prior pseudo-mass w0=5 at t^2=0 in the
        # linearly interpolated weighted median for breakdown resistance on tiny LD pairs.
        ex = np.maximum(0.0, p_diag * sigma2_gc - 1.4)
        w_tag = ex / (1.0 + ex)
        mask_w = w_tag > 0.0
        w_tot = float(np.sum(w_tag))
        w0 = 5.0
        if w_tot <= w0 or not np.any(mask_w):
            return 0.0
        pr = spec.precision_matvec(z, uz, inv_d, inv_dt)
        t2 = (pr[mask_w] * pr[mask_w]) / p_diag[mask_w]
        wm = w_tag[mask_w]
        order = np.argsort(t2, kind="mergesort")
        vs = t2[order]
        ws = wm[order]
        cw = np.cumsum(ws)
        target = 0.5 * (w_tot - w0)
        idx = min(int(np.searchsorted(cw, target)), len(vs) - 1)
        c_hi = float(cw[idx])
        c_lo = float(cw[idx - 1]) if idx > 0 else 0.0
        v_lo = float(vs[idx - 1]) if idx > 0 else 0.0
        v_hi = float(vs[idx])
        frac = (target - c_lo) / max(c_hi - c_lo, 1e-30)
        med = v_lo + frac * (v_hi - v_lo)
        return float(med) / _CHI2_1_MEDIAN

    s_min, s_max = 2e-3, 0.95
    if med_ratio(s_min) <= 1.0:
        return s_min
    if med_ratio(s_max) >= 1.0:
        return s_max

    lo, hi = math.log(s_min), math.log(s_max)
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        if med_ratio(math.exp(mid)) > 1.0:
            lo = mid
        else:
            hi = mid
    return float(math.exp(hi))


def _llr_sigma_unif(
    diff: np.ndarray,
    p_diag: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
) -> np.ndarray:
    """Exact log-likelihood ratio of N(0, s^2) integrated over flat SD prior s ~ Uniform(sqrt(v0), sqrt(v1))
    relative to N(0, 1/p_diag). Closed form via exponential integral exp1; continuous limit N(0, v0) as v1 -> v0."""
    d2 = diff * diff
    s0 = np.sqrt(v0)
    s1 = np.sqrt(v1)
    vm = 0.5 * (v0 + v1)
    llr = 0.5 * (-np.log(p_diag * vm) + p_diag * d2 - d2 / vm)
    wide = s1 > s0 * (1.0 + 1e-4)
    if not np.any(wide):
        return llr
    ad = np.abs(diff[wide])
    pd_w = p_diag[wide]
    v0_w = v0[wide]
    v1_w = v1[wide]
    s0_w = s0[wide]
    s1_w = s1[wide]
    d2_w = d2[wide]
    ds = s1_w - s0_w
    out = np.empty_like(ad)
    tiny = ad < 1e-12
    if np.any(tiny):
        log_pmis_t = np.log(np.log(s1_w[tiny] / s0_w[tiny])) - 0.5 * math.log(2.0 * math.pi) - np.log(ds[tiny])
        log_p0_t = 0.5 * np.log(pd_w[tiny] / (2.0 * math.pi))
        out[tiny] = log_pmis_t - log_p0_t
    nt = ~tiny
    if np.any(nt):
        pd_n = pd_w[nt]
        v0_n = v0_w[nt]
        v1_n = v1_w[nt]
        d2_n = d2_w[nt]
        ds_n = ds[nt]
        t0 = 0.5 * d2_n / v0_n
        t1 = 0.5 * d2_n / v1_n

        def _scaled_e1(t_arr: np.ndarray) -> np.ndarray:
            res = np.empty_like(t_arr)
            lo = t_arr < 30.0
            if np.any(lo):
                tl = t_arr[lo]
                res[lo] = np.exp(tl) * exp1(tl)
            hi = ~lo
            if np.any(hi):
                inv = 1.0 / t_arr[hi]
                res[hi] = inv * (1.0 - inv * (1.0 - inv * (2.0 - inv * (6.0 - 24.0 * inv))))
            return res

        e1_1 = _scaled_e1(t1)
        e1_0 = _scaled_e1(t0)
        dt = np.minimum(t0 - t1, 700.0)
        num = np.maximum(e1_1 - np.exp(-dt) * e1_0, 1e-300)
        log_pmis = -t1 + np.log(num) - np.log(2.0 * math.sqrt(2.0 * math.pi) * ds_n)
        log_p0 = 0.5 * np.log(pd_n / (2.0 * math.pi)) - 0.5 * pd_n * d2_n
        out[nt] = log_pmis - log_p0
    llr[wide] = out
    return llr


def _score_corruption_against(
    spec: SpectralLD,
    z_test: np.ndarray,
    ur_ref: np.ndarray,
    p_diag: np.ndarray,
    a_c: np.ndarray,
    inv_d: np.ndarray,
    z_ref: np.ndarray | None = None,
    inv_d_tail: float = 0.0,
    s_eff: float | None = None,
    local_mismatch_scale: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 5-state (clean, flip, outlier, causal, local LD-mismatch) posterior for z_test given ref field.

    If z_ref is provided, evaluates z_test_j against the LOO prediction built from z_ref_{-j}
    so already-repaired neighbors do not contaminate clean variants.
    Returns (flip_prob, outlier_prob, pred, cor_odds).
    """
    p = z_test.shape[0]
    lam = spec.lam
    base = z_test if z_ref is None else z_ref
    pr_ref = spec.precision_matvec(base, ur_ref, inv_d, inv_d_tail)
    r_diff_ref = pr_ref / p_diag
    pred = base - r_diff_ref
    diff_test = z_test - pred

    # Exact LOO log-likelihood ratios relative to clean N(pred_j, 1 / p_diag_j)
    # State 1: symmetric allele flip z_test_j -> -z_test_j
    llr_flip = -2.0 * z_test * pred * p_diag

    # State 2: localized outlier spike eta_j ~ N(0, V_out)
    v_out = max(36.0, float(np.percentile(z_test * z_test, 99.0)))
    inv_pd = 1.0 / p_diag
    if local_mismatch_scale and v_out > 36.0 * (1.0 + 1e-4):
        llr_out = _llr_sigma_unif(diff_test, p_diag, inv_pd + 36.0, inv_pd + v_out)
    else:
        pv = p_diag * v_out
        pr_test = diff_test * p_diag
        llr_out = 0.5 * (-np.log1p(pv) + (pr_test * pr_test) * v_out / (1.0 + pv))

    # State 3: true causal effect beta_j ~ N(0, V_c) (protects genuine causal variants)
    c_c = spec.c_matvec(base, ur_ref, lam, inv_d, inv_d_tail)
    if z_ref is not None:
        # Adjust c_c for single-SNP swap z_ref_j -> z_test_j: delta_c_j = (R P)_{jj} * (z_test_j - z_ref_j)
        rp_diag = spec.rp_diag(lam, inv_d, inv_d_tail)
        c_c = c_c + rp_diag * (z_test - z_ref)
    v_c = max(16.0, float(np.max((c_c * c_c) / np.maximum(a_c * a_c, 1e-12))))
    av = a_c * v_c
    llr_cau = 0.5 * (-np.log1p(av) + (c_c * c_c) * v_c / (1.0 + av))

    # State 4: local LD-mismatch (clean z whose reference LD row is perturbed;
    # base LOO residual variance v0 = (P^2)_{jj} / P_{jj}^2 = 1 + ||w_j||_2^2).
    d_cur = 1.0 / np.maximum(inv_d, 1e-12)
    dt_cur = (1.0 / inv_d_tail) if (spec.is_thin and inv_d_tail > 0.0) else 0.0
    v_sig = np.maximum(spec.precision_diag(d_cur, dt_cur), 1.0)
    p2_diag = np.maximum(spec.precision_diag(inv_d * inv_d, inv_d_tail * inv_d_tail), p_diag * p_diag)
    w2_plus1 = p2_diag / (p_diag * p_diag)
    v0 = np.maximum(w2_plus1, inv_pd)

    # Conservative symmetric empirical-Bayes priors (1-step update without cascades)
    if local_mismatch_scale and s_eff is not None:
        s_est = float(s_eff)
    else:
        d_min = float(np.min(d_cur)) if d_cur.size > 0 else (dt_cur if dt_cur > 0.0 else 1.0)
        if dt_cur > 0.0:
            d_min = min(d_min, dt_cur)
        s_est = d_min / max(1.0, float(np.median(v_sig)))
    pi_f = 0.002
    pi_o = 0.002
    pi_c = min(0.02, 2.0 / p)
    pi_m = min(0.5, max(pi_o, s_est))
    pi_0 = max(1e-6, 1.0 - pi_f - pi_o - pi_c - pi_m)

    if local_mismatch_scale:
        # Marginalize State 4 over flat SD prior across [sqrt(v0), sqrt(v1)], where
        # v1 = v0 + max(0, sum_{k!=j} w_{jk}^2 base_k^2 - ||w_j||_2^2) depends strictly on base_{-j}.
        # Exact algebraic bound: if both State 1 and State 2 logits <= lp0 - log(2), then
        # fp + op < 0.5 identically regardless of llr_mis; skip exact column matvec there.
        lp0_b = math.log(max(pi_0, 1e-12)) - math.log(2.0)
        lpf_b = math.log(max(pi_f, 1e-12))
        lpo_b = math.log(max(pi_o, 1e-12))
        v1 = v0.copy()
        cand_m = np.flatnonzero(
            (diff_test * diff_test > v0)
            & ((lpo_b + llr_out > lp0_b) | (lpf_b + llr_flip > lp0_b))
        )
        if cand_m.size > 0:
            w2_only = np.maximum(0.0, w2_plus1 - 1.0)
            base_sq = base * base
            if (not spec.is_thin) and cand_m.size > 32 and p <= 2048:
                P_mat = (spec.U * inv_d) @ spec.U.T
                p_sub = P_mat[cand_m]
                sand = ((p_sub * p_sub) @ base_sq) / (p_diag[cand_m] * p_diag[cand_m]) - base_sq[cand_m]
            else:
                sand = np.empty(cand_m.size, dtype=np.float64)
                ej = np.zeros(p, dtype=np.float64)
                for idx_c, j in enumerate(cand_m):
                    ej[j] = 1.0
                    p_col = spec.precision_matvec(ej, spec.U[j], inv_d, inv_d_tail)
                    ej[j] = 0.0
                    w_j = -p_col / p_diag[j]
                    w_j[j] = 0.0
                    sand[idx_c] = float(np.dot(w_j * w_j, base_sq))
            v1[cand_m] = v0[cand_m] + np.maximum(0.0, sand - w2_only[cand_m])
        llr_mis = _llr_sigma_unif(diff_test, p_diag, v0, v1)
    else:
        llr_mis = 0.5 * (-np.log(p_diag * v0) + p_diag * (diff_test * diff_test) - (diff_test * diff_test) / v0)
    logits = np.stack(
        [
            np.full(p, math.log(max(pi_0, 1e-12))),
            math.log(max(pi_f, 1e-12)) + llr_flip,
            math.log(max(pi_o, 1e-12)) + llr_out,
            math.log(max(pi_c, 1e-12)) + llr_cau,
            math.log(max(pi_m, 1e-12)) + llr_mis,
        ],
        axis=1,
    )
    mx = np.max(logits, axis=1, keepdims=True)
    ex = np.exp(logits - mx)
    probs = ex / np.sum(ex, axis=1, keepdims=True)
    log_cor = np.maximum(logits[:, 1], logits[:, 2])
    log_ok = np.maximum(np.maximum(logits[:, 0], logits[:, 3]), logits[:, 4])
    cor_odds = log_cor - log_ok
    return probs[:, 1], probs[:, 2], pred, cor_odds


def _corruption_estep(
    spec: SpectralLD,
    z: np.ndarray,
    ur: np.ndarray,
    sigma2: float,
    s_rob: float,
    local_mismatch_scale: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sequential, tie-safe coordinate repair of localized allele flips and outlier spikes.

    Updates one SNP (or exact tied equivalence class) per step so a single flipped variant
    cannot trigger false-positive outlier cascades across its LD neighbors.
    Returns (z_eff, flip_prob, outlier_prob).
    """
    p = z.shape[0]
    zeros = np.zeros(p, dtype=np.float64)
    if p <= 2:
        return z.copy(), zeros, zeros

    U, lam = spec.U, spec.lam
    s_eff = max(s_rob, 2e-3)
    d = spectral_variance(lam, sigma2, s_eff, 0.0)
    inv_d = 1.0 / d
    inv_d_tail = (1.0 / spectral_variance_scalar(spec.lam_tail, sigma2, s_eff, 0.0)) if spec.is_thin else 0.0
    p_diag = np.maximum(spec.precision_diag(inv_d, inv_d_tail), 1e-12)
    a_c = np.maximum(spec.a_diag(lam, inv_d, inv_d_tail), 1e-12)

    z_eff = z.copy()
    ur_cur = ur.copy()
    repaired = np.zeros(p, dtype=bool)
    max_repairs = max(1, p // 5)

    p2_diag = np.maximum(spec.precision_diag(inv_d * inv_d, inv_d_tail * inv_d_tail), p_diag * p_diag)
    w2_norm = np.maximum(0.0, p2_diag / (p_diag * p_diag) - 1.0)
    # Require genuine LD tagging (r^2_loo = 1 - 1/(p_diag*sigma2) > 1 - 1/1.4 ~= 0.286) to repair
    tagged = (p_diag * max(1.0, sigma2)) > 1.4

    for _ in range(max_repairs):
        fp, op, pred, cor_odds = _score_corruption_against(spec, z_eff, ur_cur, p_diag, a_c, inv_d, inv_d_tail=inv_d_tail, s_eff=s_eff, local_mismatch_scale=local_mismatch_scale)
        score = np.where((~repaired) & tagged & ((fp + op) >= 0.5), cor_odds, -np.inf)
        best = float(np.max(score))
        if not np.isfinite(best) or best <= 0.0:
            break
        # Handle exact ties simultaneously (preserves exact permutation/collinear symmetry)
        ties = np.where(score >= best - 1e-7 * max(1.0, abs(best)))[0]
        raw_deltas = np.empty(len(ties), dtype=np.float64)
        for ti, j in enumerate(ties):
            if fp[j] >= op[j]:
                target_j = -z_eff[j]
            else:
                target_j = pred[j] / max(1.0, float(w2_norm[j]))
            raw_deltas[ti] = target_j - z_eff[j]
        tie_sub = spec.submatrix(ties, ties) if len(ties) > 1 else None
        for ti, j in enumerate(ties):
            if tie_sub is not None:
                dj = raw_deltas[ti]
                opp = math.fsum(
                    abs(float(tie_sub[ti, tk]))
                    for tk in range(len(ties))
                    if tk != ti and tie_sub[ti, tk] * dj * raw_deltas[tk] < 0.0
                )
                damp = 1.0 / (1.0 + opp)
            else:
                damp = 1.0
            delta_j = damp * raw_deltas[ti]
            z_eff[j] += delta_j
            ur_cur += U[j] * delta_j
            repaired[j] = True

    # Score original z against the clean repaired neighborhood (calibrated, cascade-free)
    fp_out, op_out, _, _ = _score_corruption_against(
        spec, z, ur_cur, p_diag, a_c, inv_d, z_ref=z_eff, inv_d_tail=inv_d_tail, s_eff=s_eff, local_mismatch_scale=local_mismatch_scale
    )
    return z_eff, np.clip(fp_out, 0.0, 1.0), np.clip(op_out, 0.0, 1.0)


def _sparse_ut_matvec(U: np.ndarray, alpha: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Compute U.T @ (alpha * vals) using exact non-negligible support when sparse."""
    p = alpha.shape[0]
    nz = np.flatnonzero(alpha > 1e-12)
    if nz.size == 0:
        return np.zeros(U.shape[1], dtype=np.float64)
    if nz.size == 1:
        j = int(nz[0])
        return U[j] * float(alpha[j] * vals[j])
    if nz.size < (p >> 2):
        return (alpha[nz] * vals[nz]) @ U[nz]
    return (alpha * vals) @ U


def _compute_expected_spectral_energy(
    U: np.ndarray,
    U2: np.ndarray,
    lam: np.ndarray,
    uz: np.ndarray,
    alphas: list[np.ndarray],
    mus: list[np.ndarray],
    mu2s: list[np.ndarray],
    ubs: list[np.ndarray] | None = None,
    q_active: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact variational E_q[(U^T (z - R b))_k^2] and spectral residual ur."""
    p = lam.shape[0]
    ub_sum = np.zeros(p, dtype=np.float64)
    var_sum = np.zeros(p, dtype=np.float64)
    for idx_c, (alpha, mu, mu2) in enumerate(zip(alphas, mus, mu2s)):
        ql = 1.0 if q_active is None else float(q_active[idx_c])
        if ql <= 0.0:
            continue
        nz = np.flatnonzero(alpha > 1e-12)
        if nz.size == 0:
            continue
        if nz.size == 1:
            j = int(nz[0])
            aj = ql * float(alpha[j])
            ub_l = ubs[idx_c] if ubs is not None else (U[j] * (aj * float(mu[j])))
            eb2_l = U2[j] * (aj * float(mu2[j]))
        elif nz.size < (p >> 2):
            an = ql * alpha[nz]
            ub_l = ubs[idx_c] if ubs is not None else ((an * mu[nz]) @ U[nz])
            eb2_l = (an * mu2[nz]) @ U2[nz]
        else:
            aq = ql * alpha
            ub_l = ubs[idx_c] if ubs is not None else ((aq * mu) @ U)
            eb2_l = (aq * mu2) @ U2
        ub_sum += ub_l
        var_sum += np.maximum(0.0, eb2_l - ub_l * ub_l)
    ur = uz - lam * ub_sum
    q = ur * ur + (lam * lam) * var_sum
    return q, ur


def _effective_mean_spectrum(spec, lam_clean, s2_v, sm_v, t2_v, ar_v, mean_l2, mean_g):
    lt = float(spec.lam_tail) if spec.is_thin else 0.0
    if sm_v <= 0.0 or (lt <= 0.0 and not np.any(lam_clean > 0.0)):
        return lam_clean, lt, 0.0
    a0_v = s2_v * sm_v
    a1_v = max(s2_v * (1.0 - sm_v), 1e-12)
    tr_tot = max(a0_v + a1_v + ar_v * mean_g + t2_v * mean_l2, 1e-12)
    c0 = a0_v / tr_tot
    lam_hat = lam_clean + c0 / (1.0 + lam_clean)
    if np.any(spec.is_isolated):
        lam_hat = np.where(spec.is_isolated, lam_clean, lam_hat)
    lht = (lt + c0 / (1.0 + lt)) if spec.is_thin else 0.0
    return lam_hat, lht, c0


def _sparse_rmatvec(spec: SpectralLD, alpha: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Compute R @ (alpha * vals) efficiently without forming dense R."""
    nz = np.flatnonzero(alpha > 1e-12)
    if nz.size == 0:
        return np.zeros(spec.p, dtype=np.float64)
    if nz.size <= 8:
        return spec.columns(nz) @ (alpha[nz] * vals[nz])
    return spec.rmatvec(alpha * vals)


def _sparse_reff_matvec(
    spec: SpectralLD,
    alpha: np.ndarray,
    vals: np.ndarray,
    lam_clean: np.ndarray,
    lam_hat: np.ndarray,
    lam_hat_tail: float,
    c0: float,
) -> np.ndarray:
    """Compute R_eff @ (alpha * vals) matrix-free for thin LD operators."""
    if c0 == 0.0:
        return _sparse_rmatvec(spec, alpha, vals)
    nz = np.flatnonzero(alpha > 1e-12)
    if nz.size == 0:
        return np.zeros(spec.p, dtype=np.float64)
    if spec.lam_tail <= 0.0:
        uv = _sparse_ut_matvec(spec.U, alpha, vals)
        out = spec.U @ ((lam_hat - lam_hat_tail) * uv)
        if lam_hat_tail != 0.0:
            out[nz] += lam_hat_tail * (alpha[nz] * vals[nz])
        return out
    out = _sparse_rmatvec(spec, alpha, vals)
    inv_t = 1.0 / (1.0 + spec.lam_tail)
    out[nz] += (c0 * inv_t) * (alpha[nz] * vals[nz])
    uv = _sparse_ut_matvec(spec.U, alpha, vals)
    diff_g = np.where(spec.is_isolated, 0.0, 1.0 / (1.0 + lam_clean)) - inv_t
    out += c0 * (spec.U @ (diff_g * uv))
    return out


def _compute_expected_spectral_energy_thin(
    spec: SpectralLD,
    lam: np.ndarray,
    uz: np.ndarray,
    z_vec: np.ndarray,
    alphas: list[np.ndarray],
    mus: list[np.ndarray],
    mu2s: list[np.ndarray],
    lam_clean: np.ndarray | None = None,
    lam_hat_tail: float | None = None,
    c0: float = 0.0,
    ubs: list[np.ndarray] | None = None,
    q_active: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray | None]:
    """Compute expected spectral energy on explicit modes plus exact implicit tail energy."""
    q, ur = _compute_expected_spectral_energy(
        spec.U, spec.U2, lam, uz, alphas, mus, mu2s, ubs=ubs, q_active=q_active
    )
    if not spec.is_thin:
        return q, ur, 0.0, None
    lt_eff = spec.lam_tail if lam_hat_tail is None else float(lam_hat_tail)
    if lt_eff <= 0.0:
        return q, ur, spec.tail_energy_from_z(z_vec, uz), None
    lc = lam if lam_clean is None else lam_clean
    b_sum = np.zeros(spec.p, dtype=np.float64)
    r2_base = np.maximum(0.0, spec.r2_diag - spec.U2 @ (lc * lc))
    dl2_t = lt_eff * lt_eff - spec.lam_tail * spec.lam_tail
    r2_tail = np.maximum(0.0, r2_base + dl2_t * (1.0 - spec.u2_row_sum)) if dl2_t != 0.0 else r2_base
    var_tail = 0.0
    for idx_c, (alpha, mu, mu2) in enumerate(zip(alphas, mus, mu2s)):
        ql = 1.0 if q_active is None else float(q_active[idx_c])
        if ql <= 0.0:
            continue
        nz = np.flatnonzero(alpha > 1e-12)
        if nz.size == 0:
            continue
        aq_nz = ql * alpha[nz]
        b_sum[nz] += aq_nz * mu[nz]
        eb2_t = float(np.dot(aq_nz * mu2[nz], r2_tail[nz]))
        rb_l = ql * _sparse_reff_matvec(spec, alpha, mu, lc, lam, lt_eff, c0)
        ub_l = lam * (ubs[idx_c] if ubs is not None else (ql * _sparse_ut_matvec(spec.U, alpha, mu)))
        mean2_t = max(0.0, float(np.dot(rb_l, rb_l)) - float(np.dot(ub_l, ub_l)))
        var_tail += max(0.0, eb2_t - mean2_t)
    if c0 == 0.0:
        r_vec = z_vec - spec.rmatvec(b_sum)
    elif spec.lam_tail <= 0.0:
        r_vec = z_vec - (spec.U @ ((lam - lt_eff) * (spec.U.T @ b_sum)) + lt_eff * b_sum)
    else:
        inv_t = 1.0 / (1.0 + spec.lam_tail)
        diff_g = np.where(spec.is_isolated, 0.0, 1.0 / (1.0 + lc)) - inv_t
        r_vec = z_vec - (spec.rmatvec(b_sum) + (c0 * inv_t) * b_sum + c0 * (spec.U @ (diff_g * (spec.U.T @ b_sum))))
    r_perp = r_vec - spec.U @ (spec.U.T @ r_vec)
    r_perp = r_perp - spec.U @ (spec.U.T @ r_perp)
    q_tail = float(np.dot(r_perp, r_perp)) + var_tail
    return q, ur, q_tail, r_vec


def _extract_credible_sets(
    R: np.ndarray | SpectralLD,
    alphas: list[np.ndarray],
    lbfs: list[float],
    vs: list[float],
    q_active: list[float],
    coverage: float,
    lbf_min: float,
) -> list[dict[str, Any]]:
    """Build purity-filtered, deduplicated credible sets from active SER components."""
    css: list[dict[str, Any]] = []
    seen_sets: list[set[int]] = []
    is_spec = isinstance(R, SpectralLD)
    p = R.p if is_spec else R.shape[0]
    min_purity = 0.5

    comp_order = sorted(range(len(alphas)), key=lambda i: (-lbfs[i], -vs[i], i))
    for l_idx in comp_order:
        alpha, lbf, v_l, qa = alphas[l_idx], lbfs[l_idx], vs[l_idx], q_active[l_idx]
        if v_l <= 0.0 or lbf < lbf_min or qa < 0.5:
            continue
        order = np.argsort(-alpha, kind="mergesort")
        csum = np.cumsum(alpha[order])
        k = int(np.searchsorted(csum, coverage, side="left")) + 1
        k = min(k, p)
        # Include exact ties at the boundary for exact collinear/permutation symmetry
        if k < p:
            thresh = alpha[order[k - 1]]
            while k < p and (thresh - alpha[order[k]]) <= 1e-8:
                k += 1
        idx = sorted(int(i) for i in order[:k])
        cov_actual = float(np.sum(alpha[idx]))
        if len(idx) == 1:
            min_r = 1.0
            med_r = 1.0
            mean_r2 = 1.0
            purity = 1.0
        else:
            sub = np.abs(R.submatrix(idx, idx)) if is_spec else np.abs(R[np.ix_(idx, idx)])
            min_r = float(np.min(sub))
            tri = sub[np.triu_indices(len(idx), k=1)]
            med_r = float(np.median(tri))
            mean_r2 = float(np.mean(tri * tri))
            w = alpha[idx] / max(1e-18, cov_actual)
            w2 = float(np.dot(w, w))
            purity = 1.0 if (1.0 - w2) <= 1e-12 else float((w @ sub @ w - w2) / (1.0 - w2))
        if purity < min_purity:
            continue
        # Deduplicate against previously retained higher-LBF credible sets
        iset = set(idx)
        if any(len(iset & prev) >= 0.5 * min(len(iset), len(prev)) for prev in seen_sets):
            continue
        css.append({
            "component": int(l_idx),
            "indices": idx,
            "coverage": cov_actual,
            "requested_coverage": float(coverage),
            "min_abs_corr": min_r,
            "median_abs_corr": med_r,
            "mean_r2": mean_r2,
            "lbf": float(lbf),
            "posterior_active": float(qa),
            "size": int(len(idx)),
        })
        seen_sets.append(iset)

    css.sort(key=lambda d: (-d["lbf"], d["indices"][0]))
    return css


def _gauss_mle_ll(
    lam: np.ndarray,
    q: np.ndarray,
    is_isolated: np.ndarray | None = None,
    lam_min_raw: float = 0.0,
    use_native: bool = True,
    n_threads: int = 1,
    n_null_implicit: int = 0,
    q_null_implicit: float = 0.0,
    lam_tail: float = 0.0,
) -> tuple[float, float, float, float]:
    """Return exact Gaussian profile log-likelihood (up to additive const) and (sigma2, s, tau2)."""
    lam_pool, q_pool, _, q0_bar_pool, d0_imp = pool_nullspace_summary(
        lam,
        q,
        lam_min_raw=lam_min_raw,
        is_isolated=is_isolated,
        n_null_implicit=n_null_implicit,
        q_null_implicit=q_null_implicit,
        lam_tail=lam_tail,
    )
    null_m = lam_pool == 0.0
    s2, s, t2 = _estimate_noise_params(
        lam,
        q,
        allow_tau=True,
        robust_sigma=False,
        is_isolated=is_isolated,
        lam_min_raw=lam_min_raw,
        use_native=use_native,
        n_threads=n_threads,
        n_null_implicit=n_null_implicit,
        q_null_implicit=q_null_implicit,
        lam_tail=lam_tail,
    )
    s_eff = s
    d = spectral_variance(lam_pool, s2, s_eff, t2)
    if bool(np.any(null_m)):
        q0_b = max(1e-10, q0_bar_pool if d0_imp > 0 else float(np.mean(q_pool[null_m])))
        d = d.copy()
        d[null_m] = np.maximum(d[null_m], q0_b)
    ll = -0.5 * float(np.sum(np.log(d) + np.maximum(q_pool, 0.0) / d))
    if n_null_implicit > 0:
        if d0_imp > 0:
            d0 = max(spectral_variance_scalar(0.0, s2, s_eff, t2), max(1e-10, q0_bar_pool))
            ll += -0.5 * float(d0_imp) * (math.log(d0) + max(q0_bar_pool, 0.0) / d0)
        elif lam_tail > 0.0:
            qt_bar = max(0.0, float(q_null_implicit)) / float(n_null_implicit)
            dt = spectral_variance_scalar(lam_tail, s2, s_eff, t2)
            ll += -0.5 * float(n_null_implicit) * (math.log(dt) + qt_bar / dt)
    return ll, s2, s, t2


def _clean_z_bayesian(
    spec: SpectralLD,
    z: np.ndarray,
    uz_raw: np.ndarray,
    use_native: bool = True,
    n_threads: int = 1,
    local_mismatch_scale: bool = False,
    _precomputed_init: tuple[float, float] | None = None,
    _out_init: list[tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Exact Bayesian model-averaged sequential repair of localized flips and outlier spikes.

    Compares the repaired model (with exact observed-data Jacobian and per-SNP localization
    prior) against the unrepaired global LD-mismatch model via exact Gaussian profile ML.
    """
    p = z.shape[0]
    lam = spec.lam
    q_raw = uz_raw * uz_raw
    qn_raw = spec.tail_energy_from_z(z, uz_raw)

    if _precomputed_init is not None:
        s2_0, sr_0 = _precomputed_init
    else:
        s2_0, _, _ = _estimate_noise_params(
            lam, q_raw, allow_tau=False, robust_sigma=True, is_isolated=spec.is_isolated,
            lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads,
            n_null_implicit=spec.n_null_implicit, q_null_implicit=qn_raw, lam_tail=spec.lam_tail,
        )
        sr_0 = _estimate_robust_s_loo(spec, uz_raw, s2_0, z=z)
    if _out_init is not None:
        _out_init.append((s2_0, sr_0))
    z_c1, fp1, op1 = _corruption_estep(spec, z, uz_raw, s2_0, sr_0, local_mismatch_scale=local_mismatch_scale)
    uz_c1 = spec.U.T @ z_c1

    # Evaluate a second sequential pass whenever pass 1 modified at least one entry;
    # exact-Jacobian log_BF below selects strictly between pass 1 and pass 2.
    cands = [(z_c1, fp1, op1, uz_c1, sr_0, s2_0)]
    if float(np.max(np.abs(z_c1 - z))) > 1e-8:
        qn_c1 = spec.tail_energy_from_z(z_c1, uz_c1)
        s2_1, _, _ = _estimate_noise_params(
            lam, uz_c1 * uz_c1, allow_tau=False, robust_sigma=True, is_isolated=spec.is_isolated,
            lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads,
            n_null_implicit=spec.n_null_implicit, q_null_implicit=qn_c1, lam_tail=spec.lam_tail,
        )
        sr_1 = _estimate_robust_s_loo(spec, uz_c1, s2_1, z=z_c1)
        z_c2, _, _ = _corruption_estep(spec, z_c1, uz_c1, s2_1, sr_1, local_mismatch_scale=local_mismatch_scale)
        uz_c2 = spec.U.T @ z_c2
        # Score original z against final repaired field z_c2
        s_eff2 = max(sr_1, 2e-3)
        d2 = spectral_variance(lam, s2_1, s_eff2, 0.0)
        inv_d2 = 1.0 / d2
        inv_dt2 = (1.0 / spectral_variance_scalar(spec.lam_tail, s2_1, s_eff2, 0.0)) if spec.is_thin else 0.0
        pd2 = np.maximum(spec.precision_diag(inv_d2, inv_dt2), 1e-12)
        ac2 = np.maximum(spec.a_diag(lam, inv_d2, inv_dt2), 1e-12)
        fp2, op2, _, _ = _score_corruption_against(spec, z, uz_c2, pd2, ac2, inv_d2, z_ref=z_c2, inv_d_tail=inv_dt2, s_eff=s_eff2, local_mismatch_scale=local_mismatch_scale)
        cands.append((z_c2, np.clip(fp2, 0.0, 1.0), np.clip(op2, 0.0, 1.0), uz_c2, sr_1, s2_1))

    best_bf = -np.inf
    best_tuple = (z_c1, fp1, op1, sr_0, s2_0)
    v_out = max(36.0, float(np.percentile(z * z, 99.0)))

    for z_c, fp, op, uz_c, sr, s2 in cands:
        is_f = fp > 0.5
        is_o = (op > 0.5) & (~is_f)
        kf = int(np.sum(is_f))
        ko = int(np.sum(is_o))
        if kf + ko == 0:
            bf = 0.0
        else:
            q_c = uz_c * uz_c
            qn_c = spec.tail_energy_from_z(z_c, uz_c)
            ll0, _, _, _ = _gauss_mle_ll(lam, q_raw, spec.is_isolated, spec.lam_min_raw, use_native, n_threads, spec.n_null_implicit, qn_raw, spec.lam_tail)
            ll1, s2_m1, s_m1, t2_m1 = _gauss_mle_ll(lam, q_c, spec.is_isolated, spec.lam_min_raw, use_native, n_threads, spec.n_null_implicit, qn_c, spec.lam_tail)
            jac = 0.0
            if ko > 0:
                s_em1 = max(s_m1, 2e-3)
                d1 = spectral_variance(lam, s2_m1, s_em1, t2_m1)
                inv_dt1 = (1.0 / spectral_variance_scalar(spec.lam_tail, s2_m1, s_em1, t2_m1)) if spec.is_thin else 0.0
                pd = np.maximum(spec.precision_diag(1.0 / d1, inv_dt1), 1e-12)
                diff_o = z[is_o] - z_c[is_o]
                jac = float(
                    np.sum(
                        0.5 * np.log1p(pd[is_o] * v_out)
                        + 0.5 * (diff_o * diff_o) / (v_out + 1.0 / pd[is_o])
                    )
                )
            # Exact per-SNP selection prior matching pi_f = pi_o = 0.002 -> log(p * 500)
            pen = (kf + ko) * (math.log(max(2, p)) + math.log(500.0)) + jac
            bf = float(ll1 - ll0 - pen)
        if bf > best_bf:
            best_bf = bf
            best_tuple = (z_c, fp, op, sr, s2)

    z_cand, fp, op, sr_f, s2_f = best_tuple
    if best_bf == 0.0 and int(np.sum((fp > 0.5) | (op > 0.5))) == 0:
        return z.copy(), fp, op, sr_f, s2_f, 0.0
    w_rep = sigmoid(best_bf)
    z_use = (1.0 - w_rep) * z + w_rep * z_cand
    return (
        z_use,
        fp * w_rep,
        op * w_rep,
        sr_f,
        s2_f,
        best_bf,
    )


def _softplus_scalar(x: float) -> float:
    if x > 40.0:
        return x
    if x < -40.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def _neg_kl_bern_from_logit(lbf: float, log_prior_odds: float) -> tuple[float, float]:
    """Return (q_l, -KL(Bern(q_l) || Bern(pi_0))) for q_l = sigmoid(lbf - log_prior_odds)."""
    x = lbf - log_prior_odds
    if x >= 0.0:
        ex = math.exp(-x) if x < 700.0 else 0.0
        q = 1.0 / (1.0 + ex)
        one_m_q = ex * q
        neg_kl = one_m_q * lbf + math.log1p(ex) - _softplus_scalar(log_prior_odds)
    else:
        ex = math.exp(x) if x > -700.0 else 0.0
        q = ex / (1.0 + ex)
        neg_kl = math.log1p(ex) - _softplus_scalar(-log_prior_odds) - q * lbf
    return q, neg_kl


def _ser_neg_kl_exact(
    al: np.ndarray,
    mu: np.ndarray,
    mu2: np.ndarray,
    vl: float,
    lp_full: np.ndarray,
    a_used: np.ndarray | None = None,
) -> float:
    """Exact -KL(q_l^cond || p_l^cond) directly from variational parameters (never stale)."""
    if vl <= 0.0:
        return 0.0
    nz = np.flatnonzero(al > 0.0)
    if nz.size == 0:
        return 0.0
    a_nz = al[nz]
    mu_nz = mu[nz]
    lp_nz = lp_full[nz]
    if a_used is not None:
        av = np.maximum(a_used[nz], 0.0) * vl
        gauss_kl = 0.5 * ((mu_nz * mu_nz) / vl - av / (1.0 + av) + np.log1p(av))
    else:
        h_nz = np.maximum(mu2[nz] - mu_nz * mu_nz, 1e-300)
        gauss_kl = 0.5 * (mu2[nz] / vl - 1.0 - np.log(h_nz / vl))
    cat_kl = np.log(a_nz) - lp_nz
    return -float(np.sum(a_nz * (cat_kl + gauss_kl)))


def _compute_exact_elbo(
    lam: np.ndarray,
    q_spec: np.ndarray,
    d_vec: np.ndarray,
    neg_kls: list[float],
    vs: list[float],
    log_prior_odds: float,
    n_null_implicit: int = 0,
    q_null_implicit: float = 0.0,
    d_tail: float = 1.0,
    lbfs: list[float] | tuple[float, ...] = (),
) -> float:
    """Exact Bernoulli-gated SuSiE-inf variational ELBO under factorized spike-and-slab posterior.

    q_spec and q_null_implicit must be exact gated expected residual energies
    E_q[(U^T(z - R_eff b))^2] under q(z_l, b_l) = (1 - q_l) delta_0 + q_l q_l^cond,
    and neg_kls[l] = -KL(q_l^cond || p_l^cond).
    """
    if lam.size == 0 and n_null_implicit <= 0:
        return 0.0
    ell = 0.0
    if lam.size > 0:
        qa = np.maximum(q_spec, 0.0)
        ell += -0.5 * float(np.sum(np.log(d_vec) + qa / d_vec))
    if n_null_implicit > 0:
        dt = max(float(d_tail), 1e-12)
        qt_bar = max(0.0, float(q_null_implicit)) / float(n_null_implicit)
        ell += -0.5 * float(n_null_implicit) * (math.log(dt) + qt_bar / dt)
    comp_kl = 0.0
    if lbfs:
        for nkl, vl, lm in zip(neg_kls, vs, lbfs):
            if vl > 0.0:
                ql, neg_kl_bern = _neg_kl_bern_from_logit(float(lm), log_prior_odds)
                comp_kl += ql * float(nkl) + neg_kl_bern
    else:
        comp_kl = float(sum(neg_kls))
    return ell + comp_kl


def _run_ibss_fit(
    spec: SpectralLD,
    uz: np.ndarray,
    lp_full: np.ndarray,
    lp_init: np.ndarray,
    sigma2_init: float,
    s_init: float,
    tau2_init: float,
    log_prior_odds: float,
    lbf_enter: float,
    max_components: int,
    max_phase1: int | None = None,
    max_phase2: int = 60,
    lock_noise_phase1: bool = False,
    lock_noise_phase2: bool = False,
    use_native: bool = True,
    n_threads: int = 1,
    z_vec: np.ndarray | None = None,
    a_res_init: float = 0.0,
    use_native_ser: bool | None = None,
) -> dict[str, Any]:
    """Run two-phase dynamic IBSS: greedy growth under lp_init, then joint refinement under lp_full."""
    U, U2, lam = spec.U, spec.U2, spec.lam
    ser_nat = use_native if use_native_ser is None else bool(use_native_ser)
    sigma2 = float(sigma2_init)
    s_mis = float(s_init)
    tau2 = float(tau2_init)
    a_res = float(a_res_init)

    lam_max_loc = max(1e-12, float(np.max(lam)) if lam.size > 0 else float(spec.lam_tail))
    tol_lam_loc = max(1e-6 * lam_max_loc, max(0.0, -spec.lam_min_raw))
    lam_clean = np.where((lam > tol_lam_loc) | spec.is_isolated, lam, 0.0)
    mean_l2 = (float(np.sum(lam_clean * lam_clean)) + float(spec.n_null_implicit) * (spec.lam_tail * spec.lam_tail)) / float(max(1, spec.p))
    mean_g = (float(np.sum((4.0 * lam_clean) / ((1.0 + lam_clean) * (1.0 + lam_clean)))) + float(spec.n_null_implicit) * ((4.0 * spec.lam_tail) / ((1.0 + spec.lam_tail) * (1.0 + spec.lam_tail)))) / float(max(1, spec.p))

    def spectral_ops(s2_v: float, sm_v: float, t2_v: float, ar_v: float = 0.0):
        dv = spectral_variance(lam_clean, s2_v, sm_v, t2_v, a_res=ar_v)
        dv = apply_isolated_ld_variance(spec, dv, lam_clean, uz, s2_v, sm_v, z_vec=z_vec, a_res=ar_v)
        inv_d = 1.0 / dv
        dt = spectral_variance_scalar(spec.lam_tail, s2_v, sm_v, t2_v, a_res=ar_v) if spec.is_thin else 1.0
        inv_dt = (1.0 / dt) if spec.is_thin else 0.0
        lh, lht, mod_f = _effective_mean_spectrum(
            spec, lam_clean, s2_v, sm_v, t2_v, ar_v, mean_l2, mean_g,
        )
        av = spec.a_diag(lh, inv_d, inv_dt, lam_tail_eff=lht if mod_f != 0.0 else None)
        wv = lh * inv_d
        return lh, lht, mod_f, dv, av, wv, dt, inv_dt

    alphas: list[np.ndarray] = []
    mus: list[np.ndarray] = []
    mu2s: list[np.ndarray] = []
    ubs: list[np.ndarray] = []
    lbf_vars: list[np.ndarray] = []
    lbfs: list[float] = []
    vs: list[float] = []
    neg_kls: list[float] = []

    ur = uz.copy()
    lam_hat, lam_hat_tail, is_mod, d_vec, a_vec, w_vec, d_tail, inv_d_tail = spectral_ops(sigma2, s_mis, tau2, a_res)
    use_r_vec = bool(spec.is_thin and lam_hat_tail > 0.0 and z_vec is not None)
    r_vec = z_vec.copy() if use_r_vec else None
    n_iter = 0
    converged = False

    def compute_c(r_cur: np.ndarray | None, ur_cur: np.ndarray) -> np.ndarray:
        if not use_r_vec:
            return U @ (w_vec * ur_cur)
        return spec.c_matvec(r_cur, ur_cur, lam_hat, 1.0 / d_vec, inv_d_tail, lam_tail_eff=lam_hat_tail if is_mod != 0.0 else None)

    p1_cap = max_components if max_phase1 is None else min(max_components, max_phase1)
    for _ in range(p1_cap):
        c_new = compute_c(r_vec, ur)
        al, mu, mu2, lv, lm, vl = _ser_step(a_vec, c_new, lp_init, use_native=ser_nat, n_threads=n_threads)
        if vl <= 0.0 or lm <= lbf_enter:
            break
        ub_new = _sparse_ut_matvec(U, al, mu)
        alphas.append(al)
        mus.append(mu)
        mu2s.append(mu2)
        ubs.append(ub_new)
        lbf_vars.append(lv)
        lbfs.append(lm)
        vs.append(vl)
        neg_kls.append(_ser_neg_kl_exact(al, mu, mu2, vl, lp_full, a_used=a_vec))
        ur = ur - lam_hat * ub_new
        if use_r_vec and r_vec is not None:
            r_vec = r_vec - _sparse_reff_matvec(spec, al, mu, lam_clean, lam_hat, lam_hat_tail, is_mod)

        # Coordinate-ascent sweep over existing components (every 2nd step beyond 6; Phase 2 converges all)
        if len(alphas) <= 6 or (len(alphas) % 2 == 0):
            for l_idx in range(len(alphas)):
                ur_l = ur + lam_hat * ubs[l_idx]
                r_l = (r_vec + _sparse_reff_matvec(spec, alphas[l_idx], mus[l_idx], lam_clean, lam_hat, lam_hat_tail, is_mod)) if (use_r_vec and r_vec is not None) else None
                c_l = compute_c(r_l, ur_l)
                al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(a_vec, c_l, lp_init, use_native=ser_nat, n_threads=n_threads)
                ub_n = _sparse_ut_matvec(U, al_n, mu_n)
                alphas[l_idx], mus[l_idx], mu2s[l_idx], ubs[l_idx] = al_n, mu_n, mu2_n, ub_n
                lbf_vars[l_idx], lbfs[l_idx], vs[l_idx] = lv_n, lm_n, vl_n
                neg_kls[l_idx] = _ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp_full, a_used=a_vec)
                ur = ur_l - lam_hat * ub_n
                if use_r_vec and r_l is not None:
                    r_vec = r_l - _sparse_reff_matvec(spec, al_n, mu_n, lam_clean, lam_hat, lam_hat_tail, is_mod)
        n_iter += 1
        if not lock_noise_phase1:
            q_spec, ur, q_tail, r_vec = _compute_expected_spectral_energy_thin(spec, lam_hat, uz, z_vec, alphas, mus, mu2s, lam_clean=lam_clean, lam_hat_tail=lam_hat_tail, c0=is_mod, ubs=ubs)
            sigma2, s_mis, tau2, a_res = _estimate_noise_4(
                lam, q_spec, allow_tau=False, robust_sigma=True, is_isolated=spec.is_isolated,
                lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads,
                n_null_implicit=spec.n_null_implicit, q_null_implicit=q_tail, lam_tail=spec.lam_tail,
            )
            lam_hat, lam_hat_tail, is_mod, d_vec, a_vec, w_vec, d_tail, inv_d_tail = spectral_ops(sigma2, s_mis, tau2, a_res)
            use_r_vec = bool(spec.is_thin and lam_hat_tail > 0.0 and z_vec is not None)
            if use_r_vec:
                _, ur, _, r_vec = _compute_expected_spectral_energy_thin(spec, lam_hat, uz, z_vec, alphas, mus, mu2s, lam_clean=lam_clean, lam_hat_tail=lam_hat_tail, c0=is_mod, ubs=ubs)
            else:
                _, ur = _compute_expected_spectral_energy(U, U2, lam_hat, uz, alphas, mus, mu2s, ubs=ubs)
                r_vec = None

    # Phase 2: joint IBSS + exact spectral noise EM under unmasked lp_full
    for _ in range(max_phase2):
        n_iter += 1
        max_diff = 0.0
        for l_idx in range(len(alphas)):
            ur_l = ur + lam_hat * ubs[l_idx]
            r_l = (r_vec + _sparse_reff_matvec(spec, alphas[l_idx], mus[l_idx], lam_clean, lam_hat, lam_hat_tail, is_mod)) if (use_r_vec and r_vec is not None) else None
            c_l = compute_c(r_l, ur_l)
            al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(a_vec, c_l, lp_full, use_native=ser_nat, n_threads=n_threads)
            diff = float(np.max(np.abs(al_n - alphas[l_idx])))
            if diff > max_diff:
                max_diff = diff
            ub_n = _sparse_ut_matvec(U, al_n, mu_n)
            alphas[l_idx], mus[l_idx], mu2s[l_idx], ubs[l_idx] = al_n, mu_n, mu2_n, ub_n
            lbf_vars[l_idx], lbfs[l_idx], vs[l_idx] = lv_n, lm_n, vl_n
            neg_kls[l_idx] = _ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp_full, a_used=a_vec)
            ur = ur_l - lam_hat * ub_n
            if use_r_vec and r_l is not None:
                r_vec = r_l - _sparse_reff_matvec(spec, al_n, mu_n, lam_clean, lam_hat, lam_hat_tail, is_mod)

        # Prune dead components
        keep = [i for i, vl in enumerate(vs) if vl > 0.0 and lbfs[i] > 1e-6]
        if len(keep) < len(alphas):
            alphas = [alphas[i] for i in keep]
            mus = [mus[i] for i in keep]
            mu2s = [mu2s[i] for i in keep]
            ubs = [ubs[i] for i in keep]
            lbf_vars = [lbf_vars[i] for i in keep]
            lbfs = [lbfs[i] for i in keep]
            vs = [vs[i] for i in keep]
            neg_kls = [neg_kls[i] for i in keep]
            max_diff = max(max_diff, 1e-2)

        if not lock_noise_phase2:
            q_spec, ur, q_tail, r_vec = _compute_expected_spectral_energy_thin(spec, lam_hat, uz, z_vec, alphas, mus, mu2s, lam_clean=lam_clean, lam_hat_tail=lam_hat_tail, c0=is_mod, ubs=ubs)
            s2_n, sm_n, t2_n, ar_n = _estimate_noise_4(
                lam, q_spec, allow_tau=True, robust_sigma=False, is_isolated=spec.is_isolated,
                lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads,
                n_null_implicit=spec.n_null_implicit, q_null_implicit=q_tail, lam_tail=spec.lam_tail,
            )
            noise_diff = (
                abs(s2_n - sigma2) / max(1.0, sigma2)
                + abs(sm_n - s_mis)
                + abs(t2_n - tau2) / max(1.0, tau2)
                + abs(ar_n - a_res) / max(1.0, a_res)
            )
            sigma2, s_mis, tau2, a_res = s2_n, sm_n, t2_n, ar_n
            lam_hat, lam_hat_tail, is_mod, d_vec, a_vec, w_vec, d_tail, inv_d_tail = spectral_ops(sigma2, s_mis, tau2, a_res)
            use_r_vec = bool(spec.is_thin and lam_hat_tail > 0.0 and z_vec is not None)
            if use_r_vec:
                _, ur, _, r_vec = _compute_expected_spectral_energy_thin(spec, lam_hat, uz, z_vec, alphas, mus, mu2s, lam_clean=lam_clean, lam_hat_tail=lam_hat_tail, c0=is_mod, ubs=ubs)
            else:
                _, ur = _compute_expected_spectral_energy(U, U2, lam_hat, uz, alphas, mus, mu2s, ubs=ubs)
                r_vec = None
        else:
            noise_diff = 0.0

        if max_diff < (1e-4 if lock_noise_phase2 else 1e-5) and noise_diff < 1e-5:
            if len(alphas) < max_components:
                c_new = compute_c(r_vec, ur)
                al, mu, mu2, lv, lm, vl = _ser_step(a_vec, c_new, lp_full, use_native=ser_nat, n_threads=n_threads)
                if vl > 0.0 and lm > log_prior_odds:
                    ub_new = _sparse_ut_matvec(U, al, mu)
                    alphas.append(al)
                    mus.append(mu)
                    mu2s.append(mu2)
                    ubs.append(ub_new)
                    lbf_vars.append(lv)
                    lbfs.append(lm)
                    vs.append(vl)
                    neg_kls.append(_ser_neg_kl_exact(al, mu, mu2, vl, lp_full, a_used=a_vec))
                    ur = ur - lam_hat * ub_new
                    if use_r_vec and r_vec is not None:
                        r_vec = r_vec - _sparse_reff_matvec(spec, al, mu, lam_clean, lam_hat, lam_hat_tail, is_mod)
                    continue
            converged = True
            break

    q_act_final = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
    ubs_gated = [ql * ub for ql, ub in zip(q_act_final, ubs)]
    q_final, _, q_tail_final, _ = _compute_expected_spectral_energy_thin(
        spec, lam_hat, uz, z_vec, alphas, mus, mu2s,
        lam_clean=lam_clean, lam_hat_tail=lam_hat_tail, c0=is_mod,
        ubs=ubs_gated, q_active=q_act_final,
    )
    elbo = _compute_exact_elbo(
        lam, q_final, d_vec, neg_kls, vs, log_prior_odds,
        n_null_implicit=spec.n_null_implicit, q_null_implicit=q_tail_final,
        d_tail=d_tail, lbfs=lbfs,
    )
    return {
        "alphas": alphas,
        "mus": mus,
        "mu2s": mu2s,
        "lbf_vars": lbf_vars,
        "lbfs": lbfs,
        "vs": vs,
        "sigma2": sigma2,
        "s_mis": s_mis,
        "tau2": tau2,
        "a_res": a_res,
        "elbo": elbo,
        "converged": converged,
        "n_iter": n_iter,
    }


def _solve_single_locus(
    z_in: np.ndarray,
    R_in: np.ndarray,
    log_pi: np.ndarray | None = None,
    coverage: float = 0.95,
    n: float | None = None,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
    _return_clean_init: bool = False,
) -> Any:
    """Core single-locus dynamic spectral-tempered SuSiE-inf solver."""
    device, be, nt = validate_runtime_args(device, backend, n_threads)
    use_native = (be != "numpy")
    n = validate_optional_n(n)
    z, R_raw = validate_z_R(z_in, R_in)
    p = z.shape[0]
    use_native_ser = (be == "cpp") or (use_native and nt >= 4 and p >= _SER_NATIVE_MIN_P)
    spec = prepare_spectral_ld(R_raw, device=device, n_threads=nt)
    U, U2, lam = spec.U, spec.U2, spec.lam

    if log_pi is None:
        lp = np.full(p, -math.log(p), dtype=np.float64)
    else:
        lp = np.asarray(log_pi, dtype=np.float64).copy()
        if lp.shape != (p,):
            raise ValueError(f"log_pi shape {lp.shape} != ({p},)")
        lp = lp - logsumexp_1d(lp)
    prior_weights = softmax_1d(lp)

    # Data-driven multiplicity-calibrated component prior: p_comp = 1 / (2 + m_eff)
    log_prior_odds = math.log(1.0 + max(1.0, spec.m_eff))
    lbf_enter = 0.5

    if p == 1 or float(np.max(np.abs(z))) <= 1e-12:
        if p == 1 and abs(z[0]) > 1e-12:
            al, mu, mu2, lbf_v, lbf_m, v1 = _ser_step(np.array([1.0]), z.copy(), lp, use_native=use_native, n_threads=nt)
            if v1 > 0.0 and lbf_m > lbf_enter:
                qa = sigmoid(lbf_m - log_prior_odds)
                pip = np.array([qa * al[0]], dtype=np.float64)
                css = _extract_credible_sets(spec, [al], [lbf_m], [v1], [qa], coverage, log_prior_odds)
                res_1 = FineMapResult(
                    pip=pip, alpha=al[None, :], mu=mu[None, :], mu2=mu2[None, :],
                    lbf=np.array([lbf_m]), lbf_variable=lbf_v[None, :], credible_sets=css,
                    prior_weights=prior_weights, beta_mean=al * mu * qa,
                    sigma2=1.0, s_mismatch=0.0, tau2_inf=0.0,
                    outlier_prob=np.zeros(1), flip_prob=np.zeros(1),
                    elbo=float(-0.5 * float(z[0] * z[0]) + _softplus_scalar(lbf_m - log_prior_odds) - _softplus_scalar(-log_prior_odds)),
                    converged=True, n_iter=1,
                    diagnostics={"m_eff": 1.0, "n_active": 1, "lam_min_raw": spec.lam_min_raw},
                )
                return (res_1, None) if _return_clean_init else res_1
        res_0 = FineMapResult(
            pip=np.zeros(p, dtype=np.float64),
            alpha=np.zeros((0, p), dtype=np.float64), mu=np.zeros((0, p), dtype=np.float64),
            mu2=np.zeros((0, p), dtype=np.float64), lbf=np.zeros(0, dtype=np.float64),
            lbf_variable=np.zeros((0, p), dtype=np.float64), credible_sets=[],
            prior_weights=prior_weights, beta_mean=np.zeros(p, dtype=np.float64),
            sigma2=1.0, s_mismatch=0.0, tau2_inf=0.0,
            outlier_prob=np.zeros(p, dtype=np.float64), flip_prob=np.zeros(p, dtype=np.float64),
            elbo=float(-0.5 * float(np.dot(z, z))), converged=True, n_iter=1,
            diagnostics={"m_eff": spec.m_eff, "n_active": 0, "lam_min_raw": spec.lam_min_raw},
        )
        return (res_0, None) if _return_clean_init else res_0

    uz_raw = U.T @ z
    clean_init_box: list[tuple[float, float]] | None = [] if _return_clean_init else None
    z_eff, flip_prob, outlier_prob, s_rob, s2_rob, log_bf_rep = _clean_z_bayesian(
        spec, z, uz_raw, use_native=use_native, n_threads=nt, _out_init=clean_init_box
    )
    uz = U.T @ z_eff

    qn_eff = spec.tail_energy_from_z(z_eff, uz)

    # Initial (sigma2, s_mis) via robust Student-t spectral profile ML (tau2=0 for greedy growth)
    s2_init, s_init, t2_init, ar_init = _estimate_noise_4(
        lam, uz * uz, allow_tau=False, robust_sigma=True, is_isolated=spec.is_isolated,
        lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=nt,
        n_null_implicit=spec.n_null_implicit, q_null_implicit=qn_eff, lam_tail=spec.lam_tail,
    )
    max_components = max(1, min(p, int(math.ceil(spec.m_eff * 2.0))))

    best = _run_ibss_fit(
        spec, uz, lp, lp, s2_init, s_init, t2_init,
        log_prior_odds, lbf_enter, max_components,
        use_native=use_native, n_threads=nt,
        z_vec=z_eff, a_res_init=ar_init, use_native_ser=use_native_ser,
    )
    total_iter = best["n_iter"]
    n_refines = 0

    # Canonical drop-CS-and-refit refinement (escapes multi-SNP LD-tagging IBSS local optima).
    # Compares candidates strictly at identical (sigma2, s_mis, tau2) so refinement cannot swap
    # a real sparse signal for inflated tau2; masks the CS and its tight LD twins (|r| >= 0.90).
    for _rround in range(2):
        qa_cur = [sigmoid(lm - log_prior_odds) for lm in best["lbfs"]]
        css_cur = _extract_credible_sets(spec, best["alphas"], best["lbfs"], best["vs"], qa_cur, 0.95, log_prior_odds)
        if not css_cur:
            break
        improved = False
        best_round = best
        tried_masks: set[bytes] = set()
        thrs = (0.90, 0.70)
        for cs in css_cur:
            idx_cs = cs["indices"]
            if len(idx_cs) >= p:
                continue
            max_r_cs = np.max(np.abs(spec.columns(idx_cs)), axis=1)
            for thr in thrs:
                mask_drop = max_r_cs >= thr
                if int(np.sum(~mask_drop)) < 1:
                    mask_drop = np.zeros(p, dtype=bool)
                    mask_drop[idx_cs] = True
                mkey = mask_drop.tobytes()
                if mkey in tried_masks:
                    continue
                tried_masks.add(mkey)
                lp_mask = lp.copy()
                lp_mask[mask_drop] = -np.inf
                if not np.any(np.isfinite(lp_mask)):
                    continue
                cand = _run_ibss_fit(
                    spec, uz, lp, lp_mask,
                    best["sigma2"], best["s_mis"], best["tau2"],
                    log_prior_odds, lbf_enter, max_components,
                    max_phase1=max(2, len(best["alphas"]) + 2),
                    max_phase2=30,
                    lock_noise_phase1=True,
                    lock_noise_phase2=True,
                    use_native=use_native, n_threads=nt,
                    z_vec=z_eff,
                    a_res_init=best["a_res"],
                    use_native_ser=use_native_ser,
                )
                total_iter += cand["n_iter"]
                if cand["elbo"] > best_round["elbo"] + 1e-3:
                    best_round = cand
                    improved = True
        if not improved:
            break
        best = best_round
        n_refines += 1
        # Warm-start polish of (sigma2, s_mis, tau2) and existing IBSS components on improved support
        tol_lc = max(1e-6 * max(1e-12, float(np.max(lam)) if lam.size > 0 else float(spec.lam_tail)), max(0.0, -spec.lam_min_raw))
        lc_p = np.where((lam > tol_lc) | spec.is_isolated, lam, 0.0)
        ml2_p = (float(np.sum(lc_p * lc_p)) + float(spec.n_null_implicit) * (spec.lam_tail * spec.lam_tail)) / float(max(1, spec.p))
        mg_p = (float(np.sum((4.0 * lc_p) / ((1.0 + lc_p) * (1.0 + lc_p)))) + float(spec.n_null_implicit) * ((4.0 * spec.lam_tail) / ((1.0 + spec.lam_tail) * (1.0 + spec.lam_tail)))) / float(max(1, spec.p))
        lh_b, lht_b, mod_b = _effective_mean_spectrum(spec, lc_p, best["sigma2"], best["s_mis"], best["tau2"], best["a_res"], ml2_p, mg_p)
        q_b, ur_p, qt_b, r_p = _compute_expected_spectral_energy_thin(spec, lh_b, uz, z_eff, best["alphas"], best["mus"], best["mu2s"], lam_clean=lc_p, lam_hat_tail=lht_b, c0=mod_b)
        s2_p, sm_p, t2_p, ar_p = _estimate_noise_4(
            lam, q_b, allow_tau=True, robust_sigma=False, is_isolated=spec.is_isolated,
            lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=nt,
            n_null_implicit=spec.n_null_implicit, q_null_implicit=qt_b, lam_tail=spec.lam_tail,
        )
        best["sigma2"], best["s_mis"], best["tau2"], best["a_res"] = s2_p, sm_p, t2_p, ar_p
        lh_p, lht_p, mod_p = _effective_mean_spectrum(spec, lc_p, s2_p, sm_p, t2_p, ar_p, ml2_p, mg_p)
        dv_p = spectral_variance(lc_p, s2_p, sm_p, t2_p, a_res=ar_p)
        dv_p = apply_isolated_ld_variance(spec, dv_p, lc_p, uz, s2_p, sm_p, z_vec=z_eff, a_res=ar_p)
        dt_p = spectral_variance_scalar(spec.lam_tail, s2_p, sm_p, t2_p, a_res=ar_p) if spec.is_thin else 1.0
        inv_dt_p = (1.0 / dt_p) if spec.is_thin else 0.0
        av_p = spec.a_diag(lh_p, 1.0 / dv_p, inv_dt_p, lam_tail_eff=lht_p if mod_p != 0.0 else None)
        wv_p = lh_p / dv_p
        use_r_p = bool(spec.is_thin and lht_p > 0.0)
        _, ur_p, _, r_p = _compute_expected_spectral_energy_thin(spec, lh_p, uz, z_eff, best["alphas"], best["mus"], best["mu2s"], lam_clean=lc_p, lam_hat_tail=lht_p, c0=mod_p)
        nk_p = [0.0] * len(best["alphas"])
        for _ in range(15):
            md_p = 0.0
            for li in range(len(best["alphas"])):
                ur_l = ur_p + lh_p * (_sparse_ut_matvec(U, best["alphas"][li], best["mus"][li]))
                if use_r_p and r_p is not None:
                    r_l = r_p + _sparse_reff_matvec(spec, best["alphas"][li], best["mus"][li], lc_p, lh_p, lht_p, mod_p)
                    c_l = spec.c_matvec(r_l, ur_l, lh_p, 1.0 / dv_p, inv_dt_p, lam_tail_eff=lht_p if mod_p != 0.0 else None)
                else:
                    r_l = None
                    c_l = U @ (wv_p * ur_l)
                al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(av_p, c_l, lp, use_native=use_native_ser, n_threads=nt)
                md_p = max(md_p, float(np.max(np.abs(al_n - best["alphas"][li]))))
                best["alphas"][li], best["mus"][li], best["mu2s"][li] = al_n, mu_n, mu2_n
                best["lbf_vars"][li], best["lbfs"][li], best["vs"][li] = lv_n, lm_n, vl_n
                nk_p[li] = _ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp, a_used=av_p)
                ur_p = ur_l - lh_p * (_sparse_ut_matvec(U, al_n, mu_n))
                if use_r_p and r_l is not None:
                    r_p = r_l - _sparse_reff_matvec(spec, al_n, mu_n, lc_p, lh_p, lht_p, mod_p)
            total_iter += 1
            if md_p < 1e-4:
                break
        qa_p = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(best["vs"], best["lbfs"])]
        qp_f, _, qt_f, _ = _compute_expected_spectral_energy_thin(spec, lh_p, uz, z_eff, best["alphas"], best["mus"], best["mu2s"], lam_clean=lc_p, lam_hat_tail=lht_p, c0=mod_p, q_active=qa_p)
        best["elbo"] = _compute_exact_elbo(
            lam, qp_f, dv_p, nk_p, best["vs"], log_prior_odds,
            n_null_implicit=spec.n_null_implicit, q_null_implicit=qt_f,
            d_tail=dt_p, lbfs=best["lbfs"],
        )

    alphas = list(best["alphas"])
    mus = list(best["mus"])
    mu2s = list(best["mu2s"])
    lbf_vars = list(best["lbf_vars"])
    lbfs = list(best["lbfs"])
    vs = list(best["vs"])
    sigma2 = best["sigma2"]
    s_mis = best["s_mis"]
    tau2 = best["tau2"]
    a_res_final = best["a_res"]

    elbo_final = float(best["elbo"])
    # Exact 1-pass symmetric marginalized LD-mismatch SER for multi-component loci under LD mismatch:
    # For component l, partial residual r_{-l} = z - R_eff b_{-l} carries irreducible LD-mismatch
    # uncertainty Delta b_{-l} with per-mode variance c_0 * lam^2 * sum_{m != l} q_m (u_k^T b_m)^2.
    if len(alphas) >= 2 and s_mis > 0.0:
        tol_m = max(1e-6 * max(1e-12, float(np.max(lam)) if lam.size > 0 else float(spec.lam_tail)), max(0.0, -spec.lam_min_raw))
        lc_m = np.where((lam > tol_m) | spec.is_isolated, lam, 0.0)
        ml2_m = (float(np.sum(lc_m * lc_m)) + float(spec.n_null_implicit) * (spec.lam_tail * spec.lam_tail)) / float(max(1, spec.p))
        mg_m = (float(np.sum((4.0 * lc_m) / ((1.0 + lc_m) * (1.0 + lc_m)))) + float(spec.n_null_implicit) * ((4.0 * spec.lam_tail) / ((1.0 + spec.lam_tail) * (1.0 + spec.lam_tail)))) / float(max(1, spec.p))
        lh_m, lht_m, c0_m = _effective_mean_spectrum(spec, lc_m, sigma2, s_mis, tau2, a_res_final, ml2_m, mg_m)
        if c0_m > 0.0:
            dv_m = spectral_variance(lc_m, sigma2, s_mis, tau2, a_res=a_res_final)
            dv_m = apply_isolated_ld_variance(spec, dv_m, lc_m, uz, sigma2, s_mis, z_vec=z_eff, a_res=a_res_final)
            dt_m = spectral_variance_scalar(spec.lam_tail, sigma2, s_mis, tau2, a_res=a_res_final) if spec.is_thin else 1.0
            inv_dt_m = (1.0 / dt_m) if spec.is_thin else 0.0
            use_r_m = bool(spec.is_thin and lht_m > 0.0)
            l2_m = lc_m * lc_m
            ubs_m = [_sparse_ut_matvec(U, al, mu) for al, mu in zip(alphas, mus)]
            qa_m = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
            ub_sum_m = np.zeros_like(uz)
            ub2_gsum_m = np.zeros_like(uz)
            for ql_m, ub_l in zip(qa_m, ubs_m):
                ub_sum_m += ub_l
                if ql_m > 0.0:
                    ub2_gsum_m += ql_m * (ub_l * ub_l)
            ur_m = uz - lh_m * ub_sum_m
            if use_r_m:
                r_m = z_eff.copy()
                for al_l, mu_l in zip(alphas, mus):
                    r_m -= _sparse_reff_matvec(spec, al_l, mu_l, lc_m, lh_m, lht_m, c0_m)
            else:
                r_m = None
            av_base: np.ndarray | None = None
            n_al, n_mu, n_mu2, n_lv, n_lb, n_v, n_nk = [], [], [], [], [], [], []
            post_c0_changed = False
            for l_idx in range(len(alphas)):
                ub_l = ubs_m[l_idx]
                ub2_o = np.maximum(0.0, ub2_gsum_m - qa_m[l_idx] * (ub_l * ub_l))
                dd_l = (c0_m * l2_m) * ub2_o
                if float(np.max(dd_l / dv_m)) <= 1e-12:
                    if av_base is None:
                        av_base = spec.a_diag(lh_m, 1.0 / dv_m, inv_dt_m, lam_tail_eff=lht_m)
                    n_al.append(alphas[l_idx])
                    n_mu.append(mus[l_idx])
                    n_mu2.append(mu2s[l_idx])
                    n_lv.append(lbf_vars[l_idx])
                    n_lb.append(lbfs[l_idx])
                    n_v.append(vs[l_idx])
                    n_nk.append(_ser_neg_kl_exact(alphas[l_idx], mus[l_idx], mu2s[l_idx], vs[l_idx], lp, a_used=av_base))
                    continue
                post_c0_changed = True
                ur_l = ur_m + lh_m * ub_l
                inv_dl = 1.0 / (dv_m + dd_l)
                av_l = spec.a_diag(lh_m, inv_dl, inv_dt_m, lam_tail_eff=lht_m)
                if use_r_m and r_m is not None:
                    r_l = r_m + _sparse_reff_matvec(spec, alphas[l_idx], mus[l_idx], lc_m, lh_m, lht_m, c0_m)
                    c_l = spec.c_matvec(r_l, ur_l, lh_m, inv_dl, inv_dt_m, lam_tail_eff=lht_m)
                else:
                    c_l = U @ ((lh_m * inv_dl) * ur_l)
                al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(av_l, c_l, lp, use_native=use_native_ser, n_threads=nt)
                n_al.append(al_n)
                n_mu.append(mu_n)
                n_mu2.append(mu2_n)
                n_lv.append(lv_n)
                n_lb.append(lm_n)
                n_v.append(vl_n)
                n_nk.append(_ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp, a_used=av_l))
            alphas, mus, mu2s, lbf_vars, lbfs, vs = n_al, n_mu, n_mu2, n_lv, n_lb, n_v
            if post_c0_changed:
                qa_post = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
                q_post, _, qt_post, _ = _compute_expected_spectral_energy_thin(
                    spec, lh_m, uz, z_eff, alphas, mus, mu2s,
                    lam_clean=lc_m, lam_hat_tail=lht_m, c0=c0_m, q_active=qa_post,
                )
                elbo_final = _compute_exact_elbo(
                    lam, q_post, dv_m, n_nk, vs, log_prior_odds,
                    n_null_implicit=spec.n_null_implicit, q_null_implicit=qt_post,
                    d_tail=dt_m, lbfs=lbfs,
                )

    # Sort components deterministically by descending lbf
    if alphas:
        order = sorted(range(len(alphas)), key=lambda i: (-lbfs[i], -vs[i]))
        alphas = [alphas[i] for i in order]
        mus = [mus[i] for i in order]
        mu2s = [mu2s[i] for i in order]
        lbf_vars = [lbf_vars[i] for i in order]
        lbfs = [lbfs[i] for i in order]
        vs = [vs[i] for i in order]

    q_active = [sigmoid(lm - log_prior_odds) for lm in lbfs]
    if alphas:
        alpha_arr = np.stack(alphas, axis=0)
        mu_arr = np.stack(mus, axis=0)
        mu2_arr = np.stack(mu2s, axis=0)
        lbf_var_arr = np.stack(lbf_vars, axis=0)
        lbf_arr = np.array(lbfs, dtype=np.float64)
        qa_arr = np.array(q_active, dtype=np.float64)[:, None]
        pip = np.clip(1.0 - np.prod(1.0 - np.clip(qa_arr * alpha_arr, 0.0, 1.0), axis=0), 0.0, 1.0)
        beta_mean = np.sum(qa_arr * alpha_arr * mu_arr, axis=0)
    else:
        alpha_arr = np.zeros((0, p), dtype=np.float64)
        mu_arr = np.zeros((0, p), dtype=np.float64)
        mu2_arr = np.zeros((0, p), dtype=np.float64)
        lbf_var_arr = np.zeros((0, p), dtype=np.float64)
        lbf_arr = np.zeros(0, dtype=np.float64)
        pip = np.zeros(p, dtype=np.float64)
        beta_mean = np.zeros(p, dtype=np.float64)

    css = _extract_credible_sets(spec, alphas, lbfs, vs, q_active, coverage, log_prior_odds)

    diag = {
        "m_eff": float(spec.m_eff),
        "rank_pos": int(spec.rank_pos),
        "lam_min_raw": float(spec.lam_min_raw),
        "n_components": int(len(alphas)),
        "n_cs": int(len(css)),
        "a_res": float(a_res_final),
        "s_rob_loo": float(s_rob),
        "sigma2_rob_init": float(s2_rob),
        "log_bf_repair": float(log_bf_rep),
        "n_refines": int(n_refines),
        "n_flagged_flip": int(np.sum(flip_prob > 0.5)),
        "n_flagged_outlier": int(np.sum(outlier_prob > 0.5)),
        "max_prior_var": float(max(vs)) if vs else 0.0,
        "log_prior_odds": float(log_prior_odds),
        "n": float(n) if n is not None else None,
    }
    if spec._ld_op is not None and not isinstance(spec._ld_op, FactoredLD):
        diag["sparse_ritz_residual"] = float(spec.ritz_residual)
        diag["sparse_rank_stop_reason"] = str(spec.rank_stop_reason)
        if spec.rank_memory_capped:
            diag["sparse_rank_memory_capped"] = True
    res_out = FineMapResult(
        pip=pip,
        alpha=alpha_arr,
        mu=mu_arr,
        mu2=mu2_arr,
        lbf=lbf_arr,
        lbf_variable=lbf_var_arr,
        credible_sets=css,
        prior_weights=prior_weights,
        beta_mean=beta_mean,
        sigma2=float(sigma2),
        s_mismatch=float(s_mis),
        tau2_inf=float(tau2),
        outlier_prob=np.clip(outlier_prob, 0.0, 1.0),
        flip_prob=np.clip(flip_prob, 0.0, 1.0),
        elbo=float(np.clip(elbo_final, -1e300, 1e300)) if math.isfinite(elbo_final) else (-1e300 if elbo_final < 0 else 0.0),
        converged=bool(best["converged"]),
        n_iter=int(total_iter),
        diagnostics=diag,
    )
    return (res_out, (uz_raw, clean_init_box[0][0], clean_init_box[0][1])) if (_return_clean_init and clean_init_box) else res_out


def _fit_ard_logistic_weights(
    A_list: list[np.ndarray],
    pip_list: list[np.ndarray],
    resp_list: list[list[tuple[float, np.ndarray]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Empirical-Bayes MacKay ARD + multiplicity-adjusted Laplace-BMA functional prior."""
    n_loci = len(A_list)
    q = A_list[0].shape[1] if n_loci > 0 else 0
    if q == 0:
        lps = [np.full(A.shape[0], -math.log(A.shape[0]), dtype=np.float64) for A in A_list]
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), lps

    A_cat = np.vstack([np.asarray(A, dtype=np.float64) for A in A_list])
    mean_f = np.mean(A_cat, axis=0)
    std_f = np.std(A_cat, axis=0)
    active = std_f > 1e-12
    safe_std = np.where(active, std_f, 1.0)
    A_std = [(np.asarray(A, dtype=np.float64) - mean_f[None, :]) / safe_std[None, :] for A in A_list]

    locus_w = np.zeros(n_loci, dtype=np.float64)
    emp_feat = np.zeros(q, dtype=np.float64)
    tot_w = 0.0
    if resp_list is not None:
        for b, rs in enumerate(resp_list):
            for wf, al in rs:
                if wf > 1e-4:
                    locus_w[b] += float(wf)
                    emp_feat += float(wf) * (al @ A_std[b])
                    tot_w += float(wf)
    else:
        for b, pip in enumerate(pip_list):
            pp = np.clip(np.asarray(pip, dtype=np.float64), 0.0, 1.0)
            wb = float(np.sum(pp))
            if wb > 1e-4:
                locus_w[b] += wb
                emp_feat += pp @ A_std[b]
                tot_w += wb

    if tot_w < 0.5 or not np.any(active):
        lps = [np.full(A.shape[0], -math.log(A.shape[0]), dtype=np.float64) for A in A_list]
        return np.zeros(q, dtype=np.float64), np.full(q, 1e12, dtype=np.float64), lps

    used = [b for b in range(n_loci) if locus_w[b] > 0.0]
    bounds = [(-6.0, 6.0) if active[f] else (0.0, 0.0) for f in range(q)]
    theta = np.zeros(q, dtype=np.float64)
    lam = np.where(active, 1.0, 1e12)
    H_data = np.zeros((q, q), dtype=np.float64)

    for _ in range(25):
        def nll_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
            nll = -float(np.dot(emp_feat, th)) + 0.5 * float(np.sum(lam * th * th))
            exp_f = np.zeros(q, dtype=np.float64)
            for b in used:
                Ab = A_std[b]
                wb = locus_w[b]
                logits = Ab @ th
                mx = float(np.max(logits))
                ex = np.exp(logits - mx)
                se = float(np.sum(ex))
                nll += wb * (mx + math.log(max(se, 1e-300)))
                exp_f += (wb / max(se, 1e-300)) * (ex @ Ab)
            grad = exp_f - emp_feat + lam * th
            grad[~active] = 0.0
            return nll, grad

        opt = minimize(
            nll_grad, theta, method="L-BFGS-B", jac=True, bounds=bounds,
            options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": 40},
        )
        theta = opt.x.copy()
        H_data = np.zeros((q, q), dtype=np.float64)
        for b in used:
            Ab = A_std[b]
            wb = locus_w[b]
            logits = Ab @ theta
            logits -= float(np.max(logits))
            ex = np.exp(logits)
            pb = ex / float(np.sum(ex))
            diff = Ab - (pb @ Ab)[None, :]
            H_data += wb * ((diff * pb[:, None]).T @ diff)
        H = H_data + np.diag(lam)
        try:
            cov = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(H)
        diag_cov = np.maximum(np.diag(cov), 1e-12)
        lam_new = np.where(active, 1.0 / np.maximum(theta * theta + diag_cov, 1e-6), 1e12)
        lam_new = np.clip(lam_new, 1e-4, 1e12)
        if float(np.max(np.abs(np.log(lam_new) - np.log(lam)))) < 1e-3:
            lam = lam_new
            break
        lam = lam_new

    q_act = int(np.sum(active))
    log_odds_prior = math.log(max(1.0, float(q_act)))
    H_diag = np.maximum(np.diag(H_data), 1e-12)
    theta_bma = np.zeros(q, dtype=np.float64)
    for f in range(q):
        if not active[f] or lam[f] > 1e6:
            continue
        hd = float(H_diag[f])
        vf = 1.0 / float(lam[f])
        zf2 = (theta[f] * theta[f]) * ((hd + lam[f]) ** 2) / hd
        lbf_f = 0.5 * (zf2 * (hd * vf) / (1.0 + hd * vf) - math.log(1.0 + hd * vf))
        theta_bma[f] = sigmoid(lbf_f - log_odds_prior) * theta[f]

    theta_bma = np.clip(theta_bma, -6.0, 6.0)
    theta_raw = np.where(active, theta_bma / safe_std, 0.0)
    lps: list[np.ndarray] = []
    for Ab in A_std:
        sc = np.clip(Ab @ theta_bma, -15.0, 15.0)
        lps.append(sc - logsumexp_1d(sc))
    return theta_raw, lam, lps

def finemap(
    z: np.ndarray,
    R: np.ndarray,
    n: float | None = None,
    annotations: np.ndarray | None = None,
    coverage: float = 0.95,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
) -> FineMapResult:
    """Zero-tuning-knob single-locus fine-mapping via spectral-tempered dynamic SuSiE.

    Note: ``n`` is optional metadata (validated and recorded in ``diagnostics["n"]``);
    single-locus inference operates directly on standardized z-scores, whereas
    :func:`finemap_multi_ancestry` uses ``n_list`` for relative cross-ancestry scaling.
    """
    validate_runtime_args(device, backend, n_threads)
    n = validate_optional_n(n)
    if not (np.isfinite(float(coverage)) and 0.0 < float(coverage) < 1.0):
        raise ValueError(f"coverage must be in (0, 1), got {coverage}")
    res = _solve_single_locus(z, R, log_pi=None, coverage=float(coverage), n=n, device=device, backend=backend, n_threads=n_threads)
    if annotations is not None:
        A = np.asarray(annotations, dtype=np.float64)
        if A.ndim == 1:
            A = A[:, None]
        if A.shape[0] != res.pip.shape[0]:
            raise ValueError(f"annotations rows {A.shape[0]} != len(z) {res.pip.shape[0]}")
        if not np.all(np.isfinite(A)):
            raise ValueError("annotations contain non-finite values")
        if A.shape[1] > 0:
            _, R_val = validate_z_R(z, R)
            spec_ann = prepare_spectral_ld(R_val, device=device, n_threads=n_threads)
            # 2 EM iterations of single-locus ARD empirical Bayes
            for _ in range(2):
                _, _, lps = _fit_ard_logistic_weights([A], [res.pip])
                res = _solve_single_locus(z, spec_ann, log_pi=lps[0], coverage=float(coverage), n=n, device=device, backend=backend, n_threads=n_threads)
    return res


def finemap_batch(
    loci: list[dict[str, Any]],
    coverage: float = 0.95,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
) -> dict[str, Any]:
    """Batch fine-mapping with joint ARD empirical-Bayes functional prior learning."""
    validate_runtime_args(device, backend, n_threads)
    if not (np.isfinite(float(coverage)) and 0.0 < float(coverage) < 1.0):
        raise ValueError(f"coverage must be in (0, 1), got {coverage}")
    for i, loc in enumerate(loci):
        if not isinstance(loc, dict) or "z" not in loc or "R" not in loc:
            raise ValueError(f"loci[{i}] must be a dict containing 'z' and 'R'")
        validate_optional_n(loc.get("n"), name=f"loci[{i}]['n']")
    if len(loci) == 0:
        return {"results": [], "annotation_weights": None, "annotation_enrichment": None, "diagnostics": {"n_loci": 0}}

    ann_flags = ["annotations" in loc and loc["annotations"] is not None for loc in loci]
    any_ann = any(ann_flags)
    results = [
        _solve_single_locus(
            loc["z"], loc["R"], log_pi=None, coverage=float(coverage), n=loc.get("n"),
            device=device, backend=backend, n_threads=n_threads,
        )
        for loc in loci
    ]

    if not any_ann:
        return {
            "results": results,
            "annotation_weights": None,
            "annotation_enrichment": None,
            "diagnostics": {"n_loci": len(loci), "em_iters": 0, "has_annotations": False},
        }

    ann_indices = [i for i, flag in enumerate(ann_flags) if flag]
    if len(ann_indices) < len(loci):
        n_miss = len(loci) - len(ann_indices)
        warnings.warn(
            f"finemap_batch: {n_miss} of {len(loci)} loci omit 'annotations'; "
            f"fitting ARD weights on the {len(ann_indices)} annotated loci and applying a uniform prior to unannotated loci.",
            UserWarning,
            stacklevel=2,
        )

    A_list = []
    for idx in ann_indices:
        loc = loci[idx]
        r = results[idx]
        A = np.asarray(loc["annotations"], dtype=np.float64)
        if A.ndim == 1:
            A = A[:, None]
        if A.shape[0] != r.pip.shape[0]:
            raise ValueError("annotations row count mismatch in finemap_batch")
        if not np.all(np.isfinite(A)):
            raise ValueError("annotations contain non-finite values")
        A_list.append(A)

    q = A_list[0].shape[1]
    theta = np.zeros(q, dtype=np.float64)
    lam_ard = np.full(q, 1e6, dtype=np.float64)
    em_iters = 0

    if q == 0:
        return {"results": results, "annotation_weights": [], "annotation_enrichment": [], "diagnostics": {"n_loci": int(len(loci)), "n_annotations": 0, "em_iters": 0, "has_annotations": True, "max_abs_weight": 0.0, "min_ard_precision": 0.0}}
    if any(A.shape[1] != q for A in A_list):
        raise ValueError("annotations column count mismatch across loci in finemap_batch")
    lps_unif = [
        np.full(results[idx].pip.shape[0], -math.log(results[idx].pip.shape[0]), dtype=np.float64)
        for idx in ann_indices
    ]
    lps_prev = lps_unif
    for em_iters in range(1, 5):
        pips = [results[idx].pip for idx in ann_indices]
        resps = []
        for idx in ann_indices:
            r = results[idx]
            m_eff = float(r.diagnostics.get("m_eff", max(1.0, float(r.pip.shape[0]))))
            lo = math.log(1.0 + m_eff)
            resps.append([(sigmoid(float(r.lbf[k]) - lo), r.alpha[k]) for k in range(r.alpha.shape[0])])
        theta, lam_ard, lps = _fit_ard_logistic_weights(A_list, pips, resp_list=resps)
        # Unit-invariant log-prior criteria (invariant under arbitrary positive column rescaling of A)
        max_shift_unif = max(float(np.max(np.abs(lp - lu))) for lp, lu in zip(lps, lps_unif))
        if max_shift_unif < 1e-4:
            # All annotations shrunk cleanly to zero by ARD evidence; exact uniform prior
            break
        for idx, lp in zip(ann_indices, lps):
            loc = loci[idx]
            results[idx] = _solve_single_locus(
                loc["z"], loc["R"], log_pi=lp, coverage=float(coverage), n=loc.get("n"), device=device, backend=backend, n_threads=n_threads
            )
        max_dlp = max(float(np.max(np.abs(lp - lpp))) for lp, lpp in zip(lps, lps_prev))
        if max_dlp < 1e-4:
            break
        lps_prev = lps

    return {
        "results": results,
        "annotation_weights": theta.tolist(),
        "annotation_enrichment": np.exp(np.clip(theta, -15.0, 15.0)).tolist(),
        "diagnostics": {
            "n_loci": int(len(loci)),
            "n_annotations": int(q),
            "em_iters": int(em_iters),
            "has_annotations": True,
            "max_abs_weight": float(np.max(np.abs(theta))) if q else 0.0,
            "min_ard_precision": float(np.min(lam_ard)) if q else 0.0,
        },
    }
