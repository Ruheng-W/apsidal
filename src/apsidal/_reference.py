"""Pure-NumPy twin reference implementing the core spectral-tempered SuSiE-inf equation."""
from __future__ import annotations

import math
import numpy as np


def _lse(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m)))) if np.isfinite(m) else m


def _softmax(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    e = np.exp(x - m)
    return e / np.sum(e)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))


def _ref_ser(a: np.ndarray, c: np.ndarray, log_pi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Direct single-effect regression using explicit grid search over prior variance V."""
    p = len(a)
    pos = a > 1e-12
    if not np.any(pos):
        return _softmax(log_pi), np.zeros(p), np.zeros(p), 0.0, 0.0
    z2 = np.where(pos, c * c / np.where(pos, a, 1.0), 0.0)
    v_max = float(np.max(np.where(pos, np.maximum(0.0, z2 - 1.0) / np.where(pos, a, 1.0), 0.0)))
    if v_max <= 1e-12:
        return _softmax(log_pi), np.zeros(p), np.zeros(p), 0.0, 0.0
    v_hi = max(v_max * 4.0, 1.0 / max(float(np.min(a[pos])), 1e-6))
    lp_norm = _lse(log_pi[pos])
    v_coarse = np.geomspace(max(1e-6, v_hi * 1e-8), v_hi, 25)
    objs = []
    for v in v_coarse:
        av = a[pos] * v
        lbf = 0.5 * (-np.log1p(av) + z2[pos] * av / (1.0 + av))
        objs.append(_lse(log_pi[pos] + lbf) - lp_norm)
    bi = int(np.argmax(objs))
    best_obj, best_v = float(objs[bi]), float(v_coarse[bi])
    v_fine = np.geomspace(float(v_coarse[max(0, bi - 1)]), float(v_coarse[min(24, bi + 1)]), 13)
    for v in v_fine:
        av = a[pos] * v
        lbf = 0.5 * (-np.log1p(av) + z2[pos] * av / (1.0 + av))
        obj = _lse(log_pi[pos] + lbf) - lp_norm
        if obj > best_obj:
            best_obj, best_v = float(obj), float(v)
    if best_obj <= 1e-10:
        return _softmax(log_pi), np.zeros(p), np.zeros(p), 0.0, 0.0
    lbf_var = np.zeros(p)
    av = a[pos] * best_v
    lbf_var[pos] = 0.5 * (-np.log1p(av) + z2[pos] * av / (1.0 + av))
    pv = np.where(pos, best_v / (1.0 + a * best_v), 0.0)
    mu = pv * c
    mu2 = mu * mu + pv
    alpha = _softmax(np.where(pos, log_pi + lbf_var, -np.inf))
    return alpha, mu, mu2, best_obj, best_v


def reference_finemap_fixed_noise(
    z: np.ndarray,
    R: np.ndarray,
    sigma2: float = 1.0,
    s: float = 0.0,
    tau2: float = 0.0,
    s_half: float = 0.0,
) -> dict[str, np.ndarray | float]:
    """Direct explicit-matrix IBSS twin reference for z ~ N(R b, Sigma(sigma2, s, tau2)).

    Computes P = Sigma^{-1} explicitly in data space (no cached spectral tricks) to verify
    algebraic equivalence of the fast spectral-basis solver.
    """
    z = np.asarray(z, dtype=np.float64)
    R = 0.5 * (np.asarray(R, dtype=np.float64) + np.asarray(R, dtype=np.float64).T)
    np.fill_diagonal(R, 1.0)
    p = len(z)
    vals, vecs = np.linalg.eigh(R)
    lam_min_raw = float(vals[0])
    lam_pos = np.maximum(vals, 0.0)
    lam_sum = float(np.sum(lam_pos))
    m_eff = float(np.clip((np.sum(np.sqrt(lam_pos))) ** 2 / max(lam_sum, 1e-12), 1.0, float(p)))
    tol_l = max(1e-6 * max(1e-12, float(np.max(lam_pos))), 4.0 * max(0.0, -lam_min_raw))
    lam = np.where(lam_pos > tol_l, lam_pos, 0.0)
    d = np.maximum(sigma2 * ((1.0 - s) * lam + s) + s_half * np.sqrt(lam) + tau2 * lam * lam, 1e-12)
    P = (vecs * (1.0 / d)) @ vecs.T
    R_psd = (vecs * lam) @ vecs.T
    PR = P @ R_psd
    a = np.diag(R_psd.T @ PR)
    log_pi = np.full(p, -math.log(p))
    log_odds = math.log(1.0 + m_eff)

    alphas: list[np.ndarray] = []
    mus: list[np.ndarray] = []
    lbfs: list[float] = []
    r = z.copy()
    for _ in range(p):
        c = PR.T @ r
        al, mu, _, lm, vl = _ref_ser(a, c, log_pi)
        if vl <= 0.0 or lm <= 0.5:
            break
        alphas.append(al)
        mus.append(mu)
        lbfs.append(lm)
        r = r - R_psd @ (al * mu)
        for l in range(len(alphas)):
            rl = r + R_psd @ (alphas[l] * mus[l])
            al_n, mu_n, _, lm_n, _ = _ref_ser(a, PR.T @ rl, log_pi)
            alphas[l], mus[l], lbfs[l] = al_n, mu_n, lm_n
            r = rl - R_psd @ (al_n * mu_n)

    for _ in range(80):
        md = 0.0
        for l in range(len(alphas)):
            rl = r + R_psd @ (alphas[l] * mus[l])
            al_n, mu_n, _, lm_n, _ = _ref_ser(a, PR.T @ rl, log_pi)
            md = max(md, float(np.max(np.abs(al_n - alphas[l]))))
            alphas[l], mus[l], lbfs[l] = al_n, mu_n, lm_n
            r = rl - R_psd @ (al_n * mu_n)
        if md < 1e-4:
            break

    if not alphas:
        return {"pip": np.zeros(p), "beta_mean": np.zeros(p), "n_components": 0}
    qa = np.array([_sigmoid(lm - log_odds) for lm in lbfs])[:, None]
    A = np.stack(alphas, axis=0)
    M = np.stack(mus, axis=0)
    pip = 1.0 - np.prod(1.0 - qa * A, axis=0)
    beta_mean = np.sum(qa * A * M, axis=0)
    return {"pip": np.clip(pip, 0.0, 1.0), "beta_mean": beta_mean, "n_components": len(alphas)}
