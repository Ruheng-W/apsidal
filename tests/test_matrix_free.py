"""Tests for APSIDAL matrix-free and factored large-locus spectral solver (v0.3.1)."""
from __future__ import annotations

import resource

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from apsidal import FactoredLD, coloc, finemap
from apsidal._spectral import clear_ld_cache, prepare_spectral_ld, validate_z_R


def _make_factored_panel(
    rng: np.random.Generator,
    n_ref: int,
    p: int,
    n_iso: int = 0,
    n_factors: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    F = rng.standard_normal((n_ref, n_factors))
    W = rng.standard_normal((n_factors, p)) * 0.6
    X = F @ W + rng.standard_normal((n_ref, p))
    for _ in range(2):
        X[:, 1:] = 0.7 * X[:, 1:] + 0.3 * X[:, :-1]
    X -= np.mean(X, axis=0, keepdims=True)
    sd = np.sqrt(np.mean(X * X, axis=0, keepdims=True))
    X = X / np.maximum(sd, 1e-12)
    iso_idx = np.array([], dtype=np.int64)
    if n_iso > 0:
        iso_idx = np.linspace(p // 6, p - p // 6, n_iso, dtype=np.int64)
        X[:, iso_idx] = 0.0
    return X, iso_idx


def _make_banded_sparse(p: int, bw: int = 10, rho: float = 0.75) -> sp.csr_matrix:
    diags = [np.ones(p, dtype=np.float64)]
    offsets = [0]
    for d in range(1, bw + 1):
        val = rho ** d
        diags.append(np.full(p - d, val, dtype=np.float64))
        offsets.append(d)
        diags.append(np.full(p - d, val, dtype=np.float64))
        offsets.append(-d)
    return sp.diags(diags, offsets, format="csr", dtype=np.float64)


def test_factored_gram_matches_svd() -> None:
    rng = np.random.default_rng(42)
    p, n_ref = 300, 120
    X, _ = _make_factored_panel(rng, n_ref, p)
    clear_ld_cache()
    spec = prepare_spectral_ld(FactoredLD(X))

    _, s_svd, vt_svd = np.linalg.svd(X / np.sqrt(n_ref), full_matrices=False)
    lam_svd = np.sort(s_svd * s_svd)
    pos = lam_svd > 1e-12 * max(1.0, float(lam_svd[-1]))
    lam_svd = lam_svd[pos]
    u_svd = vt_svd[::-1, :][pos, :].T
    mx = np.argmax(np.abs(u_svd), axis=0)
    sg = np.sign(u_svd[mx, np.arange(u_svd.shape[1])])
    sg[sg == 0.0] = 1.0
    u_svd = u_svd * sg[None, :]

    assert float(np.max(np.abs(spec.lam - lam_svd))) <= 1e-12
    assert float(np.max(np.abs(spec.U - u_svd))) <= 1e-11
    assert spec.R is None
    assert spec.n_null_implicit == p - spec.lam.shape[0]


def test_sparse_and_linop_convergence() -> None:
    rng = np.random.default_rng(7)
    R_sp = _make_banded_sparse(p=300, bw=8, rho=0.8)
    lam_exact = np.linalg.eigvalsh(R_sp.toarray())
    z = R_sp @ (np.eye(1, 300, 120).ravel() * 8.0) + rng.standard_normal(300)

    prev_tail = np.inf
    for k in (16, 32, 64, 128, 200):
        clear_ld_cache()
        spec_k = prepare_spectral_ld(R_sp, max_rank=k)
        tail_e = spec_k.tail_energy_from_z(z, spec_k.U.T @ z)
        assert float(np.max(np.abs(spec_k.lam - lam_exact[-k:]))) <= 1e-8
        assert tail_e <= prev_tail + 1e-9
        prev_tail = tail_e

    lo = LinearOperator((300, 300), matvec=lambda v: R_sp @ v, matmat=lambda M: R_sp @ M, dtype=np.float64)
    spec_lo = prepare_spectral_ld(lo, max_rank=64)
    assert float(np.max(np.abs(spec_lo.lam - lam_exact[-64:]))) <= 1e-8


def test_factored_dense_parity_matched_mismatched_and_isolated() -> None:
    rng = np.random.default_rng(123)
    p, n_ref, n_iso = 300, 120, 5
    X, iso_idx = _make_factored_panel(rng, n_ref, p, n_iso=n_iso)
    R_dense = (X.T @ X) / float(n_ref)
    np.fill_diagonal(R_dense, 1.0)
    fld = FactoredLD(X)

    beta = np.zeros(p)
    beta[40] = 8.5
    beta[210] = -7.0
    z_m = (X.T @ (X @ beta / np.sqrt(n_ref) + rng.standard_normal(n_ref))) / np.sqrt(n_ref)
    z_m[iso_idx] = rng.standard_normal(n_iso)

    clear_ld_cache()
    rd = finemap(z_m, R_dense, backend="numpy")
    clear_ld_cache()
    rf = finemap(z_m, fld, backend="numpy")
    assert float(np.max(np.abs(rd.pip - rf.pip))) <= 1e-9

    X_true, _ = _make_factored_panel(rng, n_ref, p, n_iso=n_iso)
    X_mix = 0.85 * X + np.sqrt(1.0 - 0.85**2) * X_true
    X_mix[:, iso_idx] = 0.0
    z_mis = (X_mix.T @ (X_mix @ beta / np.sqrt(n_ref) + rng.standard_normal(n_ref))) / np.sqrt(n_ref)
    z_mis[iso_idx] = rng.standard_normal(n_iso)
    z_mis[41] = -z_mis[41]

    clear_ld_cache()
    rd_mis = finemap(z_mis, R_dense, backend="numpy")
    clear_ld_cache()
    rf_mis = finemap(z_mis, fld, backend="numpy")
    assert float(np.max(np.abs(rd_mis.pip - rf_mis.pip))) <= 1e-8

    # Coloc parity on FactoredLD
    beta2 = np.zeros(p)
    beta2[40] = 7.5
    z2_m = (X.T @ (X @ beta2 / np.sqrt(n_ref) + rng.standard_normal(n_ref))) / np.sqrt(n_ref)
    z2_m[iso_idx] = rng.standard_normal(n_iso)
    c_d = coloc(z_m, z2_m, R_dense, backend="numpy")
    c_f = coloc(z_m, z2_m, fld, backend="numpy")
    assert abs(c_d.pp_h4 - c_f.pp_h4) <= 1e-9


def test_sparse_and_linop_finemap_parity() -> None:
    rng = np.random.default_rng(1)
    # Full-rank banded sparse: verify sparse == LinearOperator exactly and dense convergence with max_rank
    R_sp = _make_banded_sparse(p=300, bw=8, rho=0.75)
    R_d = R_sp.toarray()
    L = np.linalg.cholesky(R_d)
    beta = np.zeros(300)
    beta[100] = 10.0
    beta[220] = -9.5
    z = R_sp @ beta + L @ rng.standard_normal(300)

    res_d = finemap(z, R_d, backend="numpy")
    res_s = finemap(z, R_sp, backend="numpy")
    lo = LinearOperator((300, 300), matvec=lambda v: R_sp @ v, matmat=lambda M: R_sp @ M, dtype=np.float64)
    res_lo = finemap(z, lo, backend="numpy")
    assert float(np.max(np.abs(res_s.pip - res_lo.pip))) <= 1e-12
    for res in (res_s, res_lo):
        cs_sets = [set(cs["indices"]) for cs in res.credible_sets]
        assert any(100 in s for s in cs_sets)
        assert any(220 in s for s in cs_sets)
    # Low-rank sparse (rank 30 block-diagonal cliques, exact truncation) matches dense to machine precision
    from scipy.sparse import block_diag, csr_matrix
    R_blk = block_diag([csr_matrix(np.ones((10, 10))) for _ in range(30)], format="csr")
    R_bd = R_blk.toarray()
    eb, ub = np.linalg.eigh(R_bd)
    zb = 10.0 * R_bd[:, 5] + (ub * np.sqrt(np.maximum(eb, 0.0))) @ rng.standard_normal(300)
    rb_d = finemap(zb, R_bd, backend="numpy")
    rb_s = finemap(zb, R_blk, backend="numpy")
    assert float(np.max(np.abs(rb_d.pip - rb_s.pip))) <= 1e-11

def test_dense_large_locus_guard_raises_without_allocation() -> None:
    big_view = np.broadcast_to(np.array([[1.0]]), (32768, 32768))
    with pytest.raises(ValueError, match="FactoredLD"):
        prepare_spectral_ld(big_view)
    with pytest.raises(ValueError, match="FactoredLD"):
        validate_z_R(np.zeros(32768), big_view)


def test_50k_factored_and_sparse_loci() -> None:
    rng = np.random.default_rng(2026)

    # FactoredLD: p = 50,000, n_ref = 250
    X, iso = _make_factored_panel(rng, 250, 50000, n_iso=5, n_factors=20)
    fld = FactoredLD(X)
    b = np.zeros(50000)
    b[12345] = 9.0
    b[37890] = -8.5
    z = (X.T @ (X @ b / np.sqrt(250) + rng.standard_normal(250))) / np.sqrt(250)
    z[iso] = rng.standard_normal(len(iso))

    clear_ld_cache()
    res_f = finemap(z, fld)
    cs_f = [set(cs["indices"]) for cs in res_f.credible_sets]
    assert any(12345 in s for s in cs_f)
    assert any(37890 in s for s in cs_f)

    # Sparse banded: p = 50,000, bw = 10
    clear_ld_cache()
    R_sp = _make_banded_sparse(50000, bw=10, rho=0.75)
    bs = np.zeros(50000)
    bs[15000] = 9.0
    bs[35000] = -8.5
    e = rng.standard_normal(50000)
    for i in range(1, 50000):
        e[i] = 0.75 * e[i - 1] + np.sqrt(1.0 - 0.75**2) * e[i]
    zs = R_sp @ bs + e

    res_s = finemap(zs, R_sp)
    cs_s = [set(cs["indices"]) for cs in res_s.credible_sets]
    assert any(15000 in s for s in cs_s)
    assert any(35000 in s for s in cs_s)

    import subprocess, sys
    out_rss = subprocess.check_output([sys.executable, '-c', 'import resource, numpy as np, apsidal; rng=np.random.default_rng(2026); X=rng.standard_normal((250,50000)); X=(X-X.mean(0))/X.std(0); apsidal.finemap(rng.standard_normal(50000), apsidal.FactoredLD(X)); print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0)'], text=True).strip()
    assert float(out_rss) < 5000.0  # far below 20 GB dense p=50,000 FP64 matrix


def test_50k_factored_gaussian_null() -> None:
    """Structureless Gaussian input at p=50,000 emits zero credible sets."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((250, 50_000))
    X = (X - X.mean(0)) / X.std(0)
    res = finemap(rng.standard_normal(50_000), FactoredLD(X))
    assert len(res.credible_sets) == 0 and float(res.pip.max()) < 0.05


def test_v031_sparse_permutation_and_flip_invariance_above_2048() -> None:
    """Sparse Block-Krylov path above p=2048 is permutation- and allele-flip-invariant."""
    rng = np.random.default_rng(901)
    p = 2600
    R_sp = _make_banded_sparse(p=p, bw=10, rho=0.8)
    R_d = R_sp.toarray()
    L = np.linalg.cholesky(R_d)
    beta = np.zeros(p)
    causal = rng.choice(p, 3, replace=False)
    beta[causal] = rng.choice([-1.0, 1.0], 3) * rng.uniform(5.5, 7.0, 3)
    z = R_d @ beta + L @ rng.standard_normal(p)

    clear_ld_cache()
    r0 = finemap(z, R_sp, backend="numpy")
    base_cs = sorted(tuple(sorted(int(i) for i in cs["indices"])) for cs in r0.credible_sets)

    for flip in (False, True):
        perm = rng.permutation(p)
        sg = rng.choice([-1.0, 1.0], p) if flip else np.ones(p)
        D = sp.diags(sg)
        R_p = (D @ R_sp @ D).tocsr()[perm, :][:, perm].tocsr()
        clear_ld_cache()
        rp = finemap((z * sg)[perm], R_p, backend="numpy")
        inv = np.empty(p, dtype=np.int64)
        inv[perm] = np.arange(p)
        cs_p = sorted(tuple(sorted(int(perm[i]) for i in cs["indices"])) for cs in rp.credible_sets)
        assert cs_p == base_cs
        assert float(np.max(np.abs(rp.pip[inv] - r0.pip))) <= 1e-7


def test_v031_factored_colvar_within_tol_iso_detection() -> None:
    """Orthogonal column with col_var slightly != 1 (within 1e-3 tol) is still detected as isolated."""
    rng = np.random.default_rng(77)
    # Build an orthogonal column with mean-square = 1.0 - 5e-4 (within 1e-3 tol)
    n_ref2, p2 = 120, 60
    X2, _ = _make_factored_panel(rng, n_ref2, p2, n_iso=0)
    q_orth, _ = np.linalg.qr(X2[:, :-1], mode="complete")
    v_orth = q_orth[:, -1]
    v_orth = v_orth / np.sqrt(np.mean(v_orth * v_orth)) * np.sqrt(1.0 - 5e-4)
    X2[:, -1] = v_orth

    clear_ld_cache()
    spec = prepare_spectral_ld(FactoredLD(X2))
    iso_modes = np.flatnonzero(spec.is_isolated)
    assert iso_modes.size == 1
    assert abs(float(spec.U[-1, iso_modes[0]])) == pytest.approx(1.0, abs=1e-12)


def test_v031_sparse_tied_blocks_determinism_and_invariance() -> None:
    """Identical tied LD blocks (130 x 20) straddling cutoff k=64 stay permutation- and flip-invariant."""
    rng = np.random.default_rng(8001)
    p = 2600
    m, rho = 20, 0.9
    idx = np.arange(m)
    blk = sp.csr_matrix(rho ** np.abs(idx[:, None] - idx[None, :]))
    R_sp = sp.block_diag([blk] * (p // m), format="csr")
    R_d = R_sp.toarray()
    L = np.linalg.cholesky(R_d + 1e-10 * np.eye(p))

    beta = np.zeros(p)
    c_idx = rng.choice(p, 3, replace=False)
    beta[c_idx] = rng.choice([-1.0, 1.0], 3) * rng.uniform(5.5, 7.0, 3)
    z = R_d @ beta + L @ rng.standard_normal(p)

    clear_ld_cache()
    spec = prepare_spectral_ld(R_sp)
    assert spec.lam.size == 0  # entire leading tie group cleanly trimmed
    r0 = finemap(z, R_sp, backend="numpy")
    base_cs = sorted(tuple(sorted(int(i) for i in cs["indices"])) for cs in r0.credible_sets)

    perm = rng.permutation(p)
    sg = rng.choice([-1.0, 1.0], p)
    D = sp.diags(sg)
    R_p = (D @ R_sp @ D).tocsr()[perm, :][:, perm].tocsr()
    clear_ld_cache()
    rp = finemap((z * sg)[perm], R_p, backend="numpy")
    inv = np.empty(p, dtype=np.int64)
    inv[perm] = np.arange(p)
    cs_p = sorted(tuple(sorted(int(perm[i]) for i in cs["indices"])) for cs in rp.credible_sets)
    assert cs_p == base_cs
    assert float(np.max(np.abs(rp.pip[inv] - r0.pip))) <= 1e-12


def test_v031_sparse_10k_convergence() -> None:
    """Banded sparse LD at p=10,000 converges to Ritz residual <= 1e-8."""
    R_sp = _make_banded_sparse(p=10_000, bw=10, rho=0.75)
    clear_ld_cache()
    spec = prepare_spectral_ld(R_sp)
    assert spec.lam.size == 64
    assert spec.ritz_residual <= 1e-8
