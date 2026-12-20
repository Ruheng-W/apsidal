"""Comprehensive unit, contract, invariance, and parity tests for APSIDAL."""
from __future__ import annotations

import hashlib
import inspect
import json
import math

import numpy as np
import pandas as pd
import pytest

import apsidal
from apsidal import _finemap, _native, _reference, _spectral

FORBIDDEN_KNOBS = {
    "l", "max_l", "l_max", "n_effects", "max_causal", "max_causals", "k", "max_k",
    "s", "s_init", "s_mismatch", "sigma", "sigma2", "residual_variance",
    "tau", "tau2", "tau_inf", "lambda", "lambda_", "lam", "ridge", "penalty",
    "alpha", "fdr", "p1", "p2", "p12", "p0", "p3", "p4", "priors", "prior_weights",
    "min_abs_corr", "min_purity", "purity", "z_thresh", "threshold",
    "kappa", "temp", "temperature", "prior_var", "refine", "null_weight",
}


def _ar1(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * (R + R.T)


def test_version_and_zero_tuning_knobs():
    assert apsidal.__version__ == "0.3.1"
    for fname in (
        "finemap", "finemap_batch", "finemap_multi_ancestry",
        "coloc", "coloc_batch", "coloc_multi", "link_genes",
    ):
        fn = getattr(apsidal, fname)
        assert callable(fn)
        sig = inspect.signature(fn)
        for pname, param in sig.parameters.items():
            assert param.kind not in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            )
            assert pname.lower() not in FORBIDDEN_KNOBS, f"{fname} exposes knob {pname}"


@pytest.mark.parametrize(
    "z,R",
    [
        (np.array([np.nan, 0.0]), np.eye(2)),
        (np.array([np.inf, 0.0]), np.eye(2)),
        (np.array([1.0, 2.0]), np.array([[1.0, np.nan], [np.nan, 1.0]])),
        (np.array([1.0, 2.0]), np.eye(3)),
        (np.array([1.0, 2.0]), np.ones((2, 3))),
        (np.array([]), np.zeros((0, 0))),
    ],
)
def test_invalid_inputs_raise(z, R):
    with pytest.raises(ValueError):
        apsidal.finemap(z, R)


def test_nonfinite_annotations_raise():
    R = np.eye(5)
    z = np.array([8.0, 0.0, 0.0, 0.0, 0.0])
    A = np.zeros((5, 2))
    A[0, 1] = np.nan
    with pytest.raises(ValueError):
        apsidal.finemap(z, R, annotations=A)
    with pytest.raises(ValueError):
        apsidal.finemap_batch([{"z": z, "R": R, "annotations": A}])


def test_small_extreme_and_collinear():
    r1 = apsidal.finemap(np.array([9.0]), np.array([[1.0]]), n=50_000)
    assert r1.pip.shape == (1,) and r1.pip[0] > 0.9
    json.dumps(r1.diagnostics, allow_nan=False)

    r0 = apsidal.finemap(np.array([0.0, 1e-25]), np.eye(2), n=50_000)
    assert len(r0.credible_sets) == 0 and np.all(np.isfinite(r0.pip))

    R5 = 0.5 * np.ones((5, 5)) + 0.5 * np.eye(5)
    rh = apsidal.finemap(R5[:, 0] * 180.0, R5, n=1_300_000)
    assert np.all(np.isfinite(rh.pip)) and np.all((rh.pip >= 0) & (rh.pip <= 1))

    Rc = np.eye(8)
    Rc[0, 1] = Rc[1, 0] = 1.0
    zc = np.array([12.0, 12.0, 0.1, -0.2, 0.0, 0.3, -0.1, 0.2])
    rc = apsidal.finemap(zc, Rc, n=50_000)
    assert abs(float(rc.pip[0] - rc.pip[1])) < 1e-6
    assert float(rc.pip[0] + rc.pip[1]) > 0.9


def test_no_mutation_determinism_permutation_and_sign_flip():
    rng = np.random.default_rng(123)
    p = 45
    R = _ar1(p, 0.82)
    z = 10.0 * R[:, 8] - 8.0 * R[:, 31] + np.linalg.cholesky(R) @ rng.normal(size=p)
    hz = hashlib.sha256(z.tobytes()).hexdigest()
    hR = hashlib.sha256(R.tobytes()).hexdigest()
    ra = apsidal.finemap(z, R, n=50_000)
    rb = apsidal.finemap(z, R, n=50_000)
    assert hashlib.sha256(z.tobytes()).hexdigest() == hz
    assert hashlib.sha256(R.tobytes()).hexdigest() == hR
    assert np.max(np.abs(ra.pip - rb.pip)) <= 1e-12

    perm = rng.permutation(p)
    rp = apsidal.finemap(z[perm], R[np.ix_(perm, perm)], n=50_000)
    assert np.max(np.abs(rp.pip - ra.pip[perm])) <= 1e-6
    assert len(rp.credible_sets) == len(ra.credible_sets)

    sgn = np.ones(p)
    sgn[[0, 8, 15, 31, 44]] = -1.0
    rs = apsidal.finemap(z * sgn, R * np.outer(sgn, sgn), n=50_000)
    assert np.max(np.abs(rs.pip - ra.pip)) <= 1e-6
    assert np.max(np.abs(rs.beta_mean - ra.beta_mean * sgn)) <= 1e-5


def test_degenerate_eigenspace_rank_deficient_permutation():
    """Regression test: repeated lam=0 (rank-deficient) and lam=1 (monomorphic) eigenspaces."""
    rng = np.random.default_rng(77)
    G = rng.binomial(2, 0.3, size=(25, 45)).astype(float)
    G -= G.mean(axis=0)
    sd = np.sqrt(np.maximum((G * G).sum(axis=0), 1e-12))
    R = np.eye(60)
    R[:45, :45] = (G / sd).T @ (G / sd)
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    # Last 15 SNPs are monomorphic/uncorrelated (eigenvalue 1 with multiplicity 15)
    z = 11.0 * R[:, 5] + rng.normal(size=60)
    ra = apsidal.finemap(z, R, n=50_000)
    perm = rng.permutation(60)
    rp = apsidal.finemap(z[perm], R[np.ix_(perm, perm)], n=50_000)
    assert len(ra.credible_sets) == len(rp.credible_sets)
    assert np.max(np.abs(rp.pip - ra.pip[perm])) <= 1e-5


def test_twin_reference_parity():
    rng = np.random.default_rng(7)
    cases = [
        ("ar1_clean", 40, 0.85, 0.0, 0.0),
        ("ar1_oos", 40, 0.85, 0.08, 0.0),
        ("ar1_inf", 40, 0.85, 0.02, 0.5),
        ("rankdef", 50, None, 0.05, 0.0),
        ("indef", 30, "indef", 0.1, 0.1),
    ]
    for label, p, rho, s, t2 in cases:
        if rho == "indef":
            A = rng.normal(size=(15, p))
            R = np.corrcoef(A, rowvar=False)
            R[0, 1] = R[1, 0] = 0.99
            R[1, 2] = R[2, 1] = 0.99
            R[0, 2] = R[2, 0] = -0.8
        elif rho is None:
            A = rng.normal(size=(20, p))
            R = np.corrcoef(A, rowvar=False)
        else:
            R = _ar1(p, rho)
        z = 9.0 * R[:, 5] - 6.5 * R[:, 18] + rng.normal(size=p)
        ref = _reference.reference_finemap_fixed_noise(z, R, sigma2=1.0, s=s, tau2=t2)
        spec = _spectral.prepare_spectral_ld(R)
        uz = spec.U.T @ z
        lp = np.full(p, -math.log(p))
        lo = math.log(1.0 + spec.m_eff)
        fast = _finemap._run_ibss_fit(
            spec, uz, lp, lp, 1.0, s, t2, np.ones(p, dtype=bool),
            lo, 0.5, p, max_phase2=80, lock_noise_phase1=True, lock_noise_phase2=True,
        )
        assert len(fast["alphas"]) == ref["n_components"], label
        if fast["alphas"]:
            qa = np.array([_spectral.sigmoid(lm - lo) for lm in fast["lbfs"]])[:, None]
            Af = np.stack(fast["alphas"])
            Mf = np.stack(fast["mus"])
            pip_f = 1.0 - np.prod(1.0 - qa * Af, axis=0)
            beta_f = np.sum(qa * Af * Mf, axis=0)
        else:
            pip_f = np.zeros(p)
            beta_f = np.zeros(p)
        assert np.max(np.abs(ref["pip"] - pip_f)) < 1e-11, label
        assert np.max(np.abs(ref["beta_mean"] - beta_f)) < 1e-10, label


def test_native_cpp_bit_identity_if_built():
    if not _native.native_available():
        pytest.skip("Optional C++20 accelerator not built")
    rng = np.random.default_rng(11)
    a = rng.uniform(0.1, 10.0, 200)
    z2 = rng.exponential(2.0, 200)
    lp = np.full(200, -math.log(200))
    vg = np.geomspace(1e-4, 1e3, 25)
    assert np.array_equal(_native.ser_grid(a, z2, lp, vg, 0.0, 1), _native.ser_grid(a, z2, lp, vg, 0.0, 4))

    p = 120
    m11 = rng.uniform(1.1, 20.0, p)
    m22 = rng.uniform(1.1, 20.0, p)
    s1 = rng.normal(size=p)
    s2 = rng.normal(size=p)
    lp1 = np.full(p, -math.log(p))
    A12 = rng.uniform(-0.01, 0.01, (p, p))
    idx = np.arange(p, dtype=np.int64)
    r1 = _native.coloc_h3_rows(m11, m22, s1, s2, lp1, lp1, A12, idx, idx, 5.0, 1)
    r8 = _native.coloc_h3_rows(m11, m22, s1, s2, lp1, lp1, A12, idx, idx, 5.0, 8)
    assert np.array_equal(r1, r8)
    lam = rng.uniform(0.01, 20.0, 150)
    qa = rng.exponential(1.0, 150)
    sv = np.geomspace(1e-5, 0.99, 14)
    gv = np.concatenate(([0.0], np.geomspace(1e-5, 100.0, 11)))
    s1_g, n1_g = _native.spectral_grid_gauss(lam, qa, sv, gv, 1)
    s8_g, n8_g = _native.spectral_grid_gauss(lam, qa, sv, gv, 8)
    assert np.array_equal(s1_g, s8_g) and np.array_equal(n1_g, n8_g)


def test_allele_flip_recovery_and_pure_null():
    rng = np.random.default_rng(5)
    p = 80
    R = _ar1(p, 0.88)
    L = np.linalg.cholesky(R)
    z_null = L @ rng.normal(size=p)
    rn = apsidal.finemap(z_null, R, n=50_000)
    assert len(rn.credible_sets) == 0

    z = 14.0 * R[:, 30] + L @ rng.normal(size=p)
    z[31] = -z[31]  # flip strongest LD tag (r = 0.88)
    rf = apsidal.finemap(z, R, n=50_000)
    assert any(30 in cs["indices"] for cs in rf.credible_sets)
    assert rf.flip_prob[31] > 0.5


def test_unbounded_rank_exceeds_ten_non_identity_ld():
    """Verify recovery of >10 causal variants on genuine correlated LD (not exact identity)."""
    rng = np.random.default_rng(17)
    p = 500
    R = _ar1(p, 0.8)
    L = np.linalg.cholesky(R)
    causals = list(range(15, 495, 40))  # 12 well-separated signals in correlated AR(1) LD
    z = L @ rng.normal(size=p)
    for c in causals:
        z += 10.0 * R[:, c]
    res = apsidal.finemap(z, R, n=100_000)
    assert len(res.credible_sets) >= 12
    assert all(any(c in cs["indices"] for cs in res.credible_sets) for c in causals)


def test_repeated_positive_eigenvalue_blocks_not_pooled():
    """Regression: identical 2x2 LD blocks must not pool positive eigenvalues in robust init."""
    rng = np.random.default_rng(23)
    p = 120
    R = np.zeros((p, p))
    for b in range(60):
        R[2 * b : 2 * b + 2, 2 * b : 2 * b + 2] = [[1.0, 0.6], [0.6, 1.0]]
    L = np.linalg.cholesky(R)
    causals = list(range(0, 120, 10))
    z = L @ rng.normal(size=p)
    for c in causals:
        z += 10.0 * R[:, c]
    res = apsidal.finemap(z, R, n=100_000)
    assert len(res.credible_sets) == 12


def test_multi_ancestry_annotations_and_all_false_mask():
    rng = np.random.default_rng(51)
    R = np.eye(30)
    R[0, 1] = R[1, 0] = 1.0
    z1 = np.zeros(30); z1[0] = z1[1] = 10.0
    z2 = np.zeros(30); z2[0] = z2[1] = 10.0
    with pytest.raises(ValueError):
        apsidal.finemap_multi_ancestry([z1, z2], [R, R], annotations=np.full((30, 2), np.nan))
    A = np.zeros((30, 1)); A[0, 0] = 5.0
    ra = apsidal.finemap_multi_ancestry([z1, z2], [R, R], annotations=A)
    assert ra.pip[0] > ra.pip[1] + 0.2
    rm1 = apsidal.finemap_multi_ancestry([z1], [R], masks=[np.zeros(30, bool)])
    assert rm1.pip.shape == (30,) and np.all(rm1.pip == 0.0) and len(rm1.credible_sets) == 0


def test_runtime_controls_validated_and_forwarded():
    rng = np.random.default_rng(61)
    R = _ar1(30, 0.8)
    L = np.linalg.cholesky(R)
    z1 = 10.0 * R[:, 5] + L @ rng.normal(size=30)
    z2 = 9.0 * R[:, 5] + L @ rng.normal(size=30)
    with pytest.raises(ValueError):
        apsidal.finemap(z1, R, device="invalid")
    with pytest.raises(ValueError):
        apsidal.finemap(z1, R, backend="invalid")
    with pytest.raises(ValueError):
        apsidal.finemap(z1, R, n_threads=0)
    if _native.native_available():
        calls = {"ser": 0, "h3": 0, "sg": 0}
        os_, oh_, og_ = _native.ser_grid, _native.coloc_h3_rows, _native.spectral_grid_gauss
        try:
            _native.ser_grid = lambda *a, **k: (calls.__setitem__("ser", calls["ser"] + 1) or os_(*a, **k))
            _native.coloc_h3_rows = lambda *a, **k: (calls.__setitem__("h3", calls["h3"] + 1) or oh_(*a, **k))
            _native.spectral_grid_gauss = lambda *a, **k: (calls.__setitem__("sg", calls["sg"] + 1) or og_(*a, **k))
            apsidal.finemap(z1, R, backend="numpy")
            apsidal.finemap_batch([{"z": z1, "R": R}], backend="numpy")
            apsidal.finemap_multi_ancestry([z1, z2], [R, R], backend="numpy")
            apsidal.coloc(z1, z2, R, rho_overlap=0.4, backend="numpy")
            apsidal.coloc_batch([{"z1": z1, "z2": z2, "R": R, "rho_overlap": 0.4}], backend="numpy")
            apsidal.coloc_multi([z1, z2], R, backend="numpy")
        finally:
            _native.ser_grid, _native.coloc_h3_rows, _native.spectral_grid_gauss = os_, oh_, og_
        assert calls == {"ser": 0, "h3": 0, "sg": 0}


def test_exits_validation_and_cache_key():
    R = _ar1(15, 0.5)
    z = np.zeros(15); z[2] = 9.0
    f = apsidal.finemap(z, R)
    zn = z.copy(); zn[0] = np.nan
    with pytest.raises(ValueError):
        apsidal.coloc_batch([{"z1": z, "z2": zn, "R": R, "fit1": f, "fit2": f}])
    cr1 = apsidal.coloc(np.array([8.0]), np.array([8.0]), np.array([[1.0]]), rho_overlap=0.5)
    json.dumps(cr1.diagnostics, allow_nan=False)
    assert math.isfinite(cr1.diagnostics["lbf_h3"])
    assert apsidal.finemap_batch([{"z": z, "R": R, "annotations": np.zeros((15, 0))}])["annotation_weights"] == []
    for bad in [
        lambda: apsidal.finemap(z, R, n=float("nan")),
        lambda: apsidal.finemap(z * 1e160, R),
        lambda: apsidal.coloc(z, z, R, rho_overlap=float("nan")),
        lambda: apsidal.finemap(z, np.triu(R)),
        lambda: apsidal.finemap(z, 3.0 * R),
        lambda: apsidal.finemap_batch([{"z": z}]),
        lambda: apsidal.coloc_multi([z, z], R, n_list=[1000]),
        lambda: apsidal.link_genes(f, np.array([np.nan] + [1.0] * 14), pd.DataFrame({"gene_id": ["G1"], "gene_name": ["G1"], "tss": [1.0]})),
        lambda: apsidal.link_genes(f, np.arange(15, dtype=float), pd.DataFrame({"gene_id": ["G1"], "gene_name": ["G1"], "tss": [np.nan]})),
        lambda: apsidal.link_genes(f, np.arange(15, dtype=float), pd.DataFrame({"gene_id": ["G1"], "gene_name": ["G1"], "tss": [1.0]}), is_coding=np.zeros(3, bool)),
    ]:
        with pytest.raises(ValueError):
            bad()
    _spectral.clear_ld_cache()
    _spectral.prepare_spectral_ld(R, device="cpu")
    _spectral.prepare_spectral_ld(R, device="cuda")
    assert len(_spectral._EIGH_CACHE) == 2
    assert _spectral._EIGH_CACHE_BYTES <= _spectral._EIGH_CACHE_MAX_BYTES


def test_coloc_symmetry_overlap_and_eb_batch():
    rng = np.random.default_rng(29)
    p = 60
    R = _ar1(p, 0.8)
    L = np.linalg.cholesky(R)
    e1 = rng.normal(size=p)
    e2 = 0.5 * e1 + math.sqrt(0.75) * rng.normal(size=p)
    z1 = 12.0 * R[:, 15] + L @ e1
    z2_h4 = 11.0 * R[:, 15] + L @ e2
    z2_h3 = 11.0 * R[:, 40] + L @ e2
    c_h4 = apsidal.coloc(z1, z2_h4, R, n1=50_000, n2=50_000)
    c_h4_sw = apsidal.coloc(z2_h4, z1, R, n1=50_000, n2=50_000)
    c_h3 = apsidal.coloc(z1, z2_h3, R, n1=50_000, n2=50_000)
    assert c_h4.pp_h4 > 0.9
    assert c_h3.pp_h3 > 0.9
    assert abs(c_h4.pp_h4 - c_h4_sw.pp_h4) < 1e-2
    assert abs(sum([c_h4.pp_h0, c_h4.pp_h1, c_h4.pp_h2, c_h4.pp_h3, c_h4.pp_h4]) - 1.0) < 1e-6

    pairs_h4 = [{"z1": 12.0 * R[:, 10 + i] + L @ rng.normal(size=p), "z2": 12.0 * R[:, 10 + i] + L @ rng.normal(size=p), "R": R} for i in range(10)]
    pairs_h0 = [{"z1": L @ rng.normal(size=p), "z2": L @ rng.normal(size=p), "R": R} for _ in range(10)]
    b4 = apsidal.coloc_batch(pairs_h4)
    b0 = apsidal.coloc_batch(pairs_h0)
    assert b4["learned_priors"]["p4"] > b0["learned_priors"]["p4"] + 0.5


def test_functional_null_collapses_and_link_genes_adapters():
    rng = np.random.default_rng(41)
    p = 50
    R = _ar1(p, 0.85)
    L = np.linalg.cholesky(R)
    loci = [{"z": 12.0 * R[:, 10 + (i % 30)] + L @ rng.normal(size=p), "R": R, "annotations": rng.normal(size=(p, 4))} for i in range(8)]
    bu = apsidal.finemap_batch([{"z": x["z"], "R": x["R"]} for x in loci])
    bn = apsidal.finemap_batch(loci)
    pu = np.concatenate([r.pip for r in bu["results"]])
    pn = np.concatenate([r.pip for r in bn["results"]])
    assert float(np.corrcoef(pu, pn)[0, 1]) > 0.99
    assert float(np.max(np.abs(bn["annotation_weights"]))) < 0.2

    pos = np.arange(100_000, 100_000 + p * 1000, 1000, dtype=np.int64)
    genes = pd.DataFrame({"gene_id": ["ENSG1", "ENSG2"], "gene_name": ["SORT1", "OTHER"], "tss": [110_000, 145_000], "start": [109_000, 144_000], "end": [115_000, 149_000]})
    intaglio = pd.DataFrame({"chrom": ["chr1"], "start": [109_500], "end": [110_500], "gene_name": ["SORT1"], "p_link": [0.95]})

    class MockGRN:
        tf_names = ["CEBPA"]
        gene_names = ["SORT1", "OTHER"]
        weights = np.array([[0.9, 0.05]])

    class MockIso:
        table = pd.DataFrame({"gene": ["SORT1", "OTHER"], "log2fc": [1.2, 0.0], "log2fc_shrunk": [1.0, 0.0], "pval": [1e-6, 0.8], "padj": [1e-5, 0.9], "lfsr": [1e-5, 0.5]})

    out = apsidal.link_genes(
        bu["results"][0], pos, genes, chrom=1,
        eqtl_coloc=[{"gene_id": "ENSG1", "tissue": "liver", "pp_h4": 0.95, "snp_pp_h4": bu["results"][0].pip}],
        intaglio_links=intaglio, nomos_grn=MockGRN(), isocline_de=MockIso(),
    )
    assert out["gene_scores"][0]["gene_name"] in ("SORT1", "OTHER")
    top = max(out["gene_scores"], key=lambda x: x["posterior"])
    assert top["gene_name"] == "SORT1"
    assert sum(g["posterior"] for g in out["gene_scores"]) <= 1.0 + 1e-6


def test_cache_retains_single_oversized_entry(monkeypatch):
    """Regression: a single locus larger than _EIGH_CACHE_MAX_BYTES stays cached for reuse."""
    _spectral.clear_ld_cache()
    monkeypatch.setattr(_spectral, "_EIGH_CACHE_MAX_BYTES", 1024)
    R1 = _ar1(20, 0.5)
    R2 = _ar1(20, 0.7)
    calls = {"n": 0}
    orig_eigh = _spectral.eigh

    def spy_eigh(*args, **kwargs):
        calls["n"] += 1
        return orig_eigh(*args, **kwargs)

    monkeypatch.setattr(_spectral, "eigh", spy_eigh)
    _spectral.prepare_spectral_ld(R1, device="cpu")
    _spectral.prepare_spectral_ld(R1, device="cpu")
    assert calls["n"] == 1
    assert len(_spectral._EIGH_CACHE) == 1
    _spectral.prepare_spectral_ld(R2, device="cpu")
    assert calls["n"] == 2
    assert len(_spectral._EIGH_CACHE) == 2
    _spectral.prepare_spectral_ld(R1, device="cpu")
    assert calls["n"] == 2  # still cached for two-LD coloc(R1, R2)!
    R3 = _ar1(20, 0.3)
    _spectral.prepare_spectral_ld(R3, device="cpu")
    assert calls["n"] == 3
    assert len(_spectral._EIGH_CACHE) == 2  # oldest (R2) evicted
    _spectral.clear_ld_cache()


def test_mixed_matched_ld_recovers_isolated_causal():
    """On matched LD (s=0), a genuine causal variant on an isolated SNP is still recovered."""
    rng = np.random.default_rng(101)
    R = np.eye(50)
    R[:40, :40] = _ar1(40, 0.8)
    L = np.linalg.cholesky(R)
    z = 11.0 * R[:, 10] + 10.0 * R[:, 45] + L @ rng.normal(size=50)
    res = apsidal.finemap(z, R, n=100_000)
    assert any(10 in cs["indices"] for cs in res.credible_sets)
    assert any(45 in cs["indices"] for cs in res.credible_sets)


def test_standalone_coloc_three_vs_three_distinct():
    """Standalone coloc controls multiplicity across 3x3 = 9 distinct-causal component pairs."""
    rng = np.random.default_rng(77)
    p = 200
    R = _ar1(p, 0.85)
    L = np.linalg.cholesky(R)
    fp = 0
    for _ in range(10):
        z1 = L @ rng.normal(size=p)
        z2 = L @ rng.normal(size=p)
        for c in (20, 90, 160):
            z1 += 10.0 * R[:, c]
        for c in (25, 95, 165):
            z2 += 10.0 * R[:, c]
        if apsidal.coloc(z1, z2, R).pp_h4 > 0.5:
            fp += 1
    assert fp == 0


def test_isolated_variance_continuous_at_s_zero():
    """Regression: no cliff at s -> 0+ when sigma2 > 1 or tau2 > 0, and twin ref matches default."""
    rng = np.random.default_rng(109)
    R = np.eye(60)
    R[:50, :50] = _ar1(50, 0.8)
    L = np.linalg.cholesky(R)
    z = 11.0 * R[:, 10] + 10.0 * R[:, 55] + L @ rng.normal(size=60)
    spec = _spectral.prepare_spectral_ld(R)
    lp = np.full(60, -np.log(60))
    lo = float(np.log(1.0 + spec.m_eff))
    r0 = _finemap._run_ibss_fit(spec, spec.U.T @ z, lp, lp, 1.5, 0.0, 0.5, np.ones(60, bool), lo, 0.5, 60, lock_noise_phase1=True, lock_noise_phase2=True)
    re = _finemap._run_ibss_fit(spec, spec.U.T @ z, lp, lp, 1.5, 1e-12, 0.5, np.ones(60, bool), lo, 0.5, 60, lock_noise_phase1=True, lock_noise_phase2=True)
    assert abs(max(r0["lbfs"]) - max(re["lbfs"])) < 1e-6
    ref = _reference.reference_finemap_fixed_noise(z, R, 1.0, 0.05, 0.0)
    rf = _finemap._run_ibss_fit(spec, spec.U.T @ z, lp, lp, 1.0, 0.05, 0.0, np.ones(60, bool), lo, 0.5, 60, max_phase2=80, lock_noise_phase1=True, lock_noise_phase2=True)
    qa = np.array([_spectral.sigmoid(lm - lo) for lm in rf["lbfs"]])[:, None]
    pf = 1.0 - np.prod(1.0 - qa * np.stack(rf["alphas"]), axis=0)
    assert float(np.max(np.abs(ref["pip"] - pf))) < 1e-11


def test_coloc_multi_schema_and_rho_continuity_and_scale_invariance():
    rng = np.random.default_rng(202)
    p = 80
    R = _ar1(p, 0.85)
    L = np.linalg.cholesky(R)
    # 1. coloc_multi omits pure-null singletons and returns JSON-serializable schema
    za = 10.0 * R[:, 10] + L @ rng.normal(size=p)
    zb = 10.0 * R[:, 10] + L @ rng.normal(size=p)
    zn = L @ rng.normal(size=p)
    cm = apsidal.coloc_multi([za, zb, zn], R, trait_names=["A", "B", "Null"])
    assert len(cm["clusters"]) == 1
    assert cm["clusters"][0]["trait_indices"] == [0, 1]
    assert "top_snp" in cm["clusters"][0] and "snp_pp" in cm["clusters"][0] and "mean_pairwise_pp_h4" in cm["clusters"][0]
    assert isinstance(cm["pairwise_pp_h4"], list) and isinstance(cm["rho_matrix"], list)
    assert cm["diagnostics"]["n_variants"] == p
    json.dumps(cm, allow_nan=False)
    # 2. coloc(R2, rho_overlap=0.5) raises ValueError
    with pytest.raises(ValueError):
        apsidal.coloc(za, zb, R, R2=R, rho_overlap=0.5)
    # 3. Continuous across |rho| = 1e-3 on multi-signal pair
    z1 = 10.0 * R[:, 20] + 10.0 * R[:, 23] + L @ rng.normal(size=p)
    z2 = 10.0 * R[:, 20] + 10.0 * R[:, 24] + L @ rng.normal(size=p)
    c_lo = apsidal.coloc(z1, z2, R, rho_overlap=0.0009)
    c_hi = apsidal.coloc(z1, z2, R, rho_overlap=0.0011)
    assert abs(c_hi.diagnostics["lbf_h4"] - c_lo.diagnostics["lbf_h4"]) < 1.0
    # 4. Scale-invariant rho_overlap under global inflation c=1.6
    e1 = L @ rng.normal(size=p)
    e2 = 0.5 * e1 + math.sqrt(0.75) * (L @ rng.normal(size=p))
    r_1 = apsidal.coloc(e1, e2, R).rho_overlap
    r_2 = apsidal.coloc(1.6 * e1, 1.6 * e2, R).rho_overlap
    assert abs(r_1 - r_2) < 0.08
    # 5. Exact joint allele-recoding invariance of rho_overlap
    sgn = rng.choice([-1.0, 1.0], size=p)
    r_flip = apsidal.coloc(sgn * e1, sgn * e2, R * np.outer(sgn, sgn)).rho_overlap
    assert abs(r_1 - r_flip) < 1e-10


def test_rho_overlap_finite_ref_null():
    """Regression: pure null overlap=0.5 with finite n_ref=500 reference is not collapsed to 0."""
    rng = np.random.default_rng(303)
    p = 200
    R0 = _ar1(p, 0.7)
    L0 = np.linalg.cholesky(R0)
    vals = []
    for _ in range(8):
        R = np.corrcoef(rng.normal(size=(500, p)) @ L0.T, rowvar=False)
        e1 = L0 @ rng.normal(size=p)
        e2 = 0.5 * e1 + math.sqrt(0.75) * (L0 @ rng.normal(size=p))
        vals.append(apsidal.coloc(e1, e2, R).rho_overlap)
    assert float(np.mean(vals)) > 0.35


def test_rho_overlap_empty_fit_strong_oos_attenuated():
    """Regression: when both fits return L=0 on a strong OOS shared signal, rho_overlap stays low."""
    from dataclasses import replace

    rng = np.random.default_rng(7)
    p = 200
    R_ar = _ar1(p, 0.90)
    R_dr = _ar1(p, 0.40)
    L_ar = np.linalg.cholesky(R_ar)
    L_dr = np.linalg.cholesky(R_dr)
    G = rng.normal(size=(80, p)) @ L_dr.T
    Rr = np.corrcoef(G, rowvar=False)
    Rr = 0.5 * (Rr + Rr.T)
    np.fill_diagonal(Rr, 1.0)
    z1 = 22.0 * R_ar[:, 100] + L_ar @ rng.normal(size=p)
    z2 = 18.0 * R_ar[:, 100] + L_ar @ rng.normal(size=p)
    f0_1 = replace(apsidal.finemap(np.zeros(p), Rr), sigma2=12.0, s_mismatch=0.25)
    f0_2 = replace(apsidal.finemap(np.zeros(p), Rr), sigma2=10.0, s_mismatch=0.25)
    cr = apsidal.coloc(z1, z2, Rr, fit1=f0_1, fit2=f0_2)
    assert abs(cr.rho_overlap) < 0.25
    # Verify exact allele-recoding invariance on the empty-fit probe path
    sgn = rng.choice([-1.0, 1.0], size=p)
    cr_f = apsidal.coloc(sgn * z1, sgn * z2, Rr * np.outer(sgn, sgn), fit1=f0_1, fit2=f0_2)
    assert abs(cr.rho_overlap - cr_f.rho_overlap) < 1e-12
    # Pure null with same empty fits still preserves true overlap=0.5
    e1 = L_dr @ rng.normal(size=p)
    e2 = 0.5 * e1 + math.sqrt(0.75) * (L_dr @ rng.normal(size=p))
    fn1 = replace(f0_1, sigma2=1.0, s_mismatch=0.05)
    fn2 = replace(f0_2, sigma2=1.0, s_mismatch=0.05)
    assert apsidal.coloc(e1, e2, Rr, fit1=fn1, fit2=fn2).rho_overlap > 0.30


def test_coloc_unconditional_bma_clean_and_zero_prior_probe():
    """Verify _clean_for_coloc invokes _clean_z_bayesian unconditionally for p > 1 and
    the residual overlap probe is not blinded by zero prior weight on the peak."""
    from dataclasses import replace
    from apsidal import _coloc

    rng = np.random.default_rng(19)
    p = 80
    R = _ar1(p, 0.85)
    z = 12.0 * R[:, 20] + np.linalg.cholesky(R) @ rng.normal(size=p)
    assert apsidal.coloc(np.zeros(p), np.zeros(p), R).rho_overlap == 0.0

    # Spy on _clean_z_bayesian with flip_prob=0.02 (< old 0.05 gate): fails on pre-change code
    calls = {"n": 0}
    orig = _coloc._clean_z_bayesian
    def spy(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)
    _coloc._clean_z_bayesian = spy
    try:
        f = apsidal.finemap(z, R)
        fp_tiny = np.zeros(p)
        fp_tiny[0] = 0.02
        f_tiny = replace(f, flip_prob=fp_tiny, outlier_prob=np.zeros(p))
        cr = apsidal.coloc(z, z, R, fit1=f_tiny, fit2=f_tiny, backend="numpy")
        assert calls["n"] == 2
        assert math.isfinite(cr.pp_h4) and cr.pp_h4 > 0.9
    finally:
        _coloc._clean_z_bayesian = orig

    # Zero prior weight on the peak must give the exact same rho_overlap as uniform prior (uniform probe)
    z_hi = 22.0 * R[:, 20] + np.linalg.cholesky(R) @ rng.normal(size=p)
    pw = np.ones(p, dtype=np.float64)
    pw[15:26] = 0.0
    pw /= np.sum(pw)
    f0_u = replace(apsidal.finemap(np.zeros(p), R), sigma2=10.0, s_mismatch=0.25)
    f0_z = replace(f0_u, prior_weights=pw)
    cr_u = apsidal.coloc(z_hi, z_hi, R, fit1=f0_u, fit2=f0_u)
    cr_z = apsidal.coloc(z_hi, z_hi, R, fit1=f0_z, fit2=f0_z)
    assert abs(cr_z.rho_overlap - cr_u.rho_overlap) < 1e-12
    assert abs(cr_z.rho_overlap) < 0.25


def test_coloc_uncapped_above_eight_components():
    """Regression (M2): coloc detects a shared causal variant even when it is the 12th weakest signal."""
    rng = np.random.default_rng(314)
    p = 600
    R = _ar1(p, 0.70)
    L = np.linalg.cholesky(R)
    locs = list(range(20, 580, 46))[:12]
    z1 = L @ rng.normal(size=p)
    for idx, c in enumerate(locs):
        amp = 16.0 - 0.6 * idx  # 12th signal is weakest (~9.4)
        z1 += amp * R[:, c]
    z2 = 12.0 * R[:, locs[11]] + L @ rng.normal(size=p)
    cr = apsidal.coloc(z1, z2, R)
    assert cr.pp_h4 > 0.9


def test_coloc_inflated_overlap_null_no_collapse():
    """Regression (B1): robust median residual scale prevents inflated overlapped null collapse."""
    rng = np.random.default_rng(808)
    p = 200
    R = _ar1(p, 0.80)
    L = np.linalg.cholesky(R)
    rhos = []
    for _ in range(15):
        e1 = 2.0 * (L @ rng.normal(size=p))
        e2 = 0.5 * e1 + math.sqrt(0.75) * 2.0 * (L @ rng.normal(size=p))
        rhos.append(apsidal.coloc(e1, e2, R).rho_overlap)
    assert float(np.mean(rhos)) > 0.35


def test_v030_isolated_twin_parity_and_recall():
    """Twin reference matches v0.2.2 isolated-variant variance; isolated causals beside null coupled blocks stay recovered."""
    import math
    from apsidal import _finemap, _reference, _spectral

    rng = np.random.default_rng(123)
    p = 40
    R = np.eye(p)
    R[:32, :32] = 0.75 ** np.abs(np.arange(32)[:, None] - np.arange(32)[None, :])
    z = rng.normal(size=p)
    z[10] += 10.0
    z[35] += 22.0
    ref = _reference.reference_finemap_fixed_noise(z, R, sigma2=1.2, s=0.05, tau2=0.1)
    spec = _spectral.prepare_spectral_ld(R)
    lp = np.full(p, -math.log(p))
    lo = math.log(1.0 + spec.m_eff)
    fast = _finemap._run_ibss_fit(
        spec, spec.U.T @ z, lp, lp, 1.2, 0.05, 0.1, np.ones(p, dtype=bool),
        lo, 0.5, p, max_phase2=80, lock_noise_phase1=True, lock_noise_phase2=True,
    )
    qa = np.array([_spectral.sigmoid(lm - lo) for lm in fast["lbfs"]])[:, None]
    pip_f = 1.0 - np.prod(1.0 - qa * np.stack(fast["alphas"]), axis=0)
    assert float(np.max(np.abs(ref["pip"] - pip_f))) < 1e-11

    p_cpl = 600
    Rt = 0.8 ** np.abs(np.arange(p_cpl)[:, None] - np.arange(p_cpl)[None, :])
    Lt = np.linalg.cholesky(Rt)
    hits = 0
    for sd in range(10):
        rng2 = np.random.default_rng(500 + sd)
        X = rng2.normal(size=(500, p_cpl)) @ Lt.T
        X = (X - X.mean(0)) / X.std(0)
        Rr = np.eye(p_cpl + 5)
        Rr[:p_cpl, :p_cpl] = (X.T @ X) / 500.0
        np.fill_diagonal(Rr, 1.0)
        zn = np.concatenate([Lt @ rng2.normal(size=p_cpl), rng2.normal(size=5)])
        zn[p_cpl] = 6.5
        if any(cs["indices"] == [p_cpl] for cs in apsidal.finemap(zn, Rr).credible_sets):
            hits += 1
    assert hits >= 7

    # Note: hidden-tag suppression on isolated variants is deferred to v0.4.0 (v0.2.2 behavior preserved).


def test_v030_masked_cross_ld_disjoint_twins_and_onesided_nan():
    """Masked cross-LD recovers masked causals, preserves disjoint-twin CSs, and keeps the finite side of one-sided NaNs."""
    rng = np.random.default_rng(77)
    p = 60
    R = 0.80 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    L = np.linalg.cholesky(R)
    z1 = 12.0 * R[:, 25] + L @ rng.normal(size=p)
    z2 = 10.0 * R[:, 25] + L @ rng.normal(size=p)
    m1 = np.ones(p, dtype=bool); m2 = np.ones(p, dtype=bool); m2[25] = False
    r_ma = apsidal.finemap_multi_ancestry([z1, z2], [R, R], masks=[m1, m2])
    assert any(25 in cs["indices"] for cs in r_ma.credible_sets)

    Rt = np.eye(40); Rt[10, 11] = Rt[11, 10] = 0.99
    za = np.zeros(40); za[10] = 10.0
    zb = np.zeros(40); zb[11] = 10.0
    ma = np.ones(40, dtype=bool); ma[11] = False
    mb = np.ones(40, dtype=bool); mb[10] = False
    rt = apsidal.finemap_multi_ancestry([za, zb], [Rt, Rt], masks=[ma, mb])
    assert len(rt.credible_sets) >= 1 and {10, 11}.issubset(set(rt.credible_sets[0]["indices"]))

    R_nan = R.copy(); R_nan[25, 24] = np.nan
    r_nan = apsidal.finemap_multi_ancestry([z1, z2], [R, R_nan], masks=[m1, m2])
    assert abs(float(r_nan.mu[0, 25]) - float(r_ma.mu[0, 25])) < 1e-10


def test_v030_coloc_indefinite_rankdef_and_both_orders_null():
    """coloc stays finite with 0 warnings and bounded probe steps on indefinite/rank-deficient LD, and swaps symmetrically."""
    import math, warnings
    from apsidal import _coloc

    orig_ser = _coloc._ser_step
    steps = {"n": 0}
    def counted_ser(*args, **kwargs):
        steps["n"] += 1
        return orig_ser(*args, **kwargs)

    rng = np.random.default_rng(0)
    R_ind = np.eye(1000)
    R_ind[0, 1] = R_ind[1, 0] = 0.9
    R_ind[0, 2] = R_ind[2, 0] = 0.9
    R_ind[1, 2] = R_ind[2, 1] = -0.9
    z1 = rng.normal(size=1000); z1[:3] = [15.0, -14.0, 13.0]
    z2 = 0.5 * z1 + math.sqrt(0.75) * rng.normal(size=1000); z2[:3] = [15.0, -14.0, 13.0]
    _coloc._ser_step = counted_ser
    try:
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always", RuntimeWarning)
            cr = apsidal.coloc(z1, z2, R_ind)
        assert not [w for w in ws if issubclass(w.category, RuntimeWarning)]
        assert steps["n"] <= 20
        assert math.isfinite(cr.rho_overlap) and -1.0 < cr.rho_overlap < 1.0 and math.isfinite(cr.pp_h4)

        R_rd = np.eye(200); R_rd[0, 1] = R_rd[1, 0] = 1.0
        z1r = rng.normal(size=200); z1r[:2] = [10.1, -10.0]
        z2r = rng.normal(size=200); z2r[:2] = [10.1, -10.0]
        steps["n"] = 0
        with warnings.catch_warnings(record=True) as ws2:
            warnings.simplefilter("always", RuntimeWarning)
            cr2 = apsidal.coloc(z1r, z2r, R_rd)
        assert not [w for w in ws2 if issubclass(w.category, RuntimeWarning)]
        assert steps["n"] <= 20
        assert math.isfinite(cr2.rho_overlap) and math.isfinite(cr2.pp_h4)

        # Note: multi-step PSD-projected coloc probe + sampling-noise weighting deferred to v0.4.0.
    finally:
        _coloc._ser_step = orig_ser

    Ra = 0.7 ** np.abs(np.arange(80)[:, None] - np.arange(80)[None, :])
    Rb = 0.85 ** np.abs(np.arange(80)[:, None] - np.arange(80)[None, :])
    za = np.linalg.cholesky(Ra) @ rng.normal(size=80)
    zb = np.linalg.cholesky(Rb) @ rng.normal(size=80)
    c_ab = apsidal.coloc(za, zb, Ra, R2=Rb)
    c_ba = apsidal.coloc(zb, za, Rb, R2=Ra)
    assert abs(c_ab.pp_h4 - c_ba.pp_h4) < 1e-12 and abs(c_ab.pp_h0 - c_ba.pp_h0) < 1e-12
    assert abs(c_ab.pp_h1 - c_ba.pp_h2) < 1e-12 and abs(c_ab.pp_h2 - c_ba.pp_h1) < 1e-12
    assert abs(c_ab.pp_h3 - c_ba.pp_h3) < 1e-12
    assert c_ab.pp_h4 < 0.05


def test_v030_nullspace_rotation_and_permutation_invariance():
    """_gauss_mle_ll is rotation-invariant on (0, tol_null], and all entrypoints are invariant to variant permutation."""
    import pandas as pd
    from apsidal import _finemap

    lam = np.array([0.0, 0.05, 2.0])
    q = np.array([1.0, 9.0, 4.0])
    q_rot = np.array([5.0, 5.0, 4.0])
    act = np.array([True, True, True])
    ll1 = _finemap._gauss_mle_ll(lam, q, act, lam_min_raw=-0.1)[0]
    ll2 = _finemap._gauss_mle_ll(lam, q_rot, act, lam_min_raw=-0.1)[0]
    assert abs(ll1 - ll2) < 1e-12

    rng = np.random.default_rng(77)
    p = 60
    R = 0.80 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    L = np.linalg.cholesky(R)
    z1 = 12.0 * R[:, 25] + L @ rng.normal(size=p)
    z2 = 10.0 * R[:, 25] + L @ rng.normal(size=p)
    m1 = np.ones(p, dtype=bool); m2 = np.ones(p, dtype=bool); m2[25] = False
    perm = rng.permutation(p); inv = np.argsort(perm)
    r_fm = apsidal.finemap(z1, R)
    r_fm_p = apsidal.finemap(z1[perm], R[np.ix_(perm, perm)])
    assert float(np.max(np.abs(r_fm.pip - r_fm_p.pip[inv]))) < 1e-8
    r_ma = apsidal.finemap_multi_ancestry([z1, z2], [R, R], masks=[m1, m2])
    r_ma_p = apsidal.finemap_multi_ancestry(
        [z1[perm], z2[perm]], [R[np.ix_(perm, perm)], R[np.ix_(perm, perm)]], masks=[m1[perm], m2[perm]]
    )
    assert float(np.max(np.abs(r_ma.pip - r_ma_p.pip[inv]))) < 1e-8
    cr = apsidal.coloc(z1, z2, R)
    cr_p = apsidal.coloc(z1[perm], z2[perm], R[np.ix_(perm, perm)])
    assert abs(cr.pp_h4 - cr_p.pp_h4) < 1e-8 and abs(cr.rho_overlap - cr_p.rho_overlap) < 1e-8
    pos = np.arange(10_000, 10_000 + p * 1000, 1000, dtype=np.float64)
    genes = pd.DataFrame({
        "gene_id": ["G1", "G2"], "gene_name": ["G1", "G2"],
        "tss": [35_000.0, 55_000.0], "start": [34_000.0, 54_000.0], "end": [38_000.0, 58_000.0],
    })
    lg = {g["gene_id"]: g["posterior"] for g in apsidal.link_genes(r_fm, pos, genes)["gene_scores"]}
    lg_p = {g["gene_id"]: g["posterior"] for g in apsidal.link_genes(r_fm_p, pos[perm], genes)["gene_scores"]}
    assert max(abs(lg[k] - lg_p[k]) for k in lg) < 1e-8


def test_v031_sparse_rank_weighted_median_continuity():
    """Exact weighted median across kept + pooled tail avoids the n_pos == n_imp_pos_act cliff."""
    import scipy.sparse as sp
    from apsidal import _spectral

    p = 300
    offs = list(range(-8, 9))
    R = sp.diags([np.full(p - abs(k), 0.75 ** abs(k)) for k in offs], offs, shape=(p, p), format="csr")
    Rd = R.toarray()
    ev, eu = np.linalg.eigh(Rd)
    L = (eu * np.sqrt(np.maximum(ev, 0.0))) @ eu.T
    rng = np.random.default_rng(4242)
    beta = np.zeros(p)
    beta[[80, 210]] = [7.5, -7.5]
    z = Rd @ beta + np.sqrt(1.6) * (L @ rng.standard_normal(p))
    _spectral.clear_ld_cache()
    r150 = apsidal.finemap(z, apsidal.prepare_spectral_ld(R, max_rank=150), backend="numpy")
    _spectral.clear_ld_cache()
    r151 = apsidal.finemap(z, apsidal.prepare_spectral_ld(R, max_rank=151), backend="numpy")
    assert abs(r151.sigma2 - r150.sigma2) < 0.05, f"rank 150->151 jump: {r150.sigma2} vs {r151.sigma2}"
    assert "sparse_ritz_residual" in r150.diagnostics
    rd = apsidal.finemap(z, Rd, backend="numpy")
    assert "sparse_ritz_residual" not in rd.diagnostics



def test_v031_sparse_tied_eigenvalue_pooling():
    """Tied positive-eigenvalue pooling makes robust_sigma scale invariant to basis rotation in tied pairs."""
    from apsidal import _finemap

    lam = np.array([0.8, 0.8, 1.5, 1.5, 2.5, 2.5, 4.0, 4.0, 6.0, 6.0], dtype=np.float64)
    q_a = np.array([1.2, 0.2, 3.0, 0.1, 0.5, 4.5, 2.2, 0.4, 1.0, 5.0], dtype=np.float64)
    # Orthogonal 45-degree rotation inside every tied pair redistributes energy without changing pair means
    q_b = np.repeat(0.5 * (q_a[0::2] + q_a[1::2]), 2)
    iso = np.zeros(lam.shape[0], dtype=bool)
    sa = _finemap._estimate_noise_params(lam, q_a, allow_tau=False, robust_sigma=True, is_isolated=iso, n_null_implicit=2, q_null_implicit=0.4, lam_tail=0.2)
    sb = _finemap._estimate_noise_params(lam, q_b, allow_tau=False, robust_sigma=True, is_isolated=iso, n_null_implicit=2, q_null_implicit=0.4, lam_tail=0.2)
    assert abs(sa[0] - sb[0]) < 1e-12, f"tied-group robust_sigma not rotation-invariant: {sa[0]} vs {sb[0]}"


def test_v031_sparse_tied_group_chi2_median_above_08p():
    """Pooled tied eigen-groups at max_rank > 0.8*p scale by exact chi2_m / m median, matching dense."""
    import scipy.sparse as sp
    from apsidal import _finemap, _spectral

    s2_599, s2_dense = [], []
    for sd in range(6):
        rng = np.random.default_rng(7000 + sd)
        blks = []
        for _ in range(15):
            rho = float(rng.uniform(0.65, 0.92))
            b = sp.csr_matrix(rho ** np.abs(np.arange(20)[:, None] - np.arange(20)[None, :]))
            blks.extend([b, b.copy()])
        R = sp.block_diag(blks, format="csr")
        Rd = R.toarray()
        p = 600
        L = np.linalg.cholesky(Rd + 1e-10 * np.eye(p))
        z = np.sqrt(1.5) * (L @ rng.standard_normal(p))
        _spectral.clear_ld_cache()
        sp_s = apsidal.prepare_spectral_ld(R, max_rank=599)
        sp_d = apsidal.prepare_spectral_ld(Rd)
        uz_s = sp_s.U.T @ z
        qn_s = sp_s.tail_energy_from_z(z, uz_s)
        rs = _finemap._estimate_noise_params(sp_s.lam, uz_s * uz_s, allow_tau=False, robust_sigma=True, is_isolated=sp_s.is_isolated, lam_min_raw=sp_s.lam_min_raw, n_null_implicit=sp_s.n_null_implicit, q_null_implicit=qn_s, lam_tail=sp_s.lam_tail)
        uz_d = sp_d.U.T @ z
        rd = _finemap._estimate_noise_params(sp_d.lam, uz_d * uz_d, allow_tau=False, robust_sigma=True, is_isolated=sp_d.is_isolated, lam_min_raw=sp_d.lam_min_raw)
        s2_599.append(rs[0])
        s2_dense.append(rd[0])
    assert abs(float(np.mean(s2_599)) - float(np.mean(s2_dense))) < 0.15, (
        f"tied-group robust scale drift: rank599={np.mean(s2_599):.3f} vs dense={np.mean(s2_dense):.3f}"
    )
