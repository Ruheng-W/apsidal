# APSIDAL

**Zero-tuning-knob statistical fine-mapping, empirical-Bayes multi-trait colocalization, and variant-to-gene linking built for mismatched LD.**

APSIDAL replaces brittle out-of-sample fine-mapping and fixed-prior colocalization pipelines with a single continuous spectral-Bayesian engine. It runs on CPU via NumPy, SciPy, and an optional portable C++20 accelerator, with optional PyTorch CUDA eigendecomposition for large loci.

![APSIDAL fine-mapping robustness, null calibration, and scaling](figures/fig1_finemap_robustness.png)

## Why APSIDAL

Out-of-sample LD references, allele flips, and polygenic backgrounds routinely cause summary-statistic fine-mappers to emit spurious credible sets. Fixed-cap solvers also miss dense multi-signal loci, and fixed-prior colocalization shifts posteriors whenever a guessed prior changes.

- **Three-component spectral LD-mismatch model:** Fits a continuous spectral noise covariance combining in-sample LD, isotropic mismatch, and an infinitesimal polygenic term without capping causal signals.
- **Pooled-nullspace allele-flip and outlier repair:** Model-averages sequential leave-one-out flip and outlier corrections using exact-Jacobian Bayes factors with rotation-invariant nullspace pooling.
- **Masked-variant multi-ancestry cross-LD projection:** Projects variants masked in one ancestry onto its active eigenbasis via exact PSD-bounded cross-LD instead of zeroing their likelihood, improving masked-causal recall on imbalanced cohorts.
- **Conditional-marginal empirical-Bayes colocalization and V2G linking:** Uses conditional residuals without inverting mismatched LD, single-step residual-probe overlap estimation (unchanged from v0.2.2), EM prior learning, and length-normalized V2G linking with optional INTAGLIO, nomos, and Isocline inputs.

## Installation

```bash
pip install apsidal
```

Optional extras install PyTorch CUDA support, plotting dependencies, or the test toolchain. To install from source using the exact NumPy backend without compiling the C++20 accelerator, set `APSIDAL_PURE_PYTHON=1`.

```bash
pip install ".[cuda]"
pip install ".[dev]"
```

## Quick Start

```python
import apsidal

# Single-locus fine-mapping (zero statistical tuning knobs)
res = apsidal.finemap(z, R, n=120_000)
print(res.pip.shape, len(res.credible_sets), res.s_mismatch)

# Multi-ancestry fine-mapping with optional ancestry-specific variant masks
# (masked rows/columns of R are read and clipped to [-1, 1]; use symmetric entries or NaN)
joint = apsidal.finemap_multi_ancestry([z_eur, z_eas, z_afr], [R_eur, R_eas, R_afr])

# Batch colocalization with empirical-Bayes prior estimation and overlap adjustment
batch = apsidal.coloc_batch([{"z1": z_gwas, "z2": z_eqtl, "R": R, "n1": n1, "n2": n2}])
print(batch["learned_priors"])

# Batch fine-mapping with empirical-Bayes functional annotations
ann = apsidal.finemap_batch([{"z": z, "R": R, "annotations": A_matrix}])
print(ann["annotation_enrichment"])

# Variant-to-gene linking (optionally accepts INTAGLIO, nomos, and Isocline outputs)
v2g = apsidal.link_genes(res, variant_pos, genes_df, eqtl_coloc=eqtl_results)
```

## Benchmarks

All numbers below are read verbatim from [benchmarks/numbers.json](benchmarks/numbers.json) on real 1000 Genomes 30x GRCh38 unrelated LD blocks (2,504 individuals, 487 to 550 variants per locus, MHC excluded). Verify the JSON with `python3 benchmarks/verify_numbers.py`.

Evaluation spans eight disjoint splits of 1,073 cases each (8,584 cases total), plus 45 non-CAD canonical real GWAS loci, 4 CAD loci, and 117 real GWAS null blocks (max |z| < 3.5). Exact pre-lock evaluation counts from withdrawn solver prototypes on each split are recorded in [CLAIM.md](CLAIM.md).

### Fine-Mapping vs Incumbents on v2 Validation Split (1,073 Cases, 41 Loci)

FINEMAP 1.4.2 was evaluated on the first 15 loci per suite due to runtime. All other methods ran on all 1,073 cases.

| Method | Matched AUPRC | Matched Cov | K=12 Recall | OOS Cov | OOS AUPRC | Cross-Anc Cov | Corrupt Cov | Null Mean FPR | Polygenic FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **APSIDAL 0.3.0** | 0.461 | 0.969 | 0.756 | 0.944 | 0.190 | 0.889 | 0.968 | 0.000 | 0.000 |
| APSIDAL 0.2.1 | 0.461 | 0.969 | 0.756 | 0.944 | 0.191 | 0.889 | 0.968 | 0.000 | 0.000 |
| APSIDAL 0.1.0 | 0.456 | 0.968 | 0.767 | 0.939 | 0.246 | 0.737 | 0.967 | 0.000 | 0.000 |
| SuSiE-RSS 0.14.2 (L=10) | 0.448 | 0.887 | 0.594 | 0.138 | 0.058 | 0.069 | 0.128 | 0.163 | 0.960 |
| SuSiE-RSS + estimate_s_rss | 0.448 | 0.887 | 0.611 | 0.210 | 0.113 | 0.083 | 0.102 | 0.167 | 0.960 |
| SuSiE-RSS + kriging QC + est_s | 0.448 | 0.887 | 0.611 | 0.212 | 0.115 | 0.085 | 0.181 | 0.160 | 0.960 |
| FINEMAP 1.4.2 (15/suite) | 0.453 | 0.944 | 0.667 | 0.268 | 0.113 | 0.107 | 0.095 | 0.389 | 0.800 |

### Eight-Split Consistency: APSIDAL 0.3.0 vs v0.2.1/v0.2.2 (8,584 Cases)

Across all 8 splits, pooled-nullspace scoring lifts outlier AUROC to 1.000 (0.9996–0.9999 raw) on 6 splits while keeping matched, K=12, cross-ancestry (79/97 = 0.814 pooled), and synthetic null hits (28/2,400) identical. Odd, even, and v2 parenthetical baselines are v0.2.1 (0 diffs vs v0.2.2 on all 3,219 cases); v3–v7 are v0.2.2.

| Split (Loci) | Matched AUPRC | K=12 Recall | OOS Cov | OOS Power | Cross-Anc Cov | Outlier AUROC | Null Hits / 300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Odd dev (33) | 0.488 (v0.2.2: 0.488) | 0.744 (v0.2.2: 0.744) | 0.946 (v0.2.2: 0.946) | 0.485 (v0.2.2: 0.485) | 0.923 (v0.2.2: 0.923) | 1.000 (v0.2.2: 0.957) | 3 (v0.2.2: 3) |
| Even reg (33) | 0.536 (v0.2.2: 0.536) | 0.644 (v0.2.2: 0.644) | 0.942 (v0.2.2: 0.942) | 0.463 (v0.2.2: 0.463) | 0.833 (v0.2.2: 0.833) | 1.000 (v0.2.2: 1.000) | 2 (v0.2.2: 2) |
| Split v2 (41) | 0.461 (v0.2.2: 0.461) | 0.756 (v0.2.2: 0.756) | 0.944 (v0.2.2: 0.944) | 0.389 (v0.2.2: 0.389) | 0.889 (v0.2.2: 0.889) | 0.991 (v0.2.2: 0.991) | 0 (v0.2.2: 0) |
| Split v3 (48) | 0.465 (v0.2.2: 0.465) | 0.656 (v0.2.2: 0.656) | 0.917 (v0.2.2: 0.917) | 0.459 (v0.2.2: 0.459) | 0.846 (v0.2.2: 0.846) | 1.000 (v0.2.2: 0.908) | 6 (v0.2.2: 6) |
| Split v4 (48) | 0.420 (v0.2.2: 0.420) | 0.622 (v0.2.2: 0.622) | 0.920 (v0.2.2: 0.920) | 0.485 (v0.2.2: 0.485) | 0.889 (v0.2.2: 0.889) | 1.000 (v0.2.2: 0.953) | 4 (v0.2.2: 4) |
| Split v5 (48) | 0.444 (v0.2.2: 0.444) | 0.622 (v0.2.2: 0.622) | 0.977 (v0.2.2: 0.977) | 0.507 (v0.2.2: 0.507) | 0.556 (v0.2.2: 0.556) | 0.999 (v0.2.2: 0.999) | 1 (v0.2.2: 1) |
| Split v6 (47) | 0.487 (v0.2.2: 0.487) | 0.778 (v0.2.2: 0.778) | 0.950 (v0.2.2: 0.949) | 0.456 (v0.2.2: 0.448) | 0.917 (v0.2.2: 0.917) | 1.000 (v0.2.2: 0.954) | 6 (v0.2.2: 6) |
| Split v7 (48) | 0.456 (v0.2.2: 0.456) | 0.683 (v0.2.2: 0.683) | 0.887 (v0.2.2: 0.887) | 0.463 (v0.2.2: 0.463) | 0.818 (v0.2.2: 0.818) | 1.000 (v0.2.2: 0.909) | 6 (v0.2.2: 6) |

### Targeted Robustness Benchmarks (v0.2.2 vs APSIDAL 0.3.0)

| Benchmark | v0.2.2 | APSIDAL 0.3.0 | Notes |
|---|---:|---:|---|
| Masked cross-LD recovery, EAS (odd 30) | 8 | 17 | Out of 19 (v0.2.2) / 18 (v0.3.0) CSs |
| Masked cross-LD recovery, AFR (odd 30) | 7 | 17 | Out of 20 (v0.2.2) / 18 (v0.3.0) CSs |
| Both-orders paired-role coloc null FP (100 pairs) | 0 | 0 | Max swap diff 3.795e-19 (both versions) |

![APSIDAL colocalization, real GWAS robustness, and V2G linking](figures/fig2_coloc_real_gwas.png)

### Colocalization, Multi-Ancestry, and Functional Priors (v2 Split)

| Task / Metric | APSIDAL 0.3.0 | APSIDAL 0.1.0 | coloc.abf 5.2.3 | coloc.susie 5.2.3 |
|---|---:|---:|---:|---:|
| Balanced H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| Multi-signal K=2 vs K=2 AUROC (H4 TPR) | 1.000 (1.000) | 1.000 (1.000) | 0.827 (0.267) | 1.000 (0.933) |
| Sample overlap rho=0.5 H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| Out-of-sample LD H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 0.983 (0.250) | 1.000 (0.000) | 0.804 (0.650) |
| 4-trait exact cluster accuracy | 1.000 | 1.000 | — | — |
| EB prior shift pi4 sparse to dense | 0.058 to 0.629 | 0.057 to 0.629 | — | — |

Standalone 3-vs-3 colocalization tests (z=10, 40 seeds) give 0/40 FP at both r=0.44 and r=0.72. On v2 multi-ancestry loci (EUR, AFR, EAS), APSIDAL 0.3.0 achieves 0.978 coverage and 0.848 AUPRC; informative annotations add +0.126 AUPRC while shuffled annotations correlate at 1.0000.

### Real Public GWAS and GTEx v8 Validation (1000G N=503 LD)

We evaluated GLGC lipids (N up to 1,320,016), rheumatoid arthritis (N=97,173), coronary artery disease (N=1,165,690), height (N=1,597,374), type 1 diabetes (N=457,695), and ulcerative colitis (N=417,932) paired with 1000 Genomes EUR LD (N=503) and GTEx v8 eQTLs (45 non-CAD loci plus 4 CAD loci).

| Split / Method | Median CS / Locus | Gold-Variant Recall | V2G Top-1 | V2G Top-3 | Real Null FPR |
|---|---:|---:|---:|---:|---:|
| v2 split (16 loci, 62 nulls) — **APSIDAL 0.3.0** | 1.0 | 0.500 | 0.688 | 1.000 | 0.000 |
| v2 split — SuSiE-RSS 0.14.2 (L=10) | 5.5 | 0.500 | — | — | 0.000 |
| v2 split — SuSiE-RSS + estimate_s_rss | 5.5 | 0.667 | — | — | 0.000 |
| v2 split — Nearest TSS | — | — | 0.563 | 0.875 | — |
| Even reg (15 loci, 31 nulls) — **APSIDAL 0.3.0** | 1.0 | 0.818 | 0.933 | 1.000 | 0.000 |
| Even reg — SuSiE-RSS 0.14.2 / + est_s | 8.0 / 9.0 | 0.455 / 0.545 | — | — | 0.000 |
| Even reg — Nearest TSS | — | — | 0.933 | 1.000 | — |
| Odd dev (14 loci, 24 nulls) — **APSIDAL 0.3.0** | 1.0 | 0.900 | 0.929 | 0.929 | 0.000 |
| Odd dev — SuSiE-RSS 0.14.2 / + est_s | 6.5 / 9.0 | 0.700 / 0.900 | — | — | 0.000 |
| Odd dev — Nearest TSS | — | — | 0.714 | 0.929 | — |

Across all 117 real GWAS null blocks combined, APSIDAL and both SuSiE-RSS baselines flagged 0 loci (0.000 FPR). All 45 non-CAD and 4 CAD real-GWAS loci match v0.2.2 identically.

Adding GLGC East Asian and African cohorts in `finemap_multi_ancestry` sharpened SORT1 (0.354 to 0.995, CS 4 to 1), HMGCR (0.760 to 0.982), APOE (0.500 to 0.946), APOB (0.500 to 0.731), and HNF1A (0.740 to 0.941). Across all 15 validated lipid variants, EUR alone placed 13 of 15 in a credible set versus 9 of 15 jointly.

### Cold-Cache Runtime Scaling (Real 1000G LD, 8 CPU Threads, Paired 3x Mean)

Interleaved 3x back-to-back runs of v0.2.2 and v0.3.0 on the exact same real 1000 Genomes LD matrices (8 CPU threads, cleared caches). Archived SuSiE-RSS 0.14.2 and H100 CUDA `eigh` parity timings are stored in [benchmarks/numbers.json](benchmarks/numbers.json).

| Real 1000G Locus (p) | v0.2.2 Mean (3x) | APSIDAL 0.3.0 Mean (3x) | Ratio | SuSiE-RSS 0.14.2 (archived) |
|---|---:|---:|---:|---:|
| SORT1 (542) | 0.099 s | 0.075 s | 0.76x* | 0.208 s |
| odd chr1 (2000) | 0.863 s | 0.851 s | 0.99x | 1.476 s |
| odd chr (3000) | 1.501 s | 1.501 s | 1.00x | 2.685 s |

*SORT1 raw 3x means give 0.76x (0.0750 vs 0.0990 s), driven by one 0.152 s base run (other two: 0.077, 0.068 s); single-locus speed is unchanged (0.99x–1.00x at p=2,000–3,000). Isolated peak RSS at p=3,000 is 754.8 MiB (vs 754.9 MiB). Full 1,073-case suites (v3–v7) run 1.01x to 1.04x vs 3x v0.2.2 base means (108.3–116.5 s vs 107.1–114.8 s, all within the 4.3–6.0 s spread).

In a single cold run at p=5,000 on 8 CPU threads, `finemap` runs in 4.98 s (1 `eigh`), same-LD `coloc` in 1.87 s (0 extra), 3-trait `coloc_multi` in 4.56 s (0 extra), and two-LD `coloc(R1, R2)` in 11.17 s (2 `eigh`).

## Honest Limitations

- **Isolated (reference-monomorphic) variants:** A reference variant with no LD partners that tags a causal variant missing from the panel is reported as its own credible set under mismatched LD (39 of 40 in C3a; 40 of 40 in p_iso2 at p_cpl=600, unchanged from v0.2.2; calibrated mixed tag-vs-causal inference is planned for v0.4.0).
- **Masked multi-ancestry LD inputs:** `finemap_multi_ancestry` now reads and clips masked rows and columns of `R_m` to `[-1, 1]`. Provide symmetric cross-LD entries or `NaN` placeholders rather than one-sided zeros.
- **Dense causal signals and cross-ancestry LD:** At 5% to 10% causal density (e.g., k=50 in p=500), the infinitesimal term absorbs dense signals (0/150 in v0.3.0; under active work for v0.4.0). Prefer `finemap_multi_ancestry` across ancestries and windows of at least 20 variants (`p >= 20`).
- **Unit-variance `coloc` and fixed V2G weights:** Conditional-marginal colocalization assumes marginally unit-variance z-scores (like coloc.abf), and `link_genes` uses fixed channel weights. Dense float64 `eigh` scales as O(p^3); partition regions larger than 5,000 to 10,000 variants.
- **Colocalization on mismatched or indefinite LD:** Colocalization (`_coloc.py`) is unchanged from v0.2.2. Its single-step overlap probe leaves mean abs rho 0.514 on 2-signal empty-fit out-of-sample pairs and 46 of 500 false H4 calls on strongly inflated overlap nulls; on severely non-PSD LD matrices where `4 * |lam_min_raw|` pools a coupled block, outputs remain finite with zero warnings while pooled outlier-repair scores vary with isolated noise. The multi-step probe with scale-invariant LD-fidelity weighting is planned for v0.4.0.
- **Open constant cliffs:** 12 open rows (covering ~28 numeric literals, including two reclassified v0.2.2 constants: tol_q and 4.0) remain tracked as open cliffs in [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) (3 single-locus `coloc()` defaults are accepted as declared priors to expose in v0.4.0).

See [METHOD.md](METHOD.md) for exact equations and [CLAIM.md](CLAIM.md) for verified contracts and split provenance.

## License

Apache-2.0. Copyright 2026 Alexander Tarashansky, OpenEvidence.
