# APSIDAL

**Zero-tuning-knob statistical fine-mapping, empirical-Bayes multi-trait colocalization, and variant-to-gene linking built for mismatched LD.**

APSIDAL replaces brittle out-of-sample fine-mapping and fixed-prior colocalization pipelines with a single continuous spectral-Bayesian engine. It runs on CPU via NumPy, SciPy, and an optional portable C++20 accelerator, with optional PyTorch CUDA eigendecomposition for large loci.

![APSIDAL fine-mapping robustness, null calibration, and scaling](figures/fig1_finemap_robustness.png)

## Why APSIDAL

Out-of-sample LD references, allele flips, and polygenic backgrounds routinely cause summary-statistic fine-mappers to emit spurious credible sets. Fixed-cap solvers also miss dense multi-signal loci, and fixed-prior colocalization shifts posteriors whenever a guessed prior changes.

- **Mismatch-coupled Stieltjes resolvent LD model:** Fits a four-component spectral noise model (in-sample LD, Hill-2 resolvent, isotropic mismatch, and polygenic term) via Gaussian-consistent multivariate Student-t and Itakura-Saito MLE with logistic likelihood-ratio weighting, without capping causal signals.
- **Five-state allele-flip, outlier, and local LD-mismatch repair:** Model-averages sequential leave-one-out flip and outlier corrections using exact-Jacobian Bayes factors, local extrapolation attenuation, opposing-only tie damping, and a matrix-free local LD-mismatch state.
- **Masked-variant multi-ancestry cross-LD projection:** Projects variants masked in one ancestry onto its active eigenbasis via exact PSD-bounded cross-LD instead of zeroing their likelihood, improving masked-causal recall on imbalanced cohorts.
- **Conditional-marginal empirical-Bayes colocalization and V2G linking:** Uses conditional residuals without inverting mismatched LD, scale-invariant LD-fidelity-weighted overlap estimation with Fisher-z James-Stein shrinkage, EM prior learning, and smooth Bayes-log-odds V2G linking with optional INTAGLIO, nomos, and Isocline inputs.
- **Matrix-free adaptive large-locus solver:** Accepts `FactoredLD(X)` (exact Gram solve) and `scipy.sparse` or `LinearOperator` inputs without forming a dense p by p matrix (dense p >= 32,768 is rejected pre-copy). Sparse inputs adaptively double rank up to 25% of free RAM via depth-3 Block-Krylov and report `sparse_ritz_residual`, `sparse_rank_stop_reason`, and `sparse_rank_memory_capped`.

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

Evaluation spans eight disjoint splits of 1,073 cases each (8,584 cases total), an independent open-tier benchmark suite, plus 45 non-CAD canonical real GWAS loci, 4 CAD loci, and 117 real GWAS null blocks (max |z| < 3.5). Full verification contracts and provenance live in [CLAIM.md](CLAIM.md).

APSIDAL 0.4.1 is a bug-fix and canonicalization patch over v0.4.0 and was not re-scored on the sealed evaluation suites. No new sealed-tier gain claims are made beyond v0.4.0; see [CHANGELOG.md](CHANGELOG.md) for the v0.4.0 sealed-tier summary and caveat.

### Fine-Mapping vs Incumbents on v2 Validation Split (1,073 Cases, 41 Loci)

FINEMAP 1.4.2 was evaluated on the first 15 loci per suite due to runtime. All other methods ran on all 1,073 cases.

| Method | Matched AUPRC | Matched Cov | K=12 Recall | OOS Cov | OOS AUPRC | Cross-Anc Cov | Corrupt Cov | Null Mean FPR | Polygenic FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **APSIDAL 0.4.1** | 0.474 | 0.970 | 0.783 | 0.975 | 0.249 | 1.000 | 0.983 | 0.000 | 0.000 |
| APSIDAL 0.4.0 | 0.468 | 0.970 | 0.767 | 0.969 | 0.251 | 1.000 | 0.967 | 0.000 | 0.000 |
| APSIDAL 0.3.1 | 0.461 | 0.969 | 0.756 | 0.944 | 0.190 | 0.889 | 0.968 | 0.000 | 0.000 |
| APSIDAL 0.1.0 | 0.456 | 0.968 | 0.767 | 0.939 | 0.246 | 0.737 | 0.967 | 0.000 | 0.000 |
| SuSiE-RSS 0.14.2 (L=10) | 0.448 | 0.887 | 0.594 | 0.138 | 0.058 | 0.069 | 0.128 | 0.163 | 0.960 |
| SuSiE-RSS + estimate_s_rss | 0.448 | 0.887 | 0.611 | 0.210 | 0.113 | 0.083 | 0.102 | 0.167 | 0.960 |
| SuSiE-RSS + kriging QC + est_s | 0.448 | 0.887 | 0.611 | 0.212 | 0.115 | 0.085 | 0.181 | 0.160 | 0.960 |
| FINEMAP 1.4.2 (15/suite) | 0.453 | 0.944 | 0.667 | 0.268 | 0.113 | 0.107 | 0.095 | 0.389 | 0.800 |

### Independent Open-Tier Benchmark (APSIDAL 0.4.1 vs v0.4.0, 3x Interleaved)

Both columns come from a fresh same-container 3x interleaved run of `eval/apsidal --mode full` (1 BLAS thread: 179.36 s to 167.93 s, 0.936x; minor shifts vs v0.4.0 release notes reflect container/BLAS changes, e.g. n=251 0.227 to 0.238). True nulls stay 0/150; polygenic stress is 7/50 (vs 6/50).

| Regime / Metric | v0.4.0 | APSIDAL 0.4.1 | Notes |
|---|---:|---:|---|
| Large matched p=1,400 AUPRC (Cov / Pow) | 0.279 (0.917 / 0.733) | 0.281 (0.919 / 0.756) | 15 loci, 45 causals |
| Disjoint reference n=251 AUPRC (Cov / Pow) | 0.238 (0.909 / 0.667) | 0.239 (0.917 / 0.733) | 10 loci, 15 causals |
| Disjoint reference n=100 AUPRC (Cov / Pow) | 0.146 (1.000 / 0.267) | 0.151 (1.000 / 0.333) | 10 loci, 15 causals |
| Finnish vs non-Finnish AUPRC (Cov / Pow) | 0.031 (1.000 / 0.400) | 0.030 (1.000 / 0.533) | 8 of 8 covered |
| Out-of-sample AMR admixed AUPRC (Cov / Pow) | 0.159 (0.813 / 0.433) | 0.150 (0.786 / 0.367) | 20 loci, 30 causals |
| 1% allele flips AUPRC (Covered / Total CS) | 0.362 (12/14) | 0.349 (12/14) | 12/15 recalled (both) |
| High-LD OOS coloc AUROC (False H4 > 0.8) | 0.988 (5) | 0.988 (5) | 30/30 H4 at 0.5 |
| Real GWAS gold recall (17 loci) | 0.882 (15/17) | 0.882 (15/17) | Top-1: 6 to 5; med CS 22 to 19.5 |
| Real GWAS median PIP Spearman | 0.525 | 0.525 | Cohort 1 vs Cohort 2 |
| True-null false CSs (150 blocks) | 0 | 0 | 0/50 x 3 regimes |

### Eight-Split Consistency: APSIDAL 0.4.1 vs v0.4.0 (8,584 Cases)

Across all 8 splits (8,584 cases; parenthetical baseline is v0.4.0), K=12 recall rises on 7 of 8 splits (mean 0.715 to 0.731, +1.6 pp), out-of-sample power rises on 7 of 8 splits (mean 0.540 to 0.548), and matched AUPRC rises on 7 of 8 splits.

Pooled cross-ancestry coverage rises from 73/92 (0.793) to 76/89 (0.854; note 10x dev-odd redraws move 0.789 to 0.774), and S5c nulls drop 1/400 to 0/400. Pooled K=12 coverage on v3 to v7 moves from 632/693 (0.912) to 639/704 (0.908), and total synthetic nulls remain 21/2,400.

| Split (Loci) | Matched AUPRC | K=12 Recall | OOS Cov | OOS Power | Cross-Anc Cov | Outlier AUROC | Null Hits / 300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Odd dev (33) | 0.491 (v0.4.0: 0.509) | 0.783 (v0.4.0: 0.750) | 0.950 (v0.4.0: 0.940) | 0.541 (v0.4.0: 0.526) | 0.923 (v0.4.0: 0.923) | 1.000 (v0.4.0: 1.000) | 1 (v0.4.0: 1) |
| Even reg (33) | 0.541 (v0.4.0: 0.534) | 0.728 (v0.4.0: 0.689) | 0.923 (v0.4.0: 0.909) | 0.556 (v0.4.0: 0.537) | 0.900 (v0.4.0: 0.833) | 0.999 (v0.4.0: 0.999) | 1 (v0.4.0: 2) |
| Split v2 (41) | 0.474 (v0.4.0: 0.468) | 0.783 (v0.4.0: 0.767) | 0.975 (v0.4.0: 0.969) | 0.541 (v0.4.0: 0.552) | 1.000 (v0.4.0: 1.000) | 1.000 (v0.4.0: 0.991) | 0 (v0.4.0: 0) |
| Split v3 (48) | 0.469 (v0.4.0: 0.463) | 0.694 (v0.4.0: 0.678) | 0.957 (v0.4.0: 0.926) | 0.544 (v0.4.0: 0.537) | 0.857 (v0.4.0: 0.750) | 1.000 (v0.4.0: 1.000) | 4 (v0.4.0: 4) |
| Split v4 (48) | 0.440 (v0.4.0: 0.434) | 0.683 (v0.4.0: 0.672) | 0.917 (v0.4.0: 0.931) | 0.548 (v0.4.0: 0.537) | 0.667 (v0.4.0: 0.750) | 1.000 (v0.4.0: 1.000) | 3 (v0.4.0: 3) |
| Split v5 (48) | 0.451 (v0.4.0: 0.444) | 0.722 (v0.4.0: 0.728) | 0.974 (v0.4.0: 0.974) | 0.585 (v0.4.0: 0.578) | 0.867 (v0.4.0: 0.750) | 1.000 (v0.4.0: 1.000) | 2 (v0.4.0: 1) |
| Split v6 (47) | 0.489 (v0.4.0: 0.487) | 0.767 (v0.4.0: 0.761) | 0.910 (v0.4.0: 0.906) | 0.519 (v0.4.0: 0.515) | 0.818 (v0.4.0: 0.700) | 1.000 (v0.4.0: 1.000) | 6 (v0.4.0: 6) |
| Split v7 (48) | 0.460 (v0.4.0: 0.456) | 0.683 (v0.4.0: 0.672) | 0.915 (v0.4.0: 0.904) | 0.552 (v0.4.0: 0.541) | 0.800 (v0.4.0: 0.700) | 1.000 (v0.4.0: 1.000) | 4 (v0.4.0: 4) |

### Targeted Robustness & Calibration Benchmarks (v0.4.0 vs APSIDAL 0.4.1)

| Benchmark | v0.4.0 | APSIDAL 0.4.1 | Notes |
|---|---:|---:|---|
| Cross-ancestry null S5c FP (400 loci, 8 splits) | 1 | 0 | 0/50 on all 8 splits |
| Masked cross-LD recovery, EAS (odd 30) | 17 | 17 | Out of 18 CSs (vs 8/19 in v0.2.2) |
| Masked cross-LD recovery, AFR (odd 30) | 17 | 17 | Out of 18 CSs (vs 7/20 in v0.2.2) |
| Inflated-overlap coloc null FP (500 pairs) | 45 | 45 | Unchanged total |
| Empty-fit OOS coloc mean abs rho (2-sig) | 0.132 | 0.132 | 1-signal: 0.070 |
| Dense signal ceiling C2a k=12 z=6 recall | 0.050 | 0.300 | Coverage 1.000 |
| Dense signal ceiling C2b k=25 recall (75) | 52 | 51 | Coverage 1.000 |
| Dense signal ceiling C2b k=50 recall (150) | 100 | 100 | Coverage 1.000 |
| Mixed isolated-variant ECE (500 loci) | 0.134 | 0.130 | 0/100 null FP; tag FP n=100 is 0/40 |
| Both-orders paired-role coloc null FP (100 pairs) | 0 | 0 | Max swap diff 9.49e-20 |

### Single-Locus `coloc()` Declared-Prior Sensitivity

For a single locus pair (N = 1), the three prior parameters (`p1_per_snp=1e-4`, `p12_frac=0.05`, `v_alt1=v_alt2=64.0`) cannot be identified from one observation alone. **Use `coloc_batch()` as the recommended primary path** whenever multiple loci are available so `(p0..p4, v_alt1, v_alt2)` are estimated directly by empirical-Bayes EM.

| Pair (default PP.H4) | `p1_per_snp` (0.25x / 4x) | `p12_frac` (0.25x / 4x) | `v_alt` (0.25x / 4x) |
|---|---:|---:|---:|
| H4 matched (0.966) | 0.991 / 0.887 | 0.875 / 0.991 | 0.966 / 0.966 |
| H3 high-LD r=0.85 (0.872) | 0.965 / 0.655 | 0.629 / 0.965 | 0.872 / 0.872 |
| H1 borderline L=0 (0.260) | 0.270 / 0.230 | 0.081 / 0.584 | 0.353 / 0.161 |
| H4 OOS AMR (0.987) | 0.997 / 0.954 | 0.949 / 0.997 | 0.987 / 0.987 |

![APSIDAL colocalization, real GWAS robustness, and V2G linking](figures/fig2_coloc_real_gwas.png)

### Colocalization, Multi-Ancestry, and Functional Priors (v2 Split)

| Task / Metric | APSIDAL 0.4.1 | APSIDAL 0.4.0 | APSIDAL 0.1.0 | coloc.abf 5.2.3 | coloc.susie 5.2.3 |
|---|---:|---:|---:|---:|---:|
| Balanced H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| Multi-signal K=2 vs K=2 AUROC (H4 TPR) | 1.000 (1.000) | 1.000 (1.000) | 1.000 (1.000) | 0.827 (0.267) | 1.000 (0.933) |
| Sample overlap rho=0.5 H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| Out-of-sample LD H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 0.970 (0.000) | 0.983 (0.250) | 1.000 (0.000) | 0.804 (0.650) |
| 4-trait exact cluster accuracy | 1.000 | 1.000 | 1.000 | — | — |
| EB prior shift pi4 sparse to dense | 0.060 to 0.635 | 0.060 to 0.634 | 0.057 to 0.629 | — | — |

Standalone 3-vs-3 colocalization tests (z=10, 40 seeds) give 0/40 FP at both r=0.44 and r=0.72. On v2 multi-ancestry loci (EUR, AFR, EAS), APSIDAL 0.4.1 achieves 0.978 coverage and 0.848 AUPRC; informative annotations add +0.133 AUPRC while shuffled annotations correlate at 1.0000.

### Real Public GWAS and GTEx v8 Validation (1000G N=503 LD)

We evaluated GLGC lipids (N up to 1,320,016), rheumatoid arthritis (N=97,173), coronary artery disease (N=1,165,690), height (N=1,597,374), type 1 diabetes (N=457,695), and ulcerative colitis (N=417,932) paired with 1000 Genomes EUR LD (N=503) and GTEx v8 eQTLs (45 non-CAD loci plus 4 CAD loci).

| Split / Method | Median CS / Locus | Gold-Variant Recall | V2G Top-1 | V2G Top-3 | Real Null FPR |
|---|---:|---:|---:|---:|---:|
| v2 split (16 loci, 62 nulls) — **APSIDAL 0.4.1** | 1.0 | 0.500 | 0.750 | 1.000 | 0.000 |
| v2 split — SuSiE-RSS 0.14.2 (L=10) | 5.5 | 0.500 | — | — | 0.000 |
| v2 split — SuSiE-RSS + estimate_s_rss | 5.5 | 0.667 | — | — | 0.000 |
| v2 split — Nearest TSS | — | — | 0.563 | 0.875 | — |
| Even reg (15 loci, 31 nulls) — **APSIDAL 0.4.1** | 1.0 | 0.818 | 0.800 | 1.000 | 0.000 |
| Even reg — SuSiE-RSS 0.14.2 / + est_s | 8.0 / 9.0 | 0.455 / 0.545 | — | — | 0.000 |
| Even reg — Nearest TSS | — | — | 0.933 | 1.000 | — |
| Odd dev (14 loci, 24 nulls) — **APSIDAL 0.4.1** | 1.0 | 1.000 | 0.929 | 0.929 | 0.000 |
| Odd dev — SuSiE-RSS 0.14.2 / + est_s | 6.5 / 9.0 | 0.700 / 0.900 | — | — | 0.000 |
| Odd dev — Nearest TSS | — | — | 0.714 | 0.929 | — |

Across all 117 real GWAS null blocks (24 odd, 31 even, 62 v2), APSIDAL 0.4.1 and both SuSiE-RSS baselines flagged 0 loci (0.000 FPR). All 4 CAD loci remain recovered (3/4 Top-1 V2G), and all 45 non-CAD loci match v0.4.0 gold recall and V2G Top-1 on every split.

Adding GLGC East Asian and African cohorts sharpened SORT1 (0.240 to 0.998, CS 6 to 1), HMGCR (0.876 to 0.997), APOE (0.500 to 0.969), APOB (0.499 to 0.716), and HNF1A (0.347 to 0.810). Across 15 validated lipid variants, EUR placed 14/15 in a CS vs 10/15 jointly (6 gain, 2 lose > 0.05 PIP).

### Cold-Cache Runtime Scaling (8 CPU Threads, Paired Same-Container)

Runs compare live v0.4.0 and v0.4.1 in fresh child subprocesses with cleared caches and no bytecode cache (`-B`). Real 1000G rows report 3x interleaved means; 50,000-variant matrix-free rows report single (1x) paired runs. Peak RSS is read directly from `/proc/self/status` `VmHWM`.

| Benchmark Locus (Runs) | v0.4.0 | APSIDAL 0.4.1 | Ratio | Peak RSS (VmHWM) |
|---|---:|---:|---:|---:|
| Locus p=542 (3x mean) | 0.107 s | 0.092 s | 0.855x | — |
| Locus p=1500 (3x mean) | 0.434 s | 0.458 s | 1.055x | — |
| Locus p=3000 (3x mean) | 1.952 s | 1.969 s | 1.009x | 672.2 MiB |
| FactoredLD 50,000 n=250 (1x paired) | 0.720 s | 0.782 s | 1.086x | 731.5 MiB |
| FactoredLD 50,000 n=2,504 (1x paired) | 10.385 s | 11.251 s | 1.083x | 4174.9 MiB |
| Sparse banded 50,000 bw=10 (1x paired) | 69.266 s | 68.247 s | 0.985x | 877.4 MiB |

Peak RSS at p=3,000 is 672.2 MiB (vs 672.2 MiB in v0.4.0). At p=5,000 (AR(1), 8 CPU threads), `finemap` runs in 6.73 s cold and 0.86 s warm (1428.2 MiB VmHWM).

Full 1,073-case suites (v3 to v7, 3x interleaved on 8 cores) run 0.982x to 1.075x vs v0.4.0 (mean 1.017x). Vectorized `link_genes()` (21x paired medians, 1 thread) drops DataFrame GRN from 42.19 to 25.82 ms (-38.8%) and matrix GRN from 27.17 to 25.89 ms (-4.7%).

## Honest Limitations

- **Sealed-tier evaluation status:** v0.4.1 is a bug-fix and canonicalization patch over v0.4.0 and was not re-scored on the sealed tier (no new sealed-tier gain claims). The open-tier real-GWAS gold-variant recall increase introduced in v0.4.0 (12/17 to 15/17) did not generalize to sealed real-GWAS loci (combined 0.579 to 0.526 vs v0.2.2).
- **Polygenic stress & dense K=12 coverage:** Removing the discrete dead-component ELBO penalty lifts open-tier polygenic stress from 6/50 to 7/50 and 600-locus polygenic-mismatch stress from 33/600 to 40/600 (true nulls stay 0/150; S5c is 0/400). Pooled K=12 coverage on v3 to v7 is 0.908 (639/704, vs 0.912 in v0.4.0) while mean K=12 recall rises 0.715 to 0.731.
- **Window-global noise covariance:** Joining two distinct-chromosome regions shares one noise fit. Across 20 pairs, matched plus mismatched drops 16/47 CSs (matched+matched 8/47; signal+null 3/47 and 2/47, 0 false null sets).
- **Isolated (reference-monomorphic) variants:** One-sided hidden-tag tests still report monomorphic tags as singletons under mismatched LD (38 of 40 in C3a, 37 of 40 in C3b, 20 of 40 in p_iso2 at p_cpl=100; mixed-panel tag FP at n=100 is 0 of 40, null FP 0 of 100).
- **Large-locus adaptive sparse solver:** Default `max_rank=None` uses free RAM (pass `max_rank` for fixed runs). Sparse inputs return exact `full_rank` when dense `eigh` fits (`n_cpl <= 2,828` or crossover); above that, `flat_spectrum` stops at rank 64 on flat bands (6.75 s at p=10,000; 68.25 s at p=50,000; p=3,600 gets 13/14 TP vs dense).
- **Open-tier AMR & flip AUPRC:** Open-tier AMR power moves 0.433 to 0.367 (coverage 0.813 to 0.786), real-GWAS Top-1 moves 6 to 5 (same 15/17 recall), and 1% flip AUPRC moves 0.362 to 0.349 (12/14 CSs; 10x 2%-flip improves 0.918 to 0.932 power, 0.971 to 0.981 coverage). See [CHANGELOG.md](CHANGELOG.md).
- **Open constant cliffs:** 11 open rows (vs 10 in v0.4.0 and 13 in v0.3.1; `tol_q` remains open for multi-ancestry `_estimate_noise_params`, and pre-existing `coloc` `p = 2,048` truncation is newly tracked; plus 3 accepted declared priors) in [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md).

See [METHOD.md](METHOD.md) for exact equations and [CLAIM.md](CLAIM.md) for verified contracts and split provenance.

## License

Apache-2.0. Copyright 2026 Alexander Tarashansky, OpenEvidence.
