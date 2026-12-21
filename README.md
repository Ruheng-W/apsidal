# APSIDAL

**Zero-tuning-knob statistical fine-mapping, empirical-Bayes multi-trait colocalization, and variant-to-gene linking built for mismatched LD.**

APSIDAL replaces brittle out-of-sample fine-mapping and fixed-prior colocalization pipelines with a single continuous spectral-Bayesian engine. It runs on CPU via NumPy, SciPy, and an optional portable C++20 accelerator, with optional PyTorch CUDA eigendecomposition for large loci.

![APSIDAL fine-mapping robustness, null calibration, and scaling](figures/fig1_finemap_robustness.png)

## Why APSIDAL

Out-of-sample LD references, allele flips, and polygenic backgrounds routinely cause summary-statistic fine-mappers to emit spurious credible sets. Fixed-cap solvers also miss dense multi-signal loci, and fixed-prior colocalization shifts posteriors whenever a guessed prior changes.

- **Debiased Stieltjes spectral LD model:** Fits a four-component spectral noise model (in-sample LD, Hill-2 resolvent, isotropic mismatch, and polygenic term) with a zero-constant single-locus mean operator `R_eff = R + c_0 (I + R)^(-1)` (`c_0 = 0` when matched), without capping causal signals.
- **Five-state allele-flip, outlier, and local LD-mismatch repair:** Model-averages sequential leave-one-out flip and outlier corrections using exact-Jacobian Bayes factors, local extrapolation attenuation, opposing-only tie damping, and a matrix-free local LD-mismatch state.
- **Unconditional nullspace pooling & multi-ancestry projection:** Includes explicit and implicit nullspace modes unconditionally across both single-locus and multi-ancestry estimators, and projects masked variants onto the active eigenbasis via PSD-bounded cross-LD.
- **Exact tiled empirical-Bayes colocalization and V2G linking:** Retains full Bayesian flip- and outlier-repair (0/190 false H4 on single-SNP spikes), adds `q_l`-weighted residuals, James-Stein background shrinkage, and unified addition-only tiled `H3` summation, paired with exact total-probability, CS-level V2G linking.
- **Matrix-free adaptive large-locus solver:** Accepts `FactoredLD(X)` (exact Gram solve) and `scipy.sparse` or `LinearOperator` inputs without forming a dense p by p matrix (dense p >= 32,768 is rejected pre-copy). Sparse inputs adaptively double rank up to 25% of free RAM via depth-3 Block-Krylov.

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

Evaluation spans eight disjoint splits of 1,073 cases each (8,584 cases total; `blind_v4` to `blind_v7` were strictly untouched during development), an open-tier benchmark suite, CRISPRi K562 / Fulco 2019 / Open Targets L2G V2G suites, plus 45 non-CAD canonical real GWAS loci, 4 CAD loci, and 117 real GWAS null blocks (max |z| < 3.5). Full contracts live in [CLAIM.md](CLAIM.md).

No new sealed-tier gain claims are made for APSIDAL 0.5.0 beyond v0.4.0 prior to independent sealed evaluation; see [CHANGELOG.md](CHANGELOG.md) for the verified v0.4.0 sealed-tier caveat.

### Fine-Mapping vs Incumbents on v2 Validation Split (1,073 Cases, 41 Loci)

FINEMAP 1.4.2 was evaluated on the first 15 loci per suite due to runtime. All other methods ran on all 1,073 cases.

| Method | Matched AUPRC | Matched Cov | K=12 Recall | OOS Cov | OOS AUPRC | Cross-Anc Cov | Corrupt Cov | Null Mean FPR | Polygenic FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **APSIDAL 0.5.0** | 0.474 | 0.970 | 0.800 | 0.942 | 0.284 | 1.000 | 0.966 | 0.000 | 0.000 |
| APSIDAL 0.4.1 | 0.474 | 0.970 | 0.783 | 0.975 | 0.249 | 1.000 | 0.983 | 0.000 | 0.000 |
| APSIDAL 0.4.0 | 0.468 | 0.970 | 0.767 | 0.969 | 0.251 | 1.000 | 0.967 | 0.000 | 0.000 |
| APSIDAL 0.3.1 | 0.461 | 0.969 | 0.756 | 0.944 | 0.190 | 0.889 | 0.968 | 0.000 | 0.000 |
| SuSiE-RSS 0.14.2 (L=10) | 0.448 | 0.887 | 0.594 | 0.138 | 0.058 | 0.069 | 0.128 | 0.163 | 0.960 |
| SuSiE-RSS + estimate_s_rss | 0.448 | 0.887 | 0.611 | 0.210 | 0.113 | 0.083 | 0.102 | 0.167 | 0.960 |
| SuSiE-RSS + kriging QC + est_s | 0.448 | 0.887 | 0.611 | 0.212 | 0.115 | 0.085 | 0.181 | 0.160 | 0.960 |
| FINEMAP 1.4.2 (15/suite) | 0.453 | 0.944 | 0.667 | 0.268 | 0.113 | 0.107 | 0.095 | 0.389 | 0.800 |

### Open-Tier Benchmark (Used During Selection; Sealed Tier Strictly Held Out)

This open-tier suite, its 17 open real-GWAS loci, and K562/Fulco 2019 were scored during arm selection (sealed suites remain strictly held out). Both columns come from a fresh same-container 3x interleaved run (136.17 s to 137.09 s, ratio 1.007x; minor count shifts vs v0.4.1 release notes reflect LAPACK `eigh` sensitivity across CPU/BLAS builds). True nulls stay 0/150; polygenic stress stays 7/50.

| Regime / Metric | v0.4.1 | APSIDAL 0.5.0 | Notes |
|---|---:|---:|---|
| Large matched p=1,400 AUPRC (Cov / Pow) | 0.279 (0.919 / 0.756) | 0.279 (0.919 / 0.756) | 15 loci, 45 causals |
| Disjoint reference n=251 AUPRC (Cov / Pow) | 0.227 (0.917 / 0.733) | 0.268 (1.000 / 0.533) | 8 of 8 covered |
| Disjoint reference n=100 AUPRC (Cov / Pow) | 0.167 (1.000 / 0.333) | 0.237 (1.000 / 0.333) | 5 of 5 covered |
| Finnish vs non-Finnish AUPRC (Cov / Pow) | 0.033 (1.000 / 0.400) | 0.051 (1.000 / 0.333) | 5 of 5 covered |
| Out-of-sample AMR admixed AUPRC (Cov / Pow) | 0.147 (0.786 / 0.367) | 0.210 (1.000 / 0.400) | 12 of 12 covered |
| 1% allele flips AUPRC (Covered / Total CS) | 0.353 (12/14) | 0.351 (12/14) | 12/15 recalled (both) |
| High-LD OOS coloc AUROC (False H4 > 0.8) | 0.988 (5) | 0.988 (5) | 30/30 H4 at 0.5 |
| Overlap OOS coloc AUROC (Suite 3, 60 pairs) | 0.901 | 0.899 | Full outlier repair; 0.940 coloc.abf |
| Real GWAS gold recall (17 loci) | 0.882 (15/17) | 0.765 (13/17) | Top-1: 4 to 4; med CS 18 |
| Real GWAS median PIP Spearman | 0.525 | 0.511 | Cohort 1 vs Cohort 2 |
| True-null false CSs (150 blocks) | 0 | 0 | 0/50 x 3 regimes |

### Eight-Split Consistency: APSIDAL 0.5.0 vs v0.4.1 (8,584 Cases)

Across all 8 splits (8,584 cases; parenthetical baseline is v0.4.1), mean OOS AUPRC rises on 8 of 8 splits (0.232 to 0.278, +19.7%), including all 4 strictly untouched splits v4 to v7, and K=12 recall rises or ties on 7 of 8 splits (0.731 to 0.740; v3 +5.0 pp).

Pooled cross-ancestry covered hits rise from 76/89 (0.854) to 92/109 (0.844; 10x odd-dev redraws rise 0.774 to 0.886), pooled K=12 coverage on v3 to v7 moves 639/704 (0.908) to 647/711 (0.910), S5c stays 0/400, and total synthetic nulls stay 21/2,400.

| Split (Loci) | Matched AUPRC | K=12 Recall | OOS Cov | OOS AUPRC | Cross-Anc Cov | Outlier AUROC | Null Hits / 300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Odd dev (33) | 0.492 (v0.4.1: 0.491) | 0.794 (v0.4.1: 0.783) | 0.927 (v0.4.1: 0.950) | 0.298 (v0.4.1: 0.244) | 0.875 (v0.4.1: 0.923) | 1.000 (v0.4.1: 1.000) | 1 (v0.4.1: 1) |
| Even reg (33) | 0.542 (v0.4.1: 0.541) | 0.728 (v0.4.1: 0.728) | 0.964 (v0.4.1: 0.923) | 0.265 (v0.4.1: 0.214) | 0.917 (v0.4.1: 0.900) | 1.000 (v0.4.1: 0.999) | 1 (v0.4.1: 1) |
| Split v2 (41) | 0.474 (v0.4.1: 0.474) | 0.800 (v0.4.1: 0.783) | 0.942 (v0.4.1: 0.975) | 0.284 (v0.4.1: 0.249) | 1.000 (v0.4.1: 1.000) | 1.000 (v0.4.1: 1.000) | 0 (v0.4.1: 0) |
| Split v3 (48) | 0.468 (v0.4.1: 0.469) | 0.744 (v0.4.1: 0.694) | 0.957 (v0.4.1: 0.957) | 0.289 (v0.4.1: 0.246) | 0.947 (v0.4.1: 0.857) | 1.000 (v0.4.1: 1.000) | 4 (v0.4.1: 4) |
| Split v4 (48) | 0.439 (v0.4.1: 0.440) | 0.678 (v0.4.1: 0.683) | 0.902 (v0.4.1: 0.917) | 0.228 (v0.4.1: 0.199) | 0.750 (v0.4.1: 0.667) | 1.000 (v0.4.1: 1.000) | 3 (v0.4.1: 3) |
| Split v5 (48) | 0.450 (v0.4.1: 0.451) | 0.722 (v0.4.1: 0.722) | 0.971 (v0.4.1: 0.974) | 0.318 (v0.4.1: 0.284) | 0.563 (v0.4.1: 0.867) | 1.000 (v0.4.1: 1.000) | 2 (v0.4.1: 2) |
| Split v6 (47) | 0.489 (v0.4.1: 0.489) | 0.767 (v0.4.1: 0.767) | 0.935 (v0.4.1: 0.910) | 0.256 (v0.4.1: 0.168) | 0.929 (v0.4.1: 0.818) | 1.000 (v0.4.1: 1.000) | 6 (v0.4.1: 6) |
| Split v7 (48) | 0.460 (v0.4.1: 0.460) | 0.683 (v0.4.1: 0.683) | 0.896 (v0.4.1: 0.915) | 0.285 (v0.4.1: 0.255) | 0.800 (v0.4.1: 0.800) | 1.000 (v0.4.1: 1.000) | 4 (v0.4.1: 4) |

### Targeted Robustness & Calibration Benchmarks (v0.4.1 vs APSIDAL 0.5.0)

| Benchmark | v0.4.1 | APSIDAL 0.5.0 | Notes |
|---|---:|---:|---|
| Cross-ancestry null S5c FP (400 loci, 8 splits) | 0 | 0 | 0/50 on all 8 splits |
| Polygenic x mismatch FP (600 loci, Gate 9) | 40 | 33 | Held-out 672: 63 to 50 |
| Inflated-overlap coloc null FP (500 pairs) | 45 | 14 | -69% false H4; 1000G: 0/500 |
| Single-SNP coloc spike grid FP (190 loci) | 0 | 0 | Same/opp sign & on-causal |
| Coloc p=2,048 to 2,049 PP.H4 jump | 0.598 | 0.000 | Exact 3.95e-8 (same fixture) |
| Dense signal ceiling C2b k=25 recall (75) | 51 | 65 | Coverage 1.000 (+18.7 pp) |
| Dense signal ceiling C2b k=50 recall (150) | 100 | 100 | Coverage 1.000 |
| Near-identity LD C2c (eye / eps=1e-11) | 12 / 6 | 12 / 6 | Identical to v0.4.1 |
| Mixed isolated-variant ECE (500 loci) | 0.130 | 0.117 | 0/100 null FP; tag FP n=100 is 0/40 |
| Fresh 200-seed S2b AUPRC (med CS size) | 0.061 (22.5) | 0.108 (15.5) | Cov 0.919, Pow 0.291 |
| Both-orders paired-role coloc null FP (100 pairs) | 0 | 0 | Max swap diff 4.07e-19 |

![APSIDAL colocalization, real GWAS robustness, and V2G linking](figures/fig2_coloc_real_gwas.png)

### Colocalization, Multi-Ancestry, and External V2G (v2 Split & K562)

| Task / Metric | APSIDAL 0.5.0 | APSIDAL 0.4.1 | coloc.abf 5.2.3 | coloc.susie 5.2.3 |
|---|---:|---:|---:|---:|
| Balanced H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| Multi-signal K=2 vs K=2 AUROC (H4 TPR) | 1.000 (1.000) | 1.000 (1.000) | 0.827 (0.267) | 1.000 (0.933) |
| Sample overlap rho=0.5 H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| Out-of-sample LD H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 0.804 (0.650) |
| 4-trait exact cluster accuracy | 1.000 | 1.000 | — | — |
| EB prior shift pi4 sparse to dense | 0.060 to 0.634 | 0.060 to 0.635 | — | — |

Standalone 3-vs-3 colocalization (40 seeds) gives 0/40 FP at both r=0.44 and r=0.72 (`dev_odd` S7d 0.930 to 0.928; `blind_even` 0.973 to 0.970). On open CRISPRi K562 (10,356 pairs), V2G AUPRC rises from 0.405 to 0.435 (distance-only), 0.510 to 0.519 (with chromatin), and 0.450 to 0.468 (all-genes chromatin; Fulco 2019: 0.456 to 0.472).

On v2 multi-ancestry loci (EUR, AFR, EAS), APSIDAL 0.5.0 achieves 0.978 coverage and 0.847 AUPRC; masked EAS/AFR recovery is 17/18 each. Informative annotations add +0.130 AUPRC while shuffled annotations correlate at 1.0000.

### Real Public GWAS and GTEx v8 Validation (1000G N=503 LD)

We evaluated GLGC lipids (N up to 1,320,016), rheumatoid arthritis (N=97,173), coronary artery disease (N=1,165,690), height (N=1,597,374), type 1 diabetes (N=457,695), and ulcerative colitis (N=417,932) paired with 1000 Genomes EUR LD (N=503) and GTEx v8 eQTLs (45 non-CAD loci plus 4 CAD loci).

| Split / Method | Median CS / Locus | Gold-Variant Recall | V2G Top-1 | V2G Top-3 | Real Null FPR |
|---|---:|---:|---:|---:|---:|
| v2 split (16 loci, 62 nulls) — **APSIDAL 0.5.0** | 1.0 | 0.500 | 0.813 | 1.000 | 0.000 |
| v2 split — APSIDAL 0.4.1 | 1.0 | 0.500 | 0.750 | 1.000 | 0.000 |
| v2 split — SuSiE-RSS 0.14.2 / + est_s | 5.5 / 5.5 | 0.500 / 0.667 | — | — | 0.000 |
| v2 split — Nearest TSS | — | — | 0.563 | 0.875 | — |
| Even reg (15 loci, 31 nulls) — **APSIDAL 0.5.0** | 1.0 | 0.727 | 0.933 | 1.000 | 0.000 |
| Even reg — APSIDAL 0.4.1 | 1.0 | 0.818 | 0.800 | 1.000 | 0.000 |
| Even reg — SuSiE-RSS 0.14.2 / + est_s | 8.0 / 9.0 | 0.455 / 0.545 | — | — | 0.000 |
| Even reg — Nearest TSS | — | — | 0.933 | 1.000 | — |
| Odd dev (14 loci, 24 nulls) — **APSIDAL 0.5.0** | 1.0 | 1.000 | 0.929 | 0.929 | 0.000 |
| Odd dev — APSIDAL 0.4.1 | 1.0 | 1.000 | 0.929 | 0.929 | 0.000 |
| Odd dev — SuSiE-RSS 0.14.2 / + est_s | 6.5 / 9.0 | 0.700 / 0.900 | — | — | 0.000 |
| Odd dev — Nearest TSS | — | — | 0.714 | 0.929 | — |

Across all 117 real GWAS null blocks, APSIDAL 0.5.0 flags 0 loci (0.000 FPR). Pooled V2G Top-1 rises from 37/45 to 40/45 (0.889), and V2G Top-3 is 44/45 (0.978). On Open Targets L2G (436 loci), Top-1 stays 304/436 (0.697) while pooled AUPRC shifts 0.730 to 0.720 (mean gold posterior 0.430 to 0.394).

Adding GLGC East Asian and African cohorts places 11/15 validated variants in a CS jointly (up from 10/15, recovering LPL; EUR alone moves 14 to 13/15), sharpening SORT1 (0.263 to 0.998, CS 5 to 1), HMGCR (0.943 to 0.999), and HNF1A (0.696 to 0.823).

### Cold-Cache Runtime Scaling (8 CPU Threads, Paired Same-Container)

Runs compare live v0.4.1 and v0.5.0 in fresh child subprocesses with cleared caches and no bytecode cache (`-B`). Real 1000G rows report 3x interleaved means; 50,000-variant matrix-free rows report 3x paired means (all 3 paired runs retained). Peak RSS is read directly from `/proc/self/status` `VmHWM`.

| Benchmark Locus (Runs) | v0.4.1 | APSIDAL 0.5.0 | Ratio | Peak RSS (VmHWM) |
|---|---:|---:|---:|---:|
| Locus p=542 (3x mean) | 0.090 s | 0.090 s | 0.999x | — |
| Locus p=1500 (3x mean) | 0.453 s | 0.458 s | 1.011x | — |
| Locus p=3000 (3x mean) | 2.034 s | 1.959 s | 0.963x | 672.3 MiB |
| FactoredLD 50,000 n=250 (3x paired) | 0.925 s | 1.095 s | 1.184x | 735.8 MiB |
| FactoredLD 50,000 n=2,504 (3x paired) | 14.001 s | 13.606 s | 0.972x | 4179.3 MiB |
| Sparse banded 50,000 bw=10 (3x paired) | 70.150 s | 67.977 s | 0.969x | 881.2 MiB |

Peak RSS at p=3,000 is 672.3 MiB (vs 672.3 MiB in v0.4.1). At p=5,000 (AR(1), 8 CPU threads), `finemap` runs in 6.22 s cold and 0.79 s warm (1428.3 MiB VmHWM).

Full 1,073-case suites (v3 to v7, 3x interleaved on 8 cores) run 1.040x to 1.068x vs v0.4.1 (mean 1.053x). Order-invariant `link_genes()` (21x paired medians, 1 thread) runs 42.64 ms matrix GRN (vs 40.43 ms) and 42.18 ms DF GRN (vs 41.00 ms).

## Honest Limitations

- **Sealed-tier status & single-locus scope:** No new sealed-tier gain claims are made beyond v0.4.0 prior to independent sealed evaluation. The debiased `R_eff` operator applies to single-locus `finemap()` only (`coloc()` residuals use plain `R`; multi-ancestry does not apply `R_eff`). Use `coloc_batch()` when multiple loci are available.
- **Single-run power, coverage & real-GWAS recall:** Open `nref251` power moves 0.733 to 0.533 (AUPRC 0.227 to 0.268, cov 1.000), `fin` 0.400 to 0.333, and 1.0x open GWAS recall 15/17 to 13/17 (mean PIP 0.150 to 0.184; attenuated-z 14 vs 13 and 13 vs 12). OOS coverage dips on 5/8 splits (v2 0.975 to 0.942; S2c 0.971 to 0.882).
- **Coloc background-variance discounting:** Scaling marginal coloc evidence by detrended James-Stein `s2_bg` leaves uninflated loci unchanged while discounting moderate signals under strong noise inflation (at 2.5x inflation, shared z=5 calls move 13 to 5/24, shared z=7 23 to 21/24, and H3 23 to 11/24), trading power for the 45 to 14/500 inflated-null cut.
- **V2G coverage, CS emergence & OT L2G tradeoff:** With `snp_pp_h4`-based `eqtl_coloc`, `link_genes()` posteriors depend on requested `coverage` (0.055 diff at 0.50 vs 0.95; 0.0 without `eqtl_coloc`), and falling back to gene-level `pp_h4` when no CS exists can flip the top gene when a CS first emerges. `OT L2G` pooled AUPRC shifts 0.730 to 0.720 (mean gold posterior 0.430 to 0.394).
- **Window-global noise covariance & isolated variants:** Joining two distinct-chromosome blocks shares one noise fit (G2 drops 14/47 CSs, 0 false null sets). One-sided hidden-tag tests still report monomorphic tags as singletons under mismatched LD (38/40 C3a, 38/40 C3b).
- **Large-locus adaptive sparse solver:** Default `max_rank=None` uses free RAM (pass `max_rank` for fixed runs). Above `n_cpl = 2,828`, `flat_spectrum` stops at rank 64 on flat bands (7.35 s at p=10,000; 67.98 s at p=50,000).
- **Open constant cliffs:** 9 open rows (down from 11 in v0.4.1 and 13 in v0.3.1, plus 3 accepted declared priors on `coloc()`) remain tracked in [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md).

See [METHOD.md](METHOD.md) for exact equations, [CHANGELOG.md](CHANGELOG.md) for the complete tradeoff list, and [CLAIM.md](CLAIM.md) for verified contracts and split provenance.

## License

Apache-2.0. Copyright 2026 Alexander Tarashansky, OpenEvidence.
