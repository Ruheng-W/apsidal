# APSIDAL

**Zero-tuning-knob statistical fine-mapping, empirical-Bayes multi-trait colocalization, and variant-to-gene linking built for mismatched LD.**

APSIDAL replaces brittle out-of-sample fine-mapping and fixed-prior colocalization pipelines with a single continuous spectral-Bayesian engine. It runs on CPU via NumPy, SciPy, and an optional portable C++20 accelerator, with optional PyTorch CUDA eigendecomposition for large loci.

![APSIDAL fine-mapping robustness, null calibration, and scaling](figures/fig1_finemap_robustness.png)

## Why APSIDAL

Out-of-sample LD references, allele flips, and polygenic backgrounds routinely cause summary-statistic fine-mappers to emit spurious credible sets. Fixed-cap solvers also miss dense multi-signal loci, and fixed-prior colocalization shifts posteriors whenever a guessed prior changes.

- **Mismatch-coupled Stieltjes resolvent LD model:** Fits a four-component spectral noise model (in-sample LD, Hill-2 resolvent, isotropic mismatch, and polygenic term) via Student-t and Itakura-Saito MLE with logistic likelihood-ratio weighting, without capping causal signals.
- **Five-state allele-flip, outlier, and local LD-mismatch repair:** Model-averages sequential leave-one-out flip and outlier corrections using exact-Jacobian Bayes factors with rotation-invariant nullspace pooling and a matrix-free leave-one-out leverage state for local LD mismatch.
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

All numbers below are read verbatim from [benchmarks/numbers.json](benchmarks/numbers.json) on real 1000 Genomes 30x GRCh38 unrelated LD blocks (2,504 individuals, 487 to 550 variants per locus, MHC excluded). Verify the JSON with `python3 benchmarks/verify_numbers.py`. Archived v0.3.0 and live v0.3.1 share identical dense p < 32,768 outputs.

Evaluation spans eight disjoint splits of 1,073 cases each (8,584 cases total), an independent open-tier benchmark suite, plus 45 non-CAD canonical real GWAS loci, 4 CAD loci, and 117 real GWAS null blocks (max |z| < 3.5). Full verification contracts and provenance live in [CLAIM.md](CLAIM.md).

### Fine-Mapping vs Incumbents on v2 Validation Split (1,073 Cases, 41 Loci)

FINEMAP 1.4.2 was evaluated on the first 15 loci per suite due to runtime. All other methods ran on all 1,073 cases.

| Method | Matched AUPRC | Matched Cov | K=12 Recall | OOS Cov | OOS AUPRC | Cross-Anc Cov | Corrupt Cov | Null Mean FPR | Polygenic FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **APSIDAL 0.4.0** | 0.468 | 0.970 | 0.767 | 0.969 | 0.251 | 1.000 | 0.967 | 0.000 | 0.000 |
| APSIDAL 0.3.1 | 0.461 | 0.969 | 0.756 | 0.944 | 0.190 | 0.889 | 0.968 | 0.000 | 0.000 |
| APSIDAL 0.2.1 | 0.461 | 0.969 | 0.756 | 0.944 | 0.191 | 0.889 | 0.968 | 0.000 | 0.000 |
| APSIDAL 0.1.0 | 0.456 | 0.968 | 0.767 | 0.939 | 0.246 | 0.737 | 0.967 | 0.000 | 0.000 |
| SuSiE-RSS 0.14.2 (L=10) | 0.448 | 0.887 | 0.594 | 0.138 | 0.058 | 0.069 | 0.128 | 0.163 | 0.960 |
| SuSiE-RSS + estimate_s_rss | 0.448 | 0.887 | 0.611 | 0.210 | 0.113 | 0.083 | 0.102 | 0.167 | 0.960 |
| SuSiE-RSS + kriging QC + est_s | 0.448 | 0.887 | 0.611 | 0.212 | 0.115 | 0.085 | 0.181 | 0.160 | 0.960 |
| FINEMAP 1.4.2 (15/suite) | 0.453 | 0.944 | 0.667 | 0.268 | 0.113 | 0.107 | 0.095 | 0.389 | 0.800 |

### Independent Open-Tier Benchmark (APSIDAL 0.4.0 vs v0.3.1, 3x Interleaved)

Evaluated on the frozen open-tier suite (`eval/apsidal --mode full`, single BLAS thread, interleaved 3x: 65.33 s to 61.87 s, ratio 0.947x). All 150 true-null blocks remain 0 of 150 (0/50 matched, 0/50 mismatched disjoint, 0/50 1% allele flips); polygenic stress is unchanged at 6 of 50.

| Regime / Metric | v0.3.1 | APSIDAL 0.4.0 | Notes |
|---|---:|---:|---|
| Large matched p=1,400 AUPRC (Cov / Pow) | 0.240 (0.848 / 0.622) | 0.279 (0.917 / 0.733) | 15 loci, 45 causals |
| Disjoint reference n=251 AUPRC (Cov / Pow) | 0.093 (0.800 / 0.267) | 0.227 (0.909 / 0.667) | 10 loci, 15 causals |
| Disjoint reference n=100 AUPRC (Cov / Pow) | 0.098 (1.000 / 0.333) | 0.145 (1.000 / 0.267) | 10 loci, 15 causals |
| Finnish vs non-Finnish AUPRC (Cov / Pow) | 0.023 (0/0 / 0.000) | 0.031 (1.000 / 0.400) | 6 of 6 covered |
| Out-of-sample AMR admixed AUPRC (Cov / Pow) | 0.071 (0.875 / 0.233) | 0.159 (0.812 / 0.433) | 20 loci, 30 causals |
| 1% allele flips AUPRC (Covered / Total CS) | 0.456 (13/14) | 0.364 (12/14) | See CHANGELOG for r5_02 |
| High-LD OOS coloc AUROC (False H4 > 0.8) | 0.970 (6) | 0.988 (5) | 30/30 H4 at 0.5 |
| Real GWAS gold recall (17 loci) | 0.706 (12/17) | 0.882 (15/17) | 0 lost, +3 gained; rep 10/10 |
| Real GWAS median PIP Spearman | 0.528 | 0.525 | Cohort 1 vs Cohort 2 |
| True-null false CSs (150 blocks) | 0 | 0 | 0/50 x 3 regimes |

### Eight-Split Consistency: APSIDAL 0.4.0 vs v0.3.1 (8,584 Cases)

Across all 8 splits (8,584 cases; parenthetical baseline is v0.3.1), out-of-sample power rises on 8 of 8 splits (+4.1 to +16.3 pp, mean +7.7 pp) and synthetic nulls drop from 28/2,400 to 21/2,400 (0.009, 0 of 8 higher).

Mean K=12 recall rises from 0.688 to 0.715 (+2.6 pp), while pooled K=12 coverage on v3 to v7 moves from 0.932 to 0.912 (604/648 to 632/693). Pooled cross-ancestry coverage moves from 79/97 (0.814) to 73/92 (0.793).

| Split (Loci) | Matched AUPRC | K=12 Recall | OOS Cov | OOS Power | Cross-Anc Cov | Outlier AUROC | Null Hits / 300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Odd dev (33) | 0.509 (v0.3.1: 0.488) | 0.750 (v0.3.1: 0.744) | 0.940 (v0.3.1: 0.946) | 0.526 (v0.3.1: 0.485) | 0.923 (v0.3.1: 0.923) | 1.000 (v0.3.1: 1.000) | 1 (v0.3.1: 3) |
| Even reg (33) | 0.534 (v0.3.1: 0.536) | 0.689 (v0.3.1: 0.644) | 0.909 (v0.3.1: 0.942) | 0.537 (v0.3.1: 0.463) | 0.833 (v0.3.1: 0.833) | 0.999 (v0.3.1: 1.000) | 2 (v0.3.1: 2) |
| Split v2 (41) | 0.468 (v0.3.1: 0.461) | 0.767 (v0.3.1: 0.756) | 0.969 (v0.3.1: 0.944) | 0.552 (v0.3.1: 0.389) | 1.000 (v0.3.1: 0.889) | 0.991 (v0.3.1: 0.991) | 0 (v0.3.1: 0) |
| Split v3 (48) | 0.463 (v0.3.1: 0.465) | 0.678 (v0.3.1: 0.656) | 0.926 (v0.3.1: 0.917) | 0.537 (v0.3.1: 0.459) | 0.750 (v0.3.1: 0.846) | 1.000 (v0.3.1: 1.000) | 4 (v0.3.1: 6) |
| Split v4 (48) | 0.434 (v0.3.1: 0.420) | 0.672 (v0.3.1: 0.622) | 0.931 (v0.3.1: 0.920) | 0.537 (v0.3.1: 0.485) | 0.750 (v0.3.1: 0.889) | 1.000 (v0.3.1: 1.000) | 3 (v0.3.1: 4) |
| Split v5 (48) | 0.444 (v0.3.1: 0.444) | 0.728 (v0.3.1: 0.622) | 0.974 (v0.3.1: 0.977) | 0.578 (v0.3.1: 0.507) | 0.750 (v0.3.1: 0.556) | 1.000 (v0.3.1: 0.999) | 1 (v0.3.1: 1) |
| Split v6 (47) | 0.487 (v0.3.1: 0.487) | 0.761 (v0.3.1: 0.778) | 0.906 (v0.3.1: 0.950) | 0.515 (v0.3.1: 0.456) | 0.700 (v0.3.1: 0.917) | 1.000 (v0.3.1: 1.000) | 6 (v0.3.1: 6) |
| Split v7 (48) | 0.456 (v0.3.1: 0.456) | 0.672 (v0.3.1: 0.683) | 0.904 (v0.3.1: 0.887) | 0.541 (v0.3.1: 0.463) | 0.700 (v0.3.1: 0.818) | 1.000 (v0.3.1: 1.000) | 4 (v0.3.1: 6) |

### Targeted Robustness & Calibration Benchmarks (v0.3.1 vs APSIDAL 0.4.0)

| Benchmark | v0.3.1 | APSIDAL 0.4.0 | Notes |
|---|---:|---:|---|
| Cross-ancestry null S5c FP (400 loci, 8 splits) | 5 | 1 | 0/300 on odd + v3..v7; 1 residual on even |
| Masked cross-LD recovery, EAS (odd 30) | 17 | 17 | Out of 18 CSs (vs 8/19 in v0.2.2) |
| Masked cross-LD recovery, AFR (odd 30) | 17 | 17 | Out of 18 CSs (vs 7/20 in v0.2.2) |
| Inflated-overlap coloc null FP (500 pairs) | 46 | 45 | 1 fewer false H4 call |
| Empty-fit OOS coloc mean abs rho (2-sig) | 0.514 | 0.132 | 1-signal: 0.172 to 0.070 |
| Dense signal ceiling C2b k=25 recall (75) | 42 | 52 | Coverage 1.000 |
| Dense signal ceiling C2b k=50 recall (150) | 0 | 100 | Coverage 1.000 |
| Mixed isolated-variant ECE (500 loci) | 0.132 | 0.134 | 0/100 null FP; tag FP n=100 is 0/40 |
| Both-orders paired-role coloc null FP (100 pairs) | 0 | 0 | Max swap diff 4.07e-19 |

### Single-Locus `coloc()` Declared-Prior Sensitivity

For a single locus pair (N = 1), the three prior parameters (`p1_per_snp=1e-4`, `p12_frac=0.05`, `v_alt1=v_alt2=64.0`) cannot be identified from one observation alone, so single-locus PP.H4 depends on them. **Use `coloc_batch()` as the recommended primary path** whenever multiple loci are available so `(p0..p4, v_alt1, v_alt2)` are estimated directly by empirical-Bayes EM.

| Pair (default PP.H4) | `p1_per_snp` (0.25x / 4x) | `p12_frac` (0.25x / 4x) | `v_alt` (0.25x / 4x) |
|---|---:|---:|---:|
| H4 matched (0.966) | 0.991 / 0.887 | 0.875 / 0.991 | 0.966 / 0.966 |
| H3 high-LD r=0.85 (0.872) | 0.965 / 0.655 | 0.629 / 0.965 | 0.872 / 0.872 |
| H1 borderline L=0 (0.260) | 0.270 / 0.230 | 0.081 / 0.584 | 0.353 / 0.161 |
| H4 OOS AMR (0.987) | 0.997 / 0.954 | 0.949 / 0.997 | 0.987 / 0.987 |

![APSIDAL colocalization, real GWAS robustness, and V2G linking](figures/fig2_coloc_real_gwas.png)

### Colocalization, Multi-Ancestry, and Functional Priors (v2 Split)

| Task / Metric | APSIDAL 0.4.0 | APSIDAL 0.1.0 | coloc.abf 5.2.3 | coloc.susie 5.2.3 |
|---|---:|---:|---:|---:|
| Balanced H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| Multi-signal K=2 vs K=2 AUROC (H4 TPR) | 1.000 (1.000) | 1.000 (1.000) | 0.827 (0.267) | 1.000 (0.933) |
| Sample overlap rho=0.5 H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| Out-of-sample LD H3 vs H4 AUROC (FPR) | 0.970 (0.000) | 0.983 (0.250) | 1.000 (0.000) | 0.804 (0.650) |
| 4-trait exact cluster accuracy | 1.000 | 1.000 | — | — |
| EB prior shift pi4 sparse to dense | 0.060 to 0.634 | 0.057 to 0.629 | — | — |

Standalone 3-vs-3 colocalization tests (z=10, 40 seeds) give 0/40 FP at both r=0.44 and r=0.72. On v2 multi-ancestry loci (EUR, AFR, EAS), APSIDAL 0.4.0 achieves 0.978 coverage and 0.848 AUPRC; informative annotations add +0.135 AUPRC while shuffled annotations correlate at 1.0000.

### Real Public GWAS and GTEx v8 Validation (1000G N=503 LD)

We evaluated GLGC lipids (N up to 1,320,016), rheumatoid arthritis (N=97,173), coronary artery disease (N=1,165,690), height (N=1,597,374), type 1 diabetes (N=457,695), and ulcerative colitis (N=417,932) paired with 1000 Genomes EUR LD (N=503) and GTEx v8 eQTLs (45 non-CAD loci plus 4 CAD loci).

| Split / Method | Median CS / Locus | Gold-Variant Recall | V2G Top-1 | V2G Top-3 | Real Null FPR |
|---|---:|---:|---:|---:|---:|
| v2 split (16 loci, 62 nulls) — **APSIDAL 0.4.0** | 1.0 | 0.500 | 0.750 | 1.000 | 0.000 |
| v2 split — SuSiE-RSS 0.14.2 (L=10) | 5.5 | 0.500 | — | — | 0.000 |
| v2 split — SuSiE-RSS + estimate_s_rss | 5.5 | 0.667 | — | — | 0.000 |
| v2 split — Nearest TSS | — | — | 0.563 | 0.875 | — |
| Even reg (15 loci, 31 nulls) — **APSIDAL 0.4.0** | 1.0 | 0.818 | 0.800 | 1.000 | 0.000 |
| Even reg — SuSiE-RSS 0.14.2 / + est_s | 8.0 / 9.0 | 0.455 / 0.545 | — | — | 0.000 |
| Even reg — Nearest TSS | — | — | 0.933 | 1.000 | — |
| Odd dev (14 loci, 24 nulls) — **APSIDAL 0.4.0** | 1.0 | 1.000 | 0.929 | 0.929 | 0.000 |
| Odd dev — SuSiE-RSS 0.14.2 / + est_s | 6.5 / 9.0 | 0.700 / 0.900 | — | — | 0.000 |
| Odd dev — Nearest TSS | — | — | 0.714 | 0.929 | — |

Across all 117 real GWAS null blocks (24 odd, 31 even, 62 v2), APSIDAL 0.4.0 and both SuSiE-RSS baselines flagged 0 loci (0.000 FPR). All 4 CAD loci remain recovered (3/4 Top-1 V2G).

Across 45 non-CAD loci, gold recall matches or exceeds v0.3.1 on every split (odd 0.900 to 1.000, even 0.818, v2 0.500). V2G Top-1 moves from 0.688 to 0.750 on v2 and 0.933 to 0.800 on even (LPA and SH2B3 move to rank 2; pooled 38/45 to 37/45).

Adding GLGC East Asian and African cohorts in `finemap_multi_ancestry` sharpened SORT1 (0.324 to 0.999, CS 4 to 1), HMGCR (0.876 to 0.999), APOE (0.500 to 0.980), APOB (0.500 to 0.716), and HNF1A (0.353 to 0.856). Across all 15 validated lipid variants, EUR alone placed 14 of 15 in a credible set versus 10 of 15 jointly (5 gain, 2 lose > 0.05 PIP).

### Cold-Cache Runtime Scaling (Real 1000G LD, 8 CPU Threads, Paired 3x Mean)

Interleaved 3x runs of v0.3.1 and v0.4.0 in fresh child subprocesses on the same real 1000 Genomes LD matrices (8 CPU threads, cleared caches). All peak RSS values are read directly from `/proc/self/status` `VmHWM` inside each child subprocess.

| Real 1000G Locus (p) | v0.3.1 Mean (3x) | APSIDAL 0.4.0 Mean (3x) | Ratio | Peak RSS (VmHWM) |
|---|---:|---:|---:|---:|
| Locus p=542 | 0.107 s | 0.097 s | 0.915x | — |
| Locus p=1500 | 0.514 s | 0.526 s | 1.022x | — |
| Locus p=3000 | 2.469 s | 2.271 s | 0.920x | 664.8 MiB |
| FactoredLD 50,000 (n=250) | 0.640 s | 0.660 s | 1.031x | 747.2 MiB |
| FactoredLD 50,000 (n=2,504) | 9.934 s | 9.032 s | 0.909x | 4218.4 MiB |
| Sparse banded 50,000 (bw=10) | 60.333 s | 58.320 s | 0.967x | 853.5 MiB |

Peak RSS at p=3,000 is 664.8 MiB (vs 664.8 MiB in v0.3.1). At p=5,000 (AR(1), 8 CPU threads), `finemap` runs in 7.30 s cold and 1.41 s warm (1,420.8 MiB VmHWM).

Full 1,073-case suites (v3 to v7, 3x interleaved on 8 cores) run 1.063x to 1.157x vs v0.3.1 because unbounded active-CS refinement adds time on dense K=12 loci (+5.3 s on v3; the other 14 families run at 0.879x).

## Honest Limitations

- **Cross-ancestry null outlier promotion (1/400 residual):** State 4 repair cuts false CSs across 400 pure-noise cross-ancestry regions (8 splits) from 5/400 to 1/400 (0/300 on odd and v3–v7; 1 residual on even locus 27, PIP 1.0, outlier probability 0.769, raw z -2.21, max |z| 3.55). Open-tier nulls stay 0/150.
- **Dense K=12 coverage and 1% allele flips:** Pooled K=12 coverage across splits v3 to v7 is 0.912 (632/693, below 0.95 nominal vs 0.932 in v0.3.1) as a trade for higher dense-signal recall (C2b k=25: 52/75; k=50: 100/150). On the open-tier 1% allele-flip regime, AUPRC is 0.364 (12/14 CSs vs 0.456 and 13/14 in v0.3.1; see [CHANGELOG.md](CHANGELOG.md)).
- **Window-global noise covariance:** Joining two distinct-chromosome regions shares one noise fit. Across 20 pairs, matched plus mismatched drops 18/47 CSs (matched+matched 7/47; signal+null 3/47, 0 false null sets). Connected-component factoring is planned for v0.5.0.
- **Isolated (reference-monomorphic) variants:** One-sided hidden-tag tests still report monomorphic tags as singletons under mismatched LD (38 of 40 in C3a, 37 of 40 in C3b, 20 of 40 in p_iso2 at p_cpl=100; mixed-panel tag FP at n=100 is 0 of 40, null FP 0 of 100).
- **Large-locus adaptive sparse solver:** Default `max_rank=None` uses free RAM (pass `max_rank` for fixed runs). Sparse inputs return exact `full_rank` when dense `eigh` fits (`n_cpl <= 2,828` or crossover); above that, `flat_spectrum` stops at rank 64 on flat bands (5.59 s at p=10,000 vs 6.07 s in v0.3.1; 58.32 s at p=50,000; p=3,600 gets 13/14 TP vs dense).
- **Thin-spectrum Phase-1 bias & per-split tradeoffs:** On pure-null truncated sparse spectra, Phase-1 Student-t variance is biased upward (1.33 to 1.38 vs 1.00 in v0.3.1). Corruption coverage dips slightly on 7/8 splits (pooled 0.947), v2 OOS coloc AUROC moves 1.000 to 0.970 (open tier 0.970 to 0.988), and HNF1A joint PIP moves 0.941 to 0.856; see [CHANGELOG.md](CHANGELOG.md).
- **Open constant cliffs:** 10 open rows (down from 13 in v0.3.1 and 12 in v0.3.0, plus 3 accepted declared priors exposed on `coloc()`) remain tracked in [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md).

See [METHOD.md](METHOD.md) for exact equations and [CLAIM.md](CLAIM.md) for verified contracts and split provenance.

## License

Apache-2.0. Copyright 2026 Alexander Tarashansky, OpenEvidence.
