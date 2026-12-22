# APSIDAL

**Zero-tuning-knob statistical fine-mapping, empirical-Bayes multi-trait colocalization, and variant-to-gene linking built for mismatched LD.**

APSIDAL replaces brittle out-of-sample fine-mapping and fixed-prior colocalization pipelines with a single continuous spectral-Bayesian engine. It runs on CPU via NumPy, SciPy, and an optional portable C++20/OpenMP accelerator, with optional PyTorch CUDA eigendecomposition for large loci.

![APSIDAL fine-mapping robustness, null calibration, and scaling](figures/fig1_finemap_robustness.png)

## Why APSIDAL

Out-of-sample LD references, allele flips, and polygenic backgrounds routinely cause summary-statistic fine-mappers to emit spurious credible sets. Fixed-cap solvers also miss dense multi-signal loci, and fixed-prior colocalization shifts posteriors whenever a guessed prior changes.

- **Basis-invariant Stieltjes spectral LD model:** Fits a four-component spectral noise model with continuous Matérn-3/2 kernel pooling (`h = m^(-3/2)`), Fisher-orthogonal rank-deficient ridge shrinkage, exact Weyl indefinite-LD bounds, and single-locus `R_eff = R + c_0 (I + R)^(-1)` (`c_0 = 0` when matched).
- **Exact dense/full-rank `FactoredLD` gated ELBO & five-state repair:** Evaluates a strict Bernoulli-gated variational lower bound on dense and full-rank `FactoredLD` inputs alongside five-state LOO flip, outlier, and local LD-mismatch repair using continuous tagging weights and exact `chi2_1` median targeting.
- **Basis-invariant OOS colocalization and V2G linking:** Uses ZCA-whitened Kent-Tyler bivariate `t_3` overlap estimation, non-saturating log-odds pair selection with exact symmetric tie averaging, closed-form flat-SD OOS cleaning, conjugate `v_alt` shrinkage, and exact total-probability V2G linking.
- **Fast matrix-free large-locus solver:** Accepts zero-copy `FactoredLD(X)` and `scipy.sparse` or `LinearOperator` inputs in `finemap()` and `coloc()` (dense p >= 32,768 rejected pre-copy) using Chebyshev-Filtered Subspace Iteration and 7 C++20/OpenMP kernels, matching dense on real 1000G sparse LD.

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

# Single-locus fine-mapping (zero statistical tuning knobs; optional n is echoed in diagnostics only)
res = apsidal.finemap(z, R)
print(res.pip.shape, len(res.credible_sets), res.s_mismatch)

# Multi-ancestry fine-mapping (dense LD required; n_list is used, mixed None raises ValueError)
joint = apsidal.finemap_multi_ancestry([z_eur, z_eas, z_afr], [R_eur, R_eas, R_afr])

# Batch colocalization with empirical-Bayes prior estimation and overlap adjustment (n1/n2 ignored)
batch = apsidal.coloc_batch([{"z1": z_gwas, "z2": z_eqtl, "R": R}])
print(batch["learned_priors"])

# Batch fine-mapping with scale-invariant empirical-Bayes functional annotations
ann = apsidal.finemap_batch([{"z": z, "R": R, "annotations": A_matrix}])
print(ann["annotation_enrichment"])

# Variant-to-gene linking (10 kb scale, 0.75 decay, 3.5 coding / 1.2 exon log-odds; INTAGLIO/nomos/Isocline)
v2g = apsidal.link_genes(res, variant_pos, genes_df, eqtl_coloc=eqtl_results)
```

Standalone `coloc()` exposes optional priors (`p1_per_snp`, `p12_frac`, `v_alt1`, `v_alt2`) and `rho_overlap`; `coloc_batch()` learns them by EM. `finemap_multi_ancestry()` and `coloc_multi()` require dense LD (`FactoredLD`/sparse work in `finemap()`/`coloc()`). Optional `n` is echoed in `diagnostics` only; `n1`/`n2` are validated and ignored.

## Benchmarks

All numbers below are read verbatim from [benchmarks/numbers.json](benchmarks/numbers.json) on real 1000 Genomes 30x GRCh38 unrelated LD blocks (2,504 individuals, 487 to 550 variants per locus, MHC excluded). Verify the JSON with `python3 benchmarks/verify_numbers.py`.

Evaluation spans eight disjoint splits (8,584 cases; `blind_v4` to `blind_v7` untouched during v0.8.0 development), an open-tier suite (scored once on the final candidate), CRISPRi K562 / Fulco / Open Targets L2G, plus 45 non-CAD real GWAS loci, 4 CAD loci, and 117 null blocks. Full contracts live in [CLAIM.md](CLAIM.md).

No new sealed-tier gain claims are made for APSIDAL 0.8.0 beyond v0.5.0 (0 new sealed runs); see [CHANGELOG.md](CHANGELOG.md) for v0.5.0's verified sealed evaluation summary and caveats.

### Fine-Mapping vs Incumbents on v2 Validation Split (1,073 Cases, 41 Loci)

FINEMAP 1.4.2 was evaluated on the first 15 loci per suite due to runtime. All other methods ran on all 1,073 cases.

| Method | Matched AUPRC | Matched Cov | K=12 Recall | OOS Cov | OOS AUPRC | Cross-Anc Cov | Corrupt Cov | Null Mean FPR | Polygenic FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **APSIDAL 0.8.0** | 0.474 | 0.970 | 0.811 | 0.942 | 0.284 | 1.000 | 0.966 | 0.000 | 0.000 |
| APSIDAL 0.7.0 | 0.474 | 0.970 | 0.800 | 0.942 | 0.284 | 1.000 | 0.966 | 0.000 | 0.000 |
| APSIDAL 0.6.0 | 0.474 | 0.970 | 0.800 | 0.942 | 0.285 | 1.000 | 0.966 | 0.000 | 0.000 |
| APSIDAL 0.3.1 | 0.461 | 0.969 | 0.756 | 0.944 | 0.190 | 0.889 | 0.968 | 0.000 | 0.000 |
| SuSiE-RSS 0.14.2 (L=10) | 0.448 | 0.887 | 0.594 | 0.138 | 0.058 | 0.069 | 0.128 | 0.163 | 0.960 |
| SuSiE-RSS + estimate_s_rss | 0.448 | 0.887 | 0.611 | 0.210 | 0.113 | 0.083 | 0.102 | 0.167 | 0.960 |
| SuSiE-RSS + kriging QC + est_s | 0.448 | 0.887 | 0.611 | 0.212 | 0.115 | 0.085 | 0.181 | 0.160 | 0.960 |
| FINEMAP 1.4.2 (15/suite) | 0.453 | 0.944 | 0.667 | 0.268 | 0.113 | 0.107 | 0.095 | 0.389 | 0.800 |

### Open-Tier Benchmark (Scored Once on Final v0.8.0 Candidate; Sealed Tier Held Out)

Development of v0.8.0 used only `dev_odd`, `blind_even`, `blind_v2`, `blind_v3`, and synthetic stress tests; this open-tier suite ran once on the final candidate (3x interleaved same-container: 148.30 s to 153.42 s, ratio 1.035x). True nulls stay 0/150; polygenic stress stays 7/50.

| Regime / Metric | v0.7.0 | APSIDAL 0.8.0 | Notes |
|---|---:|---:|---|
| Large matched p=1,400 AUPRC (Cov / Pow) | 0.279 (0.919 / 0.756) | 0.279 (0.919 / 0.756) | 15 loci, 45 causals |
| Disjoint reference n=251 AUPRC (Cov / Pow) | 0.268 (1.000 / 0.533) | 0.268 (1.000 / 0.533) | 8 of 8 covered |
| Disjoint reference n=100 AUPRC (Cov / Pow) | 0.237 (1.000 / 0.333) | 0.237 (1.000 / 0.333) | 5 of 5 covered |
| Finnish vs non-Finnish AUPRC (Cov / Pow) | 0.051 (1.000 / 0.333) | 0.051 (1.000 / 0.333) | 5 of 5 covered |
| Out-of-sample AMR admixed AUPRC (Cov / Pow) | 0.211 (1.000 / 0.400) | 0.211 (1.000 / 0.400) | 12 of 12 covered |
| 1% allele flips AUPRC (Covered / Total CS) | 0.351 (12/14) | 0.351 (12/14) | 12/15 recalled (both) |
| High-LD OOS coloc AUROC (False H4 > 0.8) | 0.983 (5) | 0.983 (5) | 30/30 H4 at 0.5 |
| Overlap OOS coloc AUROC (Suite 3, 60 pairs) | 0.900 | 0.900 | 0.940 coloc.abf (H3>0.5: 10/30) |
| Real GWAS gold recall (17 loci) | 0.765 (13/17) | 0.765 (13/17) | Top-1: 4 to 4; med CS 18 |
| Real GWAS median PIP Spearman | 0.511 | 0.511 | Cohort 1 vs Cohort 2 |
| True-null false CSs (150 blocks) | 0 | 0 | 0/50 x 3 regimes |

### Eight-Split Consistency: APSIDAL 0.8.0 vs v0.7.0 (8,584 Cases)

Across all 8 splits (8,584 cases; baseline v0.7.0), total synthetic nulls move from 21 to 20/2,400 while S5c holds 0/400 and mean OOS AUPRC stays at parity (0.279 to 0.279; untouched v4 to v7: 0.2716 to 0.2719).

| Split (Loci) | Matched AUPRC | K=12 Recall | OOS Cov | OOS AUPRC | Cross-Anc Cov | Outlier AUROC | Null Hits / 300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Odd dev (33) | 0.492 (v0.7.0: 0.492) | 0.794 (v0.7.0: 0.794) | 0.927 (v0.7.0: 0.927) | 0.297 (v0.7.0: 0.298) | 0.875 (v0.7.0: 0.875) | 1.000 (v0.7.0: 1.000) | 1 (v0.7.0: 1) |
| Even reg (33) | 0.542 (v0.7.0: 0.542) | 0.717 (v0.7.0: 0.728) | 0.965 (v0.7.0: 0.964) | 0.264 (v0.7.0: 0.264) | 0.917 (v0.7.0: 0.917) | 0.999 (v0.7.0: 0.999) | 1 (v0.7.0: 1) |
| Split v2 (41) | 0.474 (v0.7.0: 0.474) | 0.811 (v0.7.0: 0.800) | 0.942 (v0.7.0: 0.942) | 0.284 (v0.7.0: 0.284) | 1.000 (v0.7.0: 1.000) | 1.000 (v0.7.0: 1.000) | 0 (v0.7.0: 0) |
| Split v3 (48) | 0.468 (v0.7.0: 0.468) | 0.744 (v0.7.0: 0.744) | 0.958 (v0.7.0: 0.958) | 0.300 (v0.7.0: 0.300) | 0.947 (v0.7.0: 0.947) | 1.000 (v0.7.0: 1.000) | 4 (v0.7.0: 4) |
| Split v4 (48) | 0.439 (v0.7.0: 0.439) | 0.678 (v0.7.0: 0.678) | 0.902 (v0.7.0: 0.902) | 0.227 (v0.7.0: 0.227) | 0.818 (v0.7.0: 0.750) | 1.000 (v0.7.0: 1.000) | 3 (v0.7.0: 3) |
| Split v5 (48) | 0.450 (v0.7.0: 0.450) | 0.717 (v0.7.0: 0.722) | 0.971 (v0.7.0: 0.971) | 0.320 (v0.7.0: 0.319) | 0.571 (v0.7.0: 0.571) | 1.000 (v0.7.0: 1.000) | 1 (v0.7.0: 2) |
| Split v6 (47) | 0.491 (v0.7.0: 0.489) | 0.756 (v0.7.0: 0.767) | 0.925 (v0.7.0: 0.925) | 0.257 (v0.7.0: 0.257) | 0.929 (v0.7.0: 0.929) | 1.000 (v0.7.0: 1.000) | 6 (v0.7.0: 6) |
| Split v7 (48) | 0.459 (v0.7.0: 0.460) | 0.678 (v0.7.0: 0.683) | 0.895 (v0.7.0: 0.895) | 0.284 (v0.7.0: 0.284) | 0.800 (v0.7.0: 0.800) | 1.000 (v0.7.0: 1.000) | 4 (v0.7.0: 4) |

### Targeted Robustness, Invariance & Variational-Bound Benchmarks (v0.7.0 vs APSIDAL 0.8.0)

| Benchmark | v0.7.0 | APSIDAL 0.8.0 | Notes |
|---|---:|---:|---|
| Partial-activation ELBO excess (I4) | 0.351 | 0.000 | -0.235 below marginal; 0/242 dense |
| Scaled-projector R2=cR perm max dPIP | 1.000 | 0.000 | Exact Fisher-orthogonal shrink |
| Real 1000G sparse p=3,300 vs dense dPIP | 0.000 | 0.000 | Exact 1.07e-07 (0/4 CS diffs, 24/24 TP) |
| Equicorrelated m=59 perm max dPIP | 0.000 | 0.000 | Exact O(m)-invariant Matérn-3/2 pool |
| Saturated PP.H4=1.0 role-swap dSNP | 0.000 | 0.000 | Non-saturating log-odds + tie avg |
| Annotation 1e5 scale max dPIP | 0.000 | 0.000 | Exact 2.72e-14 (unit-invariant EM) |
| Cross-ancestry null S5c FP (400 loci, 8 splits) | 0 | 0 | 0/50 on all 8 splits |
| Polygenic x mismatch FP (600 loci, Gate 9) | 33 | 33 | Held-out 672: 50 to 51 |
| Inflated-overlap coloc null FP (500 pairs) | 8 | 8 | -82% vs v0.4.1 (45/500) |
| Single-SNP coloc spike grid FP (380 loci) | 0 | 0 | 0/190 matched + 0/190 OOS n=300 |
| Near-identity LD C2c (eye / eps=1e-11) | 12 / 12 | 12 / 12 | 2,592 sweep: 2295 to 2289, 0 FP |
| Dense signal ceiling C2a k=12 z=6 recall | 0.417 | 0.417 | 1.000 coverage |
| Dense signal ceiling C2b k=25 recall (75) | 65 | 53 | Coverage 1.000 (sampled-LD locus) |
| Dense signal ceiling C2b k=50 recall (150) | 100 | 100 | Coverage 1.000 |
| Indefinite-LD null FP (300 loci, -0.02..-0.50) | 0 | 0 | Exact Weyl 1.0 bound; TP 270 to 270 |
| Mixed isolated-variant ECE (500 loci) | 0.126 | 0.126 | 0.1256 to 0.1255; 0/100 null FP |
| Both-orders paired-role coloc null FP (100 pairs) | 0 | 0 | Max swap diff 1.08e-19 |

![APSIDAL colocalization, real GWAS robustness, and V2G linking](figures/fig2_coloc_real_gwas.png)

### Colocalization, Multi-Ancestry, and External V2G (v2 Split & K562)

| Task / Metric | APSIDAL 0.8.0 | APSIDAL 0.7.0 | coloc.abf 5.2.3 | coloc.susie 5.2.3 |
|---|---:|---:|---:|---:|
| Balanced H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| Multi-signal K=2 vs K=2 AUROC (H4 TPR) | 1.000 (1.000) | 1.000 (1.000) | 0.827 (0.267) | 1.000 (0.933) |
| Sample overlap rho=0.5 H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| Out-of-sample LD H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 0.804 (0.650) |
| 4-trait exact cluster accuracy | 1.000 | 1.000 | — | — |
| EB prior shift pi4 sparse to dense | 0.060 to 0.635 | 0.060 to 0.635 | — | — |

On `dev_odd`, OOS colocalization `S7d` holds 1.000 (`blind_even` 0.970, `blind_v2` 1.000); 3-vs-3 colocalization (40 seeds) gives 0/40 FP at r=0.44 and r=0.72. Open CRISPRi K562 holds 0.435 (distance-only), 0.519 (with chromatin), and 0.468 (all-genes chromatin; Fulco 2019: 0.472).

On v2 multi-ancestry loci (EUR, AFR, EAS), APSIDAL 0.8.0 achieves 0.978 coverage and 0.847 AUPRC; masked EAS/AFR recovery is 17/18 each. Informative annotations add +0.130 AUPRC while shuffled annotations correlate at 1.0000.

### Real Public GWAS and GTEx v8 Validation (1000G N=503 LD)

We evaluated GLGC lipids (N up to 1,320,016), rheumatoid arthritis (N=97,173), coronary artery disease (N=1,165,690), height (N=1,597,374), type 1 diabetes (N=457,695), and ulcerative colitis (N=417,932) paired with 1000 Genomes EUR LD (N=503) and GTEx v8 eQTLs (45 non-CAD loci plus 4 CAD loci).

| Split / Method | Median CS / Locus | Gold-Variant Recall | V2G Top-1 | V2G Top-3 | Real Null FPR |
|---|---:|---:|---:|---:|---:|
| v2 split (16 loci, 62 nulls) — **APSIDAL 0.8.0** | 1.0 | 0.500 | 0.813 | 1.000 | 0.000 |
| v2 split — APSIDAL 0.7.0 | 1.0 | 0.500 | 0.813 | 1.000 | 0.000 |
| v2 split — SuSiE-RSS 0.14.2 / + est_s | 5.5 / 5.5 | 0.500 / 0.667 | — | — | 0.000 |
| v2 split — Nearest TSS | — | — | 0.563 | 0.875 | — |
| Even reg (15 loci, 31 nulls) — **APSIDAL 0.8.0** | 1.0 | 0.727 | 0.933 | 1.000 | 0.000 |
| Even reg — APSIDAL 0.7.0 | 1.0 | 0.727 | 0.933 | 1.000 | 0.000 |
| Even reg — SuSiE-RSS 0.14.2 / + est_s | 8.0 / 9.0 | 0.455 / 0.545 | — | — | 0.000 |
| Even reg — Nearest TSS | — | — | 0.933 | 1.000 | — |
| Odd dev (14 loci, 24 nulls) — **APSIDAL 0.8.0** | 1.0 | 1.000 | 0.929 | 1.000 | 0.000 |
| Odd dev — APSIDAL 0.7.0 | 1.0 | 1.000 | 0.929 | 1.000 | 0.000 |
| Odd dev — SuSiE-RSS 0.14.2 / + est_s | 6.5 / 9.0 | 0.700 / 0.900 | — | — | 0.000 |
| Odd dev — Nearest TSS | — | — | 0.714 | 0.929 | — |

Across all 117 real GWAS null blocks, APSIDAL 0.8.0 flags 0 loci (0.000 FPR). Pooled V2G holds Top-1 40/45 (0.889) and Top-3 45/45 (1.000). On Open Targets L2G (436 loci), Top-1 stays 304/436 (0.697) and pooled AUPRC stays 0.720.

Adding GLGC East Asian and African cohorts places 11/15 validated variants in a CS jointly (13/15 EUR alone), sharpening SORT1 (0.263 to 0.998, CS 5 to 1), HMGCR (0.943 to 0.999), and HNF1A (0.696 to 0.823).

### Cold-Cache Runtime Scaling (8 CPU Threads, Paired Same-Container)

Runs compare live v0.7.0 and v0.8.0 in fresh child subprocesses with cleared caches and no bytecode cache (`-B`). Both real 1000G rows and 50,000-variant matrix-free rows report 3x paired means (all 3 runs retained). Peak RSS is read directly from `/proc/self/status` `VmHWM`.

| Benchmark Locus (Runs) | v0.7.0 | APSIDAL 0.8.0 | Ratio | Peak RSS (VmHWM) |
|---|---:|---:|---:|---:|
| Locus p=542 (3x mean) | 0.075 s | 0.084 s | 1.132x | — |
| Locus p=1500 (3x mean) | 0.460 s | 0.420 s | 0.913x | — |
| Locus p=3000 (3x mean) | 2.013 s | 2.022 s | 1.005x | 520.2 MiB |
| FactoredLD 50,000 n=250 (3x paired) | 1.036 s | 0.985 s | 0.951x | 716.9 MiB |
| FactoredLD 50,000 n=2,504 (3x paired) | 12.464 s | 12.075 s | 0.969x | 4169.2 MiB |
| Sparse banded 50,000 bw=10 (3x paired) | 13.379 s | 12.962 s | 0.969x | 841.2 MiB |

Peak RSS holds steady at 520.2 MiB (p=3,000) and 1001.5 MiB (p=5,000 AR(1), 7.06 s cold, 0.86 s warm). Full 1,073-case suites (v3 to v7, 3x interleaved on 8 cores) run 0.921x to 1.043x vs v0.7.0 (mean 0.963x).

Order-invariant `link_genes()` (21x paired medians, 1 thread) runs 46.88 ms matrix GRN (vs 45.16 ms) and 44.67 ms DF GRN (vs 45.72 ms).

## Honest Limitations

- **2-SNP adjacent OOS spikes & coloc inflation:** Paired 1-SNP spikes stay 0/380 (weak |z|=5 spikes can trigger), matched 2-SNP spikes move 34 to 35/240, and OOS same-sign 2-SNP stay 98/120. Under 2.5x inflation, `s2_bg` trades z=5 power (4/24; z=7: 21/24) for 8/500 nulls; a 12-SD shared outlier mode gives rho 0.49 (0/20 H4).
- **ELBO scope & low-rank recall:** Strict gated ELBO holds on dense and full-rank `FactoredLD` (low-rank `FactoredLD` near-span z and truncated sparse s > 0 remain approximations). Fisher-orthogonal shrink cuts low-rank recall (271 to 110/480 projectors; 135 to 21/200 few-haplotype 12-SNP) and adds a small tau2=0 step.
- **Sealed-tier status & single-locus scope:** No new sealed-tier gain claims are made beyond v0.5.0 (0 new sealed runs). Debiased `R_eff` applies to single-locus `finemap()` only; `finemap_multi_ancestry()` and `coloc_multi()` require dense LD; `link_genes()` with `snp_pp_h4`-based `eqtl_coloc` varies with `coverage` (0.056 diff at 0.50 vs 0.95; 0.0 without `eqtl_coloc`).
- **Window-global noise covariance & isolated variants:** Joining two distinct-chromosome blocks shares one noise fit (G2 drops 14/47 CSs, unchanged from v0.7.0 and down from 18 in v0.4.0; 0 false null sets). One-sided hidden-tag tests still report monomorphic tags as singletons under mismatched LD (38/40 C3a, 38/40 C3b).
- **Large-locus adaptive sparse solver:** Default `max_rank=None` uses free RAM (pass `max_rank` for fixed runs). Above 2,828 coupled variants, `flat_spectrum` stops at rank 64 on flat bands (1.11 s at p=10,000; 12.96 s at p=50,000), while real 1000G sparse LD matches dense (1.07e-7 at p=3,300).
- **Open constant cliffs & V2G empirical weights:** 19 open sensitive-cliff rows (added Row #19 Fisher-orthogonal 0.5 factor; `_multi.py` 1e-6 lowers tiny-ancestry recall at >= 5,000:1; incl. V2G 10 kb, 0.75, 3.5, 1.2) plus 3 declared priors are in [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md).

See [METHOD.md](METHOD.md) for exact equations, [CHANGELOG.md](CHANGELOG.md) for the complete tradeoff list, and [CLAIM.md](CLAIM.md) for verified contracts and split provenance.

## License

Apache-2.0. Copyright 2026 Alexander Tarashansky, OpenEvidence.
