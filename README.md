# APSIDAL

**Zero-tuning-knob statistical fine-mapping, empirical-Bayes multi-trait colocalization, and variant-to-gene linking built for mismatched LD.**

APSIDAL replaces brittle out-of-sample fine-mapping and fixed-prior colocalization pipelines with a single continuous spectral-Bayesian engine. It runs on CPU via NumPy, SciPy, and an optional portable C++20 accelerator, with optional PyTorch CUDA eigendecomposition for large loci.

![APSIDAL fine-mapping robustness, null calibration, and scaling](figures/fig1_finemap_robustness.png)

## Why APSIDAL

Out-of-sample LD references, allele flips, and polygenic backgrounds routinely cause summary-statistic fine-mappers to emit spurious credible sets. Fixed-cap solvers also miss loci with more than 10 causal signals, and fixed-prior colocalization shifts posteriors whenever the user changes a guessed prior.

- **Fractional-spectral LD-mismatch model:** Fits a four-component spectral noise covariance combining in-sample LD, isotropic mismatch, a square-root LD drift term, and an infinitesimal polygenic term without capping the number of causal signals.
- **Nullspace rotation invariance:** Peels off isolated variants as canonical basis vectors and pools coupled nullspace energy so results stay invariant to eigenbasis rotation, BLAS thread count, and variant ordering.
- **Continuous allele-flip and outlier repair:** Model-averages sequential leave-one-out flip and outlier corrections against the raw z-scores using an exact-Jacobian Bayes factor, reporting per-variant flip and outlier probabilities.
- **Empirical-Bayes multi-trait colocalization:** Learns hypothesis priors jointly across locus pairs via EM, estimates sample overlap directly from whitened spectral residuals, and integrates over all off-diagonal variant pairs for loci up to 2,048 variants.
- **Self-shrinking functional priors and V2G linking:** Learns annotation weights via L-BFGS-B MacKay ARD with Laplace model averaging, collapsing cleanly to uniform on uninformative features, and accepts optional inputs from INTAGLIO, nomos, and Isocline.

## Installation

```bash
pip install .
```

Optional extras install PyTorch CUDA support, plotting dependencies, or the test toolchain. To skip compiling the optional C++20 accelerator and use the exact NumPy backend, set `APSIDAL_PURE_PYTHON=1`.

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

All results below are read verbatim from [benchmarks/numbers.json](benchmarks/numbers.json) on real 1000 Genomes 30x GRCh38 unrelated LD blocks (2,504 individuals, 487 to 550 variants per locus, MHC excluded).

Chromosomes were split into odd development blocks (33 loci, 1,073 cases) and held-out even-chromosome blocks (33 loci, 1,073 cases), alongside 30 canonical GWAS loci and 55 real GWAS null blocks.

### Blind Held-Out Fine-Mapping (Even Chromosomes, 1,073 Cases)

Methods were evaluated on never-seen even-chromosome loci at their published defaults. FINEMAP v1.4.2 was evaluated on the first 15 loci per suite (up to 5 causals, or 10 on the 12-causal suite) due to runtime.

| Method | Matched AUPRC | Matched Cov | K=12 Recall | OOS Cov | OOS AUPRC | Cross-Anc Cov | Corrupt Cov | Null Mean FPR | Polygenic FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **APSIDAL 0.1.0** | 0.534 | 1.000 | 0.667 | 0.905 | 0.199 | 0.636 | 0.897 | 0.007 | 0.020 |
| SuSiE-RSS 0.14.2 (L=10) | 0.523 | 0.931 | 0.617 | 0.149 | 0.047 | 0.070 | 0.075 | 0.163 | 0.980 |
| SuSiE-RSS + estimate_s_rss | 0.523 | 0.931 | 0.611 | 0.231 | 0.098 | 0.105 | 0.120 | 0.163 | 0.980 |
| SuSiE-RSS + kriging QC + est_s | 0.523 | 0.931 | 0.611 | 0.242 | 0.109 | 0.099 | 0.201 | 0.163 | 0.980 |
| FINEMAP 1.4.2 (15/suite) | 0.605 | 1.000 | 0.678 | 0.241 | 0.083 | 0.081 | 0.080 | 0.378 | 0.933 |

On the odd-chromosome development split, APSIDAL achieved 0.494 matched AUPRC (0.981 coverage), 0.789 recall on 12-causal loci, 0.917 OOS coverage, 0.765 cross-ancestry coverage, 0.950 corrupt coverage (0.998 flip AUROC), and 0.007 mean null FPR.

Note that SuSiE-RSS's 0.163 mean null FPR on blind even is 0.000 on five of the six null regimes and 0.980 solely on the polygenic null.

CARMA 1.0 was evaluated on the development split (8 loci per suite, 10 CPU threads, 707.95 s for 56 loci), reaching 0.462 matched coverage, 0.200 split-half OOS coverage, 0.050 cross-ancestry coverage, and 1.000 polygenic null FPR.

![APSIDAL colocalization, real GWAS robustness, and multi-ancestry resolution](figures/fig2_coloc_real_gwas.png)

### Colocalization, Multi-Ancestry, and Functional Priors (Blind Even)

| Task / Metric | APSIDAL 0.1.0 | coloc.abf 5.2.3 | coloc.susie 5.2.3 |
|---|---:|---:|---:|
| Balanced H3 vs H4 AUROC (FPR) | 0.995 (0.050) | 1.000 (0.050) | 1.000 (0.050) |
| Multi-signal K=2 vs K=2 AUROC (H4 TPR) | 1.000 (1.000) | 0.858 (0.400) | 1.000 (1.000) |
| Sample overlap rho=0.5 H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| Out-of-sample LD H3 vs H4 AUROC (FPR) | 0.903 (0.300) | 0.973 (0.050) | 0.800 (0.550) |
| 4-trait exact cluster accuracy | 1.000 | — | — |
| EB prior shift pi4 sparse to dense | 0.061 to 0.640 | — | — |

On multi-ancestry blind loci (EUR, AFR, and EAS jointly), APSIDAL achieves 0.978 coverage, 0.978 power, and 0.849 AUPRC, shrinking mean credible-set size to 0.431x of EUR alone (mean 6.8 variants).

On blind functional annotations, informative features raise AUPRC by +0.174 (0.450 to 0.624, learned binary weight 2.479 vs true 2.7). Shuffled null annotations give 1.0000 PIP correlation and -0.0002 AUPRC drop.

### Real Public GWAS and GTEx v8 Validation (1000G N=503 LD)

We evaluated GLGC lipids (N up to 1,320,016), rheumatoid arthritis (N=97,173), and held-out coronary artery disease (GCST90132314, N=1,165,690) paired with out-of-sample 1000 Genomes EUR LD (N=503).

| Split / Method | Median CS / Locus | Mean CS / Locus | Gold-Variant Recall | Real Null FPR |
|---|---:|---:|---:|---:|
| Blind even (15 loci, 31 nulls) — **APSIDAL 0.1.0** | 1.0 | 1.47 | 0.727 | 0.000 |
| Blind even — SuSiE-RSS 0.14.2 (L=10) | 8.0 | 7.80 | 0.455 | 0.000 |
| Blind even — SuSiE-RSS + estimate_s_rss | 9.0 | 8.60 | 0.545 | 0.000 |
| Dev odd (14 non-CAD loci, 24 nulls) — **APSIDAL 0.1.0** | 1.0 | 1.36 | 0.800 | 0.000 |
| Dev odd — SuSiE-RSS 0.14.2 (L=10) | 6.5 | 6.71 | 0.700 | 0.000 |
| Dev odd — SuSiE-RSS + estimate_s_rss | 9.0 | 8.36 | 0.900 | 0.000 |

On the 4 held-out CAD loci, APSIDAL recovered 3 of 3 pre-registered gold-standard variants (9p21 was excluded by a pre-run manifest flag and had PIP 0.004) (PHACTR1 rs9349379 with PIP 1.000 in a 1-variant CS, LPA rs10455872, and SH2B3 rs3184504) and ranked 3 of 4 causal genes first (all 4 in the top 2).

Across all 55 real GWAS null blocks combined (24 odd, 31 even), APSIDAL and both SuSiE-RSS baselines emitted 0 false credible sets (0.000 FPR).

Adding GLGC East Asian (N=146,492) and African (N=99,432) cohorts in `finemap_multi_ancestry` sharpened SORT1 rs12740374 from PIP 0.265 (4-variant CS) to 0.995 (1-variant CS), with gains at HMGCR (0.762 to 0.982), APOE (0.500 to 0.947), APOB (0.020 to 0.736), and HNF1A (0.543 to 0.941), while ANGPTL3 shrank from 147 to 24 variants.

Across all 15 validated lipid variants, EUR alone placed 11 of 15 inside a credible set versus 9 of 15 jointly (gaining APOB, losing ABCG8, LPL, and CETP; TM6SF2 fell from 0.629 to 0.402).

### Cold-Cache Runtime Scaling

Single-locus wall-clock seconds on real 1000 Genomes LD blocks with cleared eigendecomposition caches and matching 8 CPU threads (x86_64 Linux) versus an NVIDIA H100 80GB HBM3 GPU for CUDA float64 `eigh`.

| Locus Size (p) | Hardware | APSIDAL 0.1.0 | SuSiE-RSS 0.14.2 | SuSiE-RSS + est_s | Max PIP Diff (CPU vs GPU) |
|---:|---|---:|---:|---:|---:|
| 550 | CPU (8 threads) | 0.166 s | 0.208 s | 0.222 s | 9.94e-11 |
| 550 | NVIDIA H100 80GB GPU | 0.135 s | — | — | 9.94e-11 |
| 2,000 | CPU (8 threads) | 0.931 s | 1.476 s | 2.116 s | 3.75e-11 |
| 2,000 | NVIDIA H100 80GB GPU | 0.428 s | — | — | 3.75e-11 |
| 3,000 | CPU (8 threads) | 2.242 s | 2.685 s | 3.161 s | 1.50e-13 |
| 3,000 | NVIDIA H100 80GB GPU | 1.079 s | — | — | 1.50e-13 |

## Honest Limitations

- **Cross-continental single-ancestry LD mismatch:** On blind even chromosomes with single-ancestry mismatched continental LD (EUR vs AFR or EAS), APSIDAL coverage is 0.636 (14 of 22 CSs), failing the frozen 0.72 blind cross-ancestry gate (verdict REJECT on 1 of 16 gates; 15 of 16 passed). Although far above incumbents (0.070 to 0.105), it sits below the nominal 0.95 target. Use `finemap_multi_ancestry` with ancestry-matched LD whenever possible.
- **Out-of-sample colocalization calibration:** Under shared out-of-sample LD mismatch, APSIDAL ranks H3 vs H4 strongly (AUROC 0.903 blind, 0.980 dev) but retains a 0.300 false-H4 rate at threshold 0.5 (versus 0.550 to 0.800 for coloc.susie; single-signal coloc.abf achieves 0.973 AUROC and 0.050 false-H4 on blind OOS LD).
- **Fixed V2G weights:** `link_genes` uses fixed literature-informed channel weights; on the 15 canonical blind even-chromosome loci, nearest-TSS ranked 0.933 top-1 versus 0.800 for APSIDAL (on dev odd APSIDAL led 0.857 vs 0.714 top-1 and 1.000 vs 0.929 top-3; on blind even both reached 1.000 top-3).
- **Causal density and minimum locus size:** APSIDAL has no fixed L=10 cap, but if sparse causal variants exceed roughly 3 to 5 percent of a locus (exact-identity LD exempt) the infinitesimal term can absorb them as polygenic background. Use windows of at least 20 variants (`p >= 20`).
- **Severe mismatch abstention and locus size:** Under heavy LD mismatch, APSIDAL favors abstention over spurious CSs (for example, 0 CSs at CTLA4 in RA). Dense float64 eigendecomposition scales as O(p^3); partition regions larger than roughly 5,000 to 10,000 variants into LD blocks.
- **Multi-ancestry real-cohort shifts:** With small 1000G panels across three ancestries, complex multi-allelic loci (CETP, LIPC, LDLR, LPL, ABCG8, TM6SF2) can shift posterior mass onto alternate high-LD tag variants (11 of 15 in CS for EUR alone vs 9 of 15 jointly).

See [METHOD.md](METHOD.md) for the exact equations and complete internal constant audit, and [CLAIM.md](CLAIM.md) for verified contracts and the trusted computing base.

## License

Apache-2.0. Copyright 2026 Alexander Tarashansky, OpenEvidence.
