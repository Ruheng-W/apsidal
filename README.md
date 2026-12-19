# APSIDAL

**Zero-tuning-knob statistical fine-mapping, empirical-Bayes multi-trait colocalization, and variant-to-gene linking built for mismatched LD.**

APSIDAL replaces brittle out-of-sample fine-mapping and fixed-prior colocalization pipelines with a single continuous spectral-Bayesian engine. It runs on CPU via NumPy, SciPy, and an optional portable C++20 accelerator, with optional PyTorch CUDA eigendecomposition for large loci.

![APSIDAL fine-mapping robustness, null calibration, and scaling](figures/fig1_finemap_robustness.png)

## Why APSIDAL

Out-of-sample LD references, allele flips, and polygenic backgrounds routinely cause summary-statistic fine-mappers to emit spurious credible sets. Fixed-cap solvers also miss loci with more than 10 causal signals, and fixed-prior colocalization shifts posteriors whenever a guessed prior changes.

- **Three-component spectral LD-mismatch model:** Fits an exact spectral noise covariance combining in-sample LD, isotropic mismatch, and an infinitesimal polygenic term without capping the number of causal signals, plus exchangeable unobserved-LD variance for monomorphic reference variants.
- **Nullspace rotation invariance:** Peels off isolated variants as canonical basis vectors and pools coupled nullspace energy so results stay invariant to eigenbasis rotation, BLAS thread count, and variant ordering.
- **Continuous allele-flip and outlier repair:** Model-averages sequential leave-one-out flip and outlier corrections against the raw z-scores using an exact-Jacobian Bayes factor, reporting per-variant flip and outlier probabilities.
- **Conditional-marginal empirical-Bayes colocalization:** Uses conditional residuals without inverting mismatched LD, uses scale- and sign-invariant mismatch-attenuated overlap estimation, learns hypothesis priors jointly via EM, and adjusts standalone colocalization for multi-pair multiplicity.
- **Self-shrinking functional priors and V2G linking:** Learns annotation weights via L-BFGS-B MacKay ARD with Laplace model averaging, collapsing cleanly to uniform on uninformative features, and links genes using length-normalized gene-body priors plus optional inputs from INTAGLIO, nomos, and Isocline.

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

All numbers below are read verbatim from [benchmarks/numbers.json](benchmarks/numbers.json) on real 1000 Genomes 30x GRCh38 unrelated LD blocks (2,504 individuals, 487 to 550 variants per locus, MHC excluded). Verify the JSON with `python3 benchmarks/verify_numbers.py`.

Evaluation spans three disjoint splits of 1,073 cases each: odd development chromosomes (33 loci), even regression chromosomes (33 loci), and a held-out blind_v2 split (41 disjoint loci frozen before 0.2.0 code changes; re-evaluated after pre-release verification fixes, see CLAIM.md), plus 46 canonical GWAS loci (45 in the table below plus CDKN2B at 9p21) and 117 real GWAS null blocks (pre-filtered to max |z| < 3.5).

### Held-Out blind_v2 Fine-Mapping (1,073 Cases, 41 Loci)

FINEMAP 1.4.2 was evaluated on the first 15 loci per suite due to runtime. All other methods ran on all 1,073 cases.

| Method | Matched AUPRC | Matched Cov | K=12 Recall | OOS Cov | OOS AUPRC | Cross-Anc Cov | Corrupt Cov | Null Mean FPR | Polygenic FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **APSIDAL 0.2.0** | 0.461 | 0.969 | 0.756 | 0.944 | 0.190 | 0.889 | 0.968 | 0.000 | 0.000 |
| APSIDAL 0.1.0 | 0.456 | 0.968 | 0.767 | 0.939 | 0.246 | 0.737 | 0.967 | 0.000 | 0.000 |
| SuSiE-RSS 0.14.2 (L=10) | 0.448 | 0.887 | 0.594 | 0.138 | 0.058 | 0.069 | 0.128 | 0.163 | 0.960 |
| SuSiE-RSS + estimate_s_rss | 0.448 | 0.887 | 0.611 | 0.210 | 0.113 | 0.083 | 0.102 | 0.167 | 0.960 |
| SuSiE-RSS + kriging QC + est_s | 0.448 | 0.887 | 0.611 | 0.212 | 0.115 | 0.085 | 0.181 | 0.160 | 0.960 |
| FINEMAP 1.4.2 (15/suite) | 0.453 | 0.944 | 0.667 | 0.268 | 0.113 | 0.107 | 0.095 | 0.389 | 0.800 |

On the odd-chromosome split, cross-ancestry coverage rose from 0.765 (0.1.0) to 0.923 (0.2.0), while the composite metric shifted from 0.654 to 0.643 and polygenic-null FPR moved from 0.020 to 0.040. On the even-chromosome split, cross-ancestry coverage rose from 0.636 to 0.833, with matched coverage 1.000, AUPRC 0.536, and polygenic-null FPR 0.020.

CARMA 1.0 was evaluated on the odd development split (8 loci per suite, 10 CPU threads, 707.95 s for 56 loci), reaching 0.462 matched coverage, 0.200 split-half OOS coverage, 0.050 cross-ancestry coverage, and 1.000 polygenic null FPR.

![APSIDAL colocalization, real GWAS robustness, and V2G linking](figures/fig2_coloc_real_gwas.png)

### Colocalization, Multi-Ancestry, and Functional Priors (blind_v2)

| Task / Metric | APSIDAL 0.2.0 | APSIDAL 0.1.0 | coloc.abf 5.2.3 | coloc.susie 5.2.3 |
|---|---:|---:|---:|---:|
| Balanced H3 vs H4 AUROC (FPR; H4 TPR 0.950 vs 1.000 in 0.1.0) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| Multi-signal K=2 vs K=2 AUROC (H4 TPR) | 1.000 (1.000) | 1.000 (1.000) | 0.827 (0.267) | 1.000 (0.933) |
| Sample overlap rho=0.5 H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| Out-of-sample LD H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 0.983 (0.250) | 1.000 (0.000) | 0.804 (0.650) |
| 4-trait exact cluster accuracy | 1.000 | 1.000 | — | — |
| EB prior shift pi4 sparse to dense | 0.058 to 0.629 | 0.057 to 0.629 | — | — |

On the odd split, out-of-sample colocalization reached 0.978 AUROC and 0.100 FPR (matching coloc.abf 0.100 FPR, AUROC 1.000); on the even split, it improved from 0.903 AUROC and 0.300 FPR in 0.1.0 to 0.963 AUROC and 0.050 FPR in 0.2.0 (matching coloc.abf 0.050 FPR, AUROC 0.973).

At z=10 in standalone 3-vs-3 stress tests (40 seeds), false colocalization is 0 of 40 at r=0.44 and r=0.72 (40 of 40 shared-1 TP); weaker signals (z=6) or tighter LD (r=0.85) show higher false rates.

On blind_v2 multi-ancestry loci (EUR, AFR, and EAS jointly), APSIDAL 0.2.0 achieves 0.978 coverage, 0.978 power, and 0.848 AUPRC, shrinking median credible-set size from 4.0 to 1.0 variants. Informative functional annotations raise AUPRC by +0.126 (0.586 to 0.712), while shuffled null annotations give 1.0000 PIP correlation.

### Real Public GWAS and GTEx v8 Validation (1000G N=503 LD)

We evaluated GLGC lipids (N up to 1,320,016), rheumatoid arthritis (N=97,173), coronary artery disease (N=1,165,690), height (N=1,597,374), type 1 diabetes (N=457,695), and ulcerative colitis (N=417,932) paired with 1000 Genomes EUR LD (N=503) and GTEx v8 eQTLs.

| Split / Method | Median CS / Locus | Gold-Variant Recall | V2G Top-1 | V2G Top-3 | Real Null FPR |
|---|---:|---:|---:|---:|---:|
| blind_v2 (16 loci, 62 nulls) — **APSIDAL 0.2.0** | 1.0 | 0.500 | 0.688 | 1.000 | 0.000 |
| blind_v2 — SuSiE-RSS 0.14.2 (L=10) | 5.5 | 0.500 | — | — | 0.000 |
| blind_v2 — SuSiE-RSS + estimate_s_rss | 5.5 | 0.667 | — | — | 0.000 |
| blind_v2 — Nearest TSS | — | — | 0.563 | 0.875 | — |
| blind_even (15 loci, 31 nulls) — **APSIDAL 0.2.0** | 1.0 | 0.818 | 0.933 | 1.000 | 0.000 |
| blind_even — SuSiE-RSS 0.14.2 / + est_s | 8.0 / 9.0 | 0.455 / 0.545 | — | — | 0.000 |
| blind_even — Nearest TSS | — | — | 0.933 | 1.000 | — |
| odd-chr (14 loci, 24 nulls) — **APSIDAL 0.2.0** | 1.0 | 0.900 | 0.929 | 0.929 | 0.000 |
| odd-chr — SuSiE-RSS 0.14.2 / + est_s | 6.5 / 9.0 | 0.700 / 0.900 | — | — | 0.000 |
| odd-chr — Nearest TSS | — | — | 0.714 | 0.929 | — |

On blind_v2, APSIDAL resolved GDF5 rs143384 (height, PIP 1.000, 1-variant CS), NOS3 rs3918226 (CAD, PIP 1.000, 1-variant CS, rank 1), and INS rs689 (type 1 diabetes, 2-variant CS, rank 1), while abstaining on weaker IL2RA (max |z| 5.5) and CARD9 (max |z| 4.9) signals and emitting a 1-variant CS at APOA5 that excluded the registered gold variant (PIP 0.000).

Across all 117 real GWAS null blocks combined, APSIDAL and both SuSiE-RSS baselines flagged 0 loci (0.000 FPR).

Adding GLGC East Asian and African cohorts in `finemap_multi_ancestry` sharpened SORT1 rs12740374 (0.354 to 0.995, CS 4 to 1), HMGCR (0.760 to 0.982), APOE (0.500 to 0.947), APOB (0.500 to 0.736), and HNF1A (0.740 to 0.941). Across all 15 validated lipid variants, EUR alone placed 13 of 15 in a credible set versus 9 of 15 jointly.

### Cold-Cache Runtime Scaling

Single-locus wall-clock seconds on real 1000 Genomes LD blocks with cleared eigendecomposition caches and matching 8 CPU threads (x86_64 Linux) versus an NVIDIA H100 80GB HBM3 GPU for CUDA float64 `eigh`.

| Locus Size (p) | Hardware | APSIDAL 0.2.0 | SuSiE-RSS 0.14.2 | SuSiE-RSS + est_s | Max PIP Diff (CPU vs GPU) |
|---:|---|---:|---:|---:|---:|
| 550 | CPU (8 threads) | 0.182 s | 0.208 s | 0.222 s | 8.98e-14 |
| 550 | NVIDIA H100 80GB GPU | 0.241 s | — | — | 8.98e-14 |
| 2,000 | CPU (8 threads) | 1.316 s | 1.476 s | 2.116 s | 8.55e-14 |
| 2,000 | NVIDIA H100 80GB GPU | 0.963 s | — | — | 8.55e-14 |
| 3,000 | CPU (8 threads) | 2.356 s | 2.685 s | 3.161 s | 1.33e-13 |
| 3,000 | NVIDIA H100 80GB GPU | 1.276 s | — | — | 1.33e-13 |

At p=5,000 on 8 CPU threads, the 2-slot cache floor prevents self-eviction: `finemap` runs in 8.98 s (1 eigendecomposition), same-LD `coloc` in 2.35 s (0 extra), 3-trait `coloc_multi` in 5.38 s (0 extra), and two-LD `coloc(R1, R2)` in 19.79 s (2 eigendecompositions).

## Honest Limitations

- **Power-vs-coverage tradeoff:** Removing the square-root term raised coverage near nominal, but lowered out-of-sample power (0.522 to 0.389 on blind_v2; 0.500 to 0.456 even) and cross-ancestry power (0.209 to 0.119 blind_v2; 0.224 to 0.164 even; 0.194 to 0.179 odd). Prefer `finemap_multi_ancestry` across ancestries.
- **Causal density and minimum locus size:** APSIDAL has no fixed L=10 cap, but if sparse causal variants exceed roughly 3 to 5 percent of a locus at strong z=10 (or ~2.4 percent at weaker z=6; exact-identity LD exempt) the infinitesimal term can absorb them as polygenic background. Use windows of at least 20 variants (`p >= 20`).
- **Monomorphic reference variants:** Under mismatched LD, variants absent in the reference panel receive exchangeable unobserved-LD variance, which eliminates spurious singleton tags but can downweight a true causal variant that is monomorphic in the reference panel.
- **Unit-variance `coloc` assumption and fixed V2G weights:** Conditional-marginal colocalization assumes input z-scores are marginally unit-variance (like coloc.abf). `link_genes` uses fixed channel weights with length-normalized gene-body scaling rather than joint EM over gold-standard cohorts.
- **Multi-ancestry real-cohort shifts and locus size:** With small 1000G panels across three ancestries, complex multi-allelic loci (CETP, LIPC, LDLR, LPL, ABCG8, TM6SF2) can shift mass onto alternate high-LD tag variants (13 of 15 in CS for EUR alone vs 9 of 15 jointly). Dense float64 `eigh` scales as O(p^3); partition regions larger than 5,000 to 10,000 variants.

See [METHOD.md](METHOD.md) for exact equations and the complete internal constant audit, and [CLAIM.md](CLAIM.md) for verified contracts and split provenance.

## License

Apache-2.0. Copyright 2026 Alexander Tarashansky, OpenEvidence.
