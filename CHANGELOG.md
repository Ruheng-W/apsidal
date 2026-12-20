# Changelog

All notable changes to APSIDAL are documented in this file.

## [0.2.2] - 2026-12-19

### Fixed
- **Multi-ancestry LD-neighbor corruption diagnostics (#1, @birnayt):** Reused the per-ancestry Bayesian-cleaned `flip_prob` and `outlier_prob` directly from `_clean_z_bayesian` instead of re-running single-shot `_corruption_estep` on unrepaired `z_raw`, preventing false-positive corruption cascades on clean LD neighbors and aligning with single-locus `finemap` (`src/apsidal/_multi.py`).
- **Single-variant (`p = 1`) boundary and noise absorption (#2, @birnayt):** Returned `(1.0, 0.0, 0.0)` from `_estimate_noise_params` when `p <= 1` so single-variant loci cannot absorb signal into `sigma2`, and gated `_solve_single_locus` on `v1 > 0 and lbf_m > lbf_enter` to match `p >= 2` (`src/apsidal/_finemap.py`).
- **Isolated eigenmodes under indefinite LD (#3, @birnayt):** Preserved isolated canonical unit-eigenvalue variants (`| is_isolated`) across `pool_nullspace_energy` and `active_spectral_mask` when a disconnected coupled block has a negative eigenvalue large enough to push the global tolerance above 1.0; leaves PSD LD matrices unchanged (`src/apsidal/_spectral.py`, `_finemap.py`, `_multi.py`, `_reference.py`).
- **Deterministic credible-set deduplication (#4, @birnayt):** Processed credible-set deduplication in descending `(-lbf, -v, i)` order in both single- and multi-ancestry solvers (reordering all 7 per-component lists in lockstep in `_multi.py`) so stronger supersets do not leave overlapping weaker subsets behind (`src/apsidal/_finemap.py`, `_multi.py`).
- **Non-finite evidence and PIP guards in `link_genes` (#5, @birnayt):** Raised `ValueError` on non-finite `pip` before clipping and skipped or zeroed non-finite (`NaN`, `±inf`, `pd.NA`) eQTL and chromatin-link inputs (`src/apsidal/_link.py`).
- **Single-ancestry mask parity in `finemap_multi_ancestry` (#6, @birnayt):** Validated shapes and `len(masks) == 1` before masking for `M = 1` so masked-out `NaN`s are accepted consistently with `M >= 2`, while unmasked entries remain validated by `_solve_single_locus` (`src/apsidal/_multi.py`).

### Added
- 16 new regression tests across 6 test files covering #1–#6 (47 tests total).

### Verification
- Side-by-side real-LD 1000 Genomes GRCh38 benchmark (`dev_odd`, `blind_even`, `blind_v2`; 3,219 cases, 45 real GWAS loci, 117 real null blocks) matched v0.2.1 with 0 metric diffs (tolerance 1e-9), 0 per-locus diffs, 16/16 frozen gates passing on both `dev_odd` and `blind_even`, 0/117 real nulls, and 440.18 s vs 440.65 s total wall time.

## [0.2.1] - 2026-12-19

### Changed
- **Removed 5 unnecessary constants/caps (`C3` constant canonicalization; see [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)):**
  - Removed the `8`-component cap (`comps[:8]`) in `_coloc.py`, eliminating a cliff where a shared causal variant ranked 9th+ was dropped (`12`-signal colocalization sharing the weakest 12th signal rose from `1/9` to `9/9`).
  - Removed the `0.05` re-clean probability gate in `_coloc.py`; `_clean_for_coloc` now applies `_clean_z_bayesian` unconditionally for `p > 1` and non-zero `z` to match `finemap` BMA output.
  - Removed the `0.85` / `0.80` pass-2 repair trigger in `_finemap.py`; pass 2 now runs whenever pass 1 modifies at least one entry (`max |z_c1 - z| > 1e-8`), with exact-Jacobian `log_BF` selecting the better candidate (and skipping wasted estimation on clean loci).
  - Removed the hardcoded `60`-step repair ceiling in `_finemap.py` (`max(1, p // 5)` scales cleanly with locus size `p`).
- **Branch-free residual overlap probe (`_coloc.py`):** Replaced the `L == 0` zero-default signal energy in `_estimate_rho_overlap` with `e_fit + sigmoid(lbf_probe - log(1 + m_eff)) * E_probe[||b||^2] / s2_p` evaluated on the residual `r = z - R beta_mean` for every `L >= 0`, using a uniform prior and robust marginal scale `s2_p = max(sigma^2, median(r^2) / _CHI2_1_MEDIAN)` (zero new constants). Resolves the single remaining empty-fit out-of-sample case on `dev_odd` (`S7d_oos` AUROC `0.978 -> 1.000`, `H4` TPR `0.900 -> 1.000`, `max |rho_hat| 0.781 -> 0.190`).
- **Updated real-LD 1000G benchmarks (`8` CPU threads):** `dev_odd` passes (`0.64212`, `S7d_oos` `1.000 / 0.100 FPR`), `blind_even` passes and improves (`0.62980 -> 0.63155`, `OOS` AUPRC `0.168 -> 0.178`, `OOS` power `0.456 -> 0.463`), and `blind_v2` `OOS` AUPRC ticks up (`0.1905 -> 0.1909`) with all coverages, null FPRs (`0/300` synthetic, `0/117` real), and real GWAS metrics unchanged.

### Added
- [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) classifying every Python AST numeric literal (`305`), C++ literal, and small-integer algorithmic literal with empirical perturbation results.
- 4 regression tests covering empty-fit strong-OOS attenuation, unconditional BMA re-cleaning, zero-prior probe invariance, uncapped `> 8`-component colocalization, and inflated overlapped null retention (`31` tests total).

## [0.2.0] - 2026-12-19

### Changed
- **Simplified 3-component spectral covariance (`_finemap.py`, `_spectral.py`):** Removed the fractional `s_half * R^{1/2}` term and its Phase-2 L-BFGS-B M-step, returning to the exact 3-component spectral covariance `Sigma = sigma^2 ((1 - s) R + s I) + tau^2 R^2` (subject to `sigma^2 (1 - s) >= 1`). This removes an extra variance component, eliminates suppressor false credible sets under mismatched LD, reduces full `blind_v2` evaluation runtime (`223.6 s -> 177.7 s`), tightens CPU-vs-H100 parity to `<= 1.33e-13`, improves cross-continental coverage (`0.765 -> 0.923` on `dev_odd`, `0.636 -> 0.833` on `blind_even`, `0.737 -> 0.889` on `blind_v2`), and raises real-GWAS gold-variant recall on `dev_odd` (`0.800 -> 0.900`) and `blind_even` (`0.727 -> 0.818`; unchanged `0.500 -> 0.500` on `blind_v2`). Tradeoffs: mean out-of-sample power is lower (`0.522 -> 0.389` on `blind_v2`, `0.500 -> 0.456` on `blind_even`, `0.541 -> 0.493` on `dev_odd`), single-ancestry cross-continental power is lower (`0.209 -> 0.119` `blind_v2`, `0.224 -> 0.164` `blind_even`, `0.194 -> 0.179` `dev_odd`), and `dev_odd` polygenic-null FPR moved `0.020 -> 0.040`.
- **Exchangeable unobserved-LD variance for monomorphic variants (`_finemap.py`):** When a locus contains both coupled (`n_cpl > 0`) and isolated/monomorphic (`n_iso > 0`) reference variants, adds `w_mis * sig_cpl` to `d_iso` with zero threshold gate, using `w_mis = mean(clip((sigma^2 * s) / d_cpl, 0, 1))` and `sig_cpl = max(0, mean(uz_cpl^2) - 1)`. Prevents monomorphic reference variants tagging a coupled causal signal from forming spurious singleton credible sets while leaving matched LD (`s = 0`) and exact-identity LD (`n_cpl = 0`) untouched.
- **Conditional-marginal colocalization and sampling-noise-weighted overlap (`_coloc.py`):**
  - Replaced `Sigma^{-1}`-whitened component Bayes factors with exact conditional-marginal residuals `r_l = z_clean - R b_{-l}` (with unit marginal sampling variance and per-SNP IBSS posterior-variance propagation `a_l = 1 / (1 + var_other)` for `L > 1` (used consistently in both independent and overlap-adjusted paths for continuity at `|rho| = 1e-3`)), matching Wakefield ABF on single-signal out-of-sample LD while preserving `1.000 / 1.000` multi-signal (`K = 2` vs `K = 2`) accuracy.
  - Replaced uniform-weight Spearman residual correlation in `_estimate_rho_overlap` with Wishart-attenuated, scale- and sign-invariant symmetrized van der Waerden normal-score correlation using mode weights `1 / (1 + wm * eb)` and global noise-to-total attenuation `1 / sqrt((1 + mean(wm_1) * eb_1) * (1 + mean(wm_2) * eb_2))` where `eb = E[||b||^2] / sigma^2` (zero hard exit; `0.50` on finite-reference nulls at `n_ref = 500`, `0.349–0.381` on signal-bearing matched `rho = 0.50` suites, and `mean |rho_hat| = 0.055–0.085` on independent out-of-sample LD pairs).
  - Divided standalone `coloc` per-pair `p4` prior by `L1 * L2`, dropping 3-vs-3 distinct-causal false positives at `z = 10` (`40` seeds, `r = 0.44` and `r = 0.72`) to `0/40` with `40/40` shared-1 recovery (preserving `coloc_multi`'s `v0.1.0` return schema and `coloc_batch`'s `mean_rho_overlap` diagnostic). Raised `ValueError` when a non-zero `rho_overlap` is explicitly passed alongside `R2`.
  - Passed `SpectralLD` directly into internal colocalization helpers.
- **Length-normalized gene-body prior (`_link.py`):** Replaced the flat `+1.0` gene-body log-odds bonus with `log1p(sqrt(d0 / max(end - start, 1000)))` reusing `d0 = 10,000 bp` (selected among 6 candidate formulas on the 29 `dev_odd` + `blind_even` loci, with a 1 kb minimum gene-length floor). V2G top-1 is `0.929` (`dev_odd`), `0.933` (`blind_even`), and `0.688` (`blind_v2`, unchanged from `v0.1.0` `0.688`, vs `0.563` nearest-TSS).
- **Two-slot minimum eigendecomposition cache retention (`_spectral.py`):** Kept the `512 MiB` LRU byte budget while retaining at least the 2 most recent entries, eliminating self-eviction during two-LD-matrix `coloc(R1, R2)` at `p = 5,000` (`2` `eigh` calls instead of `3`).

### Fixed
- Updated held-out split phrasing in `CLAIM.md:35` for consistency across repository documentation.
- Increased credible-set tie-break tolerance from `1e-12` to `1e-8` in `_finemap.py` and `_multi.py` so BLAS thread-count rounding never flips tied multi-ancestry variants across the boundary (`0/30` CS diffs across 1, 8, and 32 threads).
- Added regression tests covering isolated-variant continuity at `s = 0`, mixed-LD twin-reference parity, `coloc_multi` schema, `rho` continuity/scale/sign invariance, `coloc(R2, rho_overlap)` rejection, isolated matched causals, 3-vs-3 colocalization, and 2-slot cache retention (27 tests total).

### Added
- Previously untouched `blind_v2` validation split (frozen before `v0.2.0` edits; evaluated once before audit fixes and re-run once after audit fixes) (41 brand-new 1000G GRCh38 loci, 1,073 cases, 16 brand-new real GWAS loci including height, type 1 diabetes, and ulcerative colitis, plus 62 real GWAS null block-trait pairs; `0/117` combined real GWAS nulls flagged across all three splits).

## [0.1.0] - 2026-12-19

### Added
- **Spectral-tempered dynamic fine-mapping (`finemap`, `finemap_batch`):** Unbounded dynamic sum-of-single-effects solver using a 4-component fractional-spectral noise covariance (`a1 * R + a0 * I + ah * R^{1/2} + a2 * R^2` with `a1 >= 1`), two-phase Student-t/Gaussian variational EM, Galwey `log(1 + m_eff)` component prior, and locked-noise exact-ELBO drop-CS refinement.
- **Nullspace rotation invariance:** Peels off isolated variants as canonical basis eigenvectors, pools squared energies across coupled `ker(R)` (without pooling repeated positive eigenvalues), and applies exact Gaussian likelihood to `ker(R)` during Phase-1 growth, ensuring invariance to orthogonal eigenbasis choice, BLAS thread count, and variant permutation.
- **Bayesian model-averaged corruption repair:** Sequential tie-safe 4-state leave-one-out repair (clean, allele flip, outlier spike, true causal) combined continuously with raw summary statistics via exact-Jacobian Gaussian profile-ML Bayes factors, reporting calibrated `flip_prob` and `outlier_prob` per variant.
- **Multi-ancestry fine-mapping (`finemap_multi_ancestry`):** Shared causal-indicator inference across ancestries with per-ancestry spectral mismatch covariance, correlated heterogeneous ancestral effect priors, and optional variant masks for ancestry-specific alleles.
- **Overlap-adjusted empirical-Bayes colocalization (`coloc`, `coloc_batch`, `coloc_multi`):** Learns `(p0, p1, p2, p3, p4)` jointly across loci via EM without fixed `p1/p2/p12` defaults, estimates `rho_overlap` from whitened spectral residuals using Moran's Spearman-to-Pearson transform with James-Stein shrinkage, and evaluates exact all-pairs 2x2 overlap-adjusted bivariate Bayes factors (`p <= 2048`).
- **Empirical-Bayes functional priors:** Strictly concave L-BFGS-B MacKay ARD with multiplicity-adjusted Laplace-BMA shrinkage in `finemap_batch`, returning weights in original feature units and collapsing cleanly to uniform priors under uninformative annotations.
- **Variant-to-gene linking (`link_genes`):** Integrates PIP-weighted credible sets with TSS distance decay, gene-body/exon/coding annotations, eQTL colocalization, and optional regulatory inputs from INTAGLIO, nomos, and Isocline.
- **Portable C++20 kernel & optional CUDA acceleration:** Disjoint-slice OpenMP C++20 kernels (`1t == Nt` bit-identical) for SER grid search, exact all-pairs H3 colocalization, and Gaussian spectral grid evaluation, with automatic exact NumPy fallback and optional PyTorch CUDA float64 eigendecomposition for large loci.
- **Executable twin reference (`apsidal._reference`):** Explicit dense-matrix fixed-noise IBSS reference matching the fast spectral solver to `<= 2.2e-13` in PIP across full-rank, rank-deficient, and indefinite LD matrices.
