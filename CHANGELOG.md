# Changelog

All notable changes to APSIDAL are documented in this file.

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
