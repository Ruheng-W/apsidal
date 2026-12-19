# APSIDAL Mathematical Specification (v0.1.0)

APSIDAL exposes **zero statistical tuning knobs** in its public API. It is not strictly constant-free: every remaining internal dimensionless constant is derived from an analytical distribution, standard statistical convention, or numerical tolerance, and is audited in Section 9.

## 1. Input Validation and Spectral Decomposition (`_spectral.py`)

Given summary z-scores `z` in `R^p` and an LD correlation matrix `R` in `R^{p x p}` (`p >= 1`, finite):

1. Symmetrize, clip, and set unit diagonal:
   `R_sym = clip(0.5 * (R + R^T), -1, 1)` with `diag(R_sym) = 1`.
2. Peel off isolated (uncorrelated or monomorphic) variants with `sum_{k != j} |R_{jk}| <= 1e-12` as exact canonical basis eigenvectors `e_j` with eigenvalue `1.0` (so `eigh` never rotates them and nullspace pooling leaves them intact). Compute the float64 eigendecomposition `R_sub = U_sub diag(vals) U_sub^T` on the remaining coupled variants (cached by `(p, want_cuda, digest)` in a 512 MiB LRU byte budget (always retaining the single most recent entry when one locus exceeds 512 MiB so colocalization and annotation EM do not recompute `eigh`); uses PyTorch CUDA `torch.linalg.eigh` when `device="cuda"` or `device in (None, "auto")` with coupled-block size `n_cpl >= 1024` and CUDA available, otherwise SciPy `eigh`).
3. Canonicalize each eigenvector column sign by making its largest-magnitude entry positive.
4. Set `lam_min_raw = vals[0]`, `lam = max(vals, 0)`, and Galwey's effective number of independent tests:

```
m_eff = clip((sum_k sqrt(lam_k))^2 / sum_k lam_k, 1, p)
```

5. **Nullspace pooling (`pool_nullspace_energy`):** Let `lam_max = max(1e-12, max(lam))` and `tol_null = max(1e-5 * lam_max, 4 * max(0, -lam_min_raw))`. Zero eigenvalues `lam_k <= tol_null`. Across the coupled (non-isolated) `ker(R)` nullspace (`lam_k == 0`), replace every `q_k = (U^T r)_k^2` by the nullspace mean `q0_bar = mean(q[null])`. Repeated positive eigenvalues are not pooled so Phase-1 robust Student-t/median scoring is not converted into a mean. Because `d_k` depends only on `lam_k`, nullspace pooling preserves the exact Gaussian log-likelihood while guaranteeing invariance to orthogonal rotations of `ker(R)`.
6. **Active spectral mask (`active_spectral_mask`):** With `tol_q = max(1e-4, 1e-5 * mean(q))`, include all `d_0` nullspace modes together when their pooled mean energy `q0_bar > tol_q`, and exclude all `d_0` nullspace modes together otherwise (ignoring float32 rounding residuals in matched rank-deficient LD without trimming individual nullspace coordinates).

## 2. Generative Model and 4-Component Fractional-Spectral Covariance

APSIDAL models single-locus summary statistics as:

```
z = R b + delta + eta + eps,    b = sum_{l=1}^{L*} gamma_l * beta_l
```

with:
- Sparse single effects `gamma_l ~ Categorical(pi)`, `beta_l | (gamma_l = j) ~ N(0, V_l)`, where `L*` is grown dynamically up to `max(1, min(p, ceil(2 * m_eff)))` (no `L = 10` cap).
- Fractional-spectral background and LD-mismatch covariance:

```
Sigma = a_1 R + a_0 I + a_h R^{1/2} + a_2 R^2
      = sigma^2 ((1 - s) R + s I) + s_half R^{1/2} + tau^2 R^2
```

subject to `a_1 = sigma^2 (1 - s) >= 1` (preserving unit GWAS sampling variance along `R`), `a_0 >= 0`, `a_h = s_half >= 0`, and `a_2 = tau^2 >= 0`. In the eigenbasis of `R`, `Sigma` is diagonal with entries `d_k = max(sigma^2 ((1 - s) lam_k + s) + s_half sqrt(lam_k) + tau^2 lam_k^2, 1e-12)`. The fractional `R^{1/2}` term interpolates between isotropic uncorrelated mismatch (`I`, `lam^0`) and in-sample LD noise (`R`, `lam^1`) to absorb intermediate-eigenvalue Wishart and subpopulation LD drift without over-inflating `sigma^2` or `s`.
- Sparse localized contamination `eta` (allele flips `z_j -> -z_j` and single-variant outliers `eta_j ~ N(0, V_out)`).

## 3. Bayesian Model-Averaged Corruption Repair (`_clean_z_bayesian`)

1. Estimate a robust baseline `(sigma^2_0, s_rob)` using the Phase-1 Student-t spectral estimator and bisection on `[2e-3, 0.95]` for the root `s_rob` where the median tagged-SNP leave-one-out chi-squared (`r^2_loo > 0.29`, precision diagonal `P_{jj} > 1.4`) matches `1.05 * 0.454936423119572` (5% margin above the analytical `chi^2_1` median).
2. Run sequential, tie-safe 4-state leave-one-out coordinate repair (`clean`, `allele flip`, `outlier spike`, `true causal`) with per-SNP contamination priors `pi_f = pi_o = 0.002`, causal-state protection prior `pi_c = min(0.02, 2 / p)` with variance floor `V_c >= 16.0`, outlier variance `V_out = max(36, q99(z^2))`, and at most `min(p // 5, 60)` sequential repair steps per pass. Ranking by unsaturated log-odds with symmetric damping `1 / (1 + sum_{k != j} |R_{jk}|)` over exact ties prevents cascading false outliers across LD neighbors and preserves exact tie symmetry. If repair lowers `sigma^2` below `0.85 * sigma^2_0` or `s_rob` below `0.80 * s_rob`, evaluate a second sequential pass.
3. Score candidate repaired `z_c` against raw `z` on the union of their active spectral masks via exact Gaussian profile-ML log-likelihood minus the observed-data outlier Jacobian:

```
log_BF = ell(z_c) - ell(z) - (k_f + k_o) * (log(max(2, p)) + log(500))
       - sum_{j in O} [0.5 * log(1 + P_{jj} V_out) + 0.5 * (z_j - z_{c,j})^2 / (V_out + 1 / P_{jj})]
```

4. Apply continuous Bayesian model averaging `w_rep = sigmoid(log_BF)`:

```
z_use = (1 - w_rep) * z + w_rep * z_c
flip_prob = w_rep * fp,    outlier_prob = w_rep * op
```

## 4. Two-Phase Dynamic IBSS and Exact-ELBO Refinement (`_run_ibss_fit`)

On the positive LD subspace `lam_clean = where(lam > tol_lam_loc, lam, 0)` with `tol_lam_loc = max(1e-6 * lam_max, 4 * max(0, -lam_min_raw))`, the precision-weighted sufficient statistics are `a_j = sum_k U_{jk}^2 lam_k^2 / d_k` and `c = U ((lam / d) * u_r)`.

- **Single-effect regression (`_ser_step`):** Maximizes `logsumexp_j(log pi_j + lbf_j(V)) - logsumexp_j(log pi_j)` over `V > 0` using a 25-point coarse log-grid plus a 13-point local refinement bracket (accelerated by C++20 `apsidal_ser_grid_f64`), comparing against `V = 0` (`lbf = 0`).
- **Phase 1 (greedy growth, `tau^2 = 0`, `s_half = 0`):** Appends components while `lbf_model > 0.5`. Updates `(sigma^2, s)` using a Student-t (`nu = 3`) spectral negative log-likelihood with median plug-in scale `sigma^2 = max(1 / (1 - s), median(q_k / g_k) / 0.4549)` on the positive `range(R)` modes (so unmodeled sparse signals `R b` do not inflate `sigma^2`) combined with the exact Gaussian likelihood `d_0 * (log(a_0) + q0_bar / a_0)` on `ker(R)` (because `R u_k = 0`, the nullspace carries zero sparse or polygenic signal).
- **Phase 2 (joint convergence):** Interleaves full IBSS sweeps with exact Gaussian M-steps over expected variational spectral energy `q_k = E_q[(U^T (z - R b))_k^2]`. First runs a coarse-to-fine 2D profile-ML grid for `(sigma^2, s, tau^2)` (accelerated by C++20 `apsidal_spectral_grid_f64`), then warm-starts exact-gradient L-BFGS-B in log-parameter space (`_estimate_noise_4comp`) for `(a_1, a_0, a_h, a_2)`, keeping the 4-component estimate only when it strictly lowers the mean active-mode Gaussian NLL (monotone EM). Dead components (`V_l = 0` or `lbf <= 1e-6`) are pruned.
- **Multiplicity-calibrated component prior:** Each component carries prior inclusion odds `1 / (1 + m_eff)`, giving `q_active_l = sigmoid(lbf_l - log(1 + m_eff))`, `pip_j = 1 - prod_l (1 - q_active_l * alpha_{lj})`, and `beta_mean_j = sum_l q_active_l * alpha_{lj} * mu_{lj}`.
- **Drop-CS refinement:** Up to 2 rounds, for the top 4 incumbent credible sets and mask radii `0.90` and `0.70`, masks the CS and correlated neighbors (`max |r| >= thr`), re-initializes IBSS, unmasks, and converges strictly at the incumbent's locked `(sigma^2, s, tau^2, s_half)`. Accepts a candidate strictly when exact variational ELBO (including `-KL` and `-L_active log(1 + m_eff)`) improves by `> 1e-3`, followed by a warm-start noise-EM polish.
- **Credible sets:** Extracted at nominal `coverage` (default `0.95`) from components with `q_active_l > 0.5`, retaining pure sets with minimum pairwise `|r| >= 0.5` and deduplicating any candidate set whose overlap with a previously retained higher-LBF set satisfies `|A ∩ B| >= 0.5 * min(|A|, |B|)`.

## 5. Multi-Ancestry Fine-Mapping (`_multi.py`)

`finemap_multi_ancestry` shares the causal indicator `gamma_l` across `M` ancestries while maintaining per-ancestry spectral mismatch `(sigma^2_m, s_m, tau^2_m)` and optional per-ancestry variant masks (zeroing masked sufficient statistics). Conditional on `gamma_l = j`, the sample-size-scaled ancestral effect vector follows a correlated heterogeneous prior `W = v_sh s s^T + v_in diag(s^2)` searched over `rho_grid = [0.0, 0.4, 0.75, 0.95]` (with `v_sh = rho * v`, `v_in = (1 - rho) * v`), evaluated in `O(M p)` via the Woodbury identity and matrix determinant lemma. `FineMapResult.elbo` records the sum of positive component log-BFs. When `annotations` is supplied, runs 2 fixed ARD empirical-Bayes iterations on `res.pip`.

## 6. Overlap-Adjusted Empirical-Bayes Colocalization (`_coloc.py`)

- **Sample overlap estimation:** Computes whitened spectral residuals on positive eigenmodes (`lam > 1e-6 * max(lam)`), applies Moran's Spearman-to-Pearson transform `rho_raw = 2 sin(pi r_s / 6)`, and applies positive-part James-Stein shrinkage `max(0, 1 - 1 / (m * rho_raw^2))`.
- **Single-signal Bayes factors:** Active components from `finemap` (up to top 8 per trait) are paired. Traits with zero active components are probed under a strictly positive alternative prior variance `V_alt` (median active component second moment across the batch, floor `16`, standalone default `64`) to eliminate the degenerate `V = 0` tie against `H0`.
- **Exact bivariate overlap adjustment:** When `R2 is None` and `|rho| > 1e-3`, evaluates exact 2x2 bivariate Bayes factors for `H1, H2, H3, H4` under a common `H0` denominator using the exact product prior `pi_1 * pi_2` (normalized on the diagonal for `H4` and off-diagonal for `H3`). For `p <= 2048`, `H3` integrates over all `p * (p - 1)` off-diagonal pairs via the disjoint-slice C++20 kernel `apsidal_coloc_h3_rows_f64` (the C++20 kernel performs zero internal `O(p^2)` heap allocation beyond the caller-supplied `A12_sub` matrix; exact NumPy fallback). For `p > 2048`, restricts `H3` to the top 512 variants per trait by `log pi + lbf`. When no `i != j` pair exists (`p == 1`), `lbf_h3` is clamped to `-1e12`.
- **Batch empirical Bayes (`coloc_batch`):** Runs EM over all locus pairs to estimate `(p0, p1, p2, p3, p4)` with symmetric Dirichlet pseudo-count `0.25`. Standalone `coloc` uses `p1 = p2 = clip(p * 1e-4, 1e-3, 0.25)`, `p3 = p1 * p2`, `p4 = 0.05 * p1`, `p0 = max(1e-6, 1 - p1 - p2 - p3 - p4)` (renormalized) when no batch is supplied. `coloc_batch` clips `V_alt` to `[16, 1e4]`.
- **Multi-trait clustering (`coloc_multi`):** Computes the pairwise `PP.H4` and `rho_overlap` matrices and forms colocalized trait clusters via complete-linkage merging at `PP.H4 >= 0.5`.

## 7. Empirical-Bayes Functional Priors (`_fit_ard_logistic_weights`)

In `finemap_batch` (up to 4 outer EM iterations on component responsibilities `(q_active_l, alpha_l)`) and in single-locus `finemap` / `finemap_multi_ancestry` (2 fixed outer EM rounds on `res.pip` when `annotations` is supplied), annotations are standardized across the pooled batch (zero-variance columns remain 0). The outer EM loop fits `logit(pi_{bj}) = alpha_0 + A_{bj}^T theta` using strictly concave penalized multinomial-logit L-BFGS-B against those responsibilities. Per-feature Gaussian prior precisions are updated by MacKay ARD `lambda_f = 1 / (theta_f^2 + (H^{-1})_{ff})`, followed by multiplicity-adjusted Laplace-BMA shrinkage `theta_f <- sigmoid(lbf_f - log(max(1, q_act))) * theta_f`. Weights are returned in original feature units (`theta / std_f`) along with `annotation_enrichment = exp(theta_raw)`.

## 8. Variant-to-Gene Linking (`_link.py`)

`link_genes` combines SNP PIPs with candidate gene coordinates (`tss`, `start`, `end`), coding/exon indicators, `eqtl_coloc` posteriors, and optional regulatory inputs from INTAGLIO (`chrom, start, end, gene_name, p_link`), nomos (`GRNResult` or edge DataFrame), and Isocline (`IsoclineResult` or DE DataFrame). Per-variant distance follows a smooth power-law decay `(1 + |pos - tss| / 10 kb)^{-1.5}`, yielding normalized gene posteriors summing to `<= 1.0`.

## 9. Complete Audit of Remaining Internal Constants

| Constant | Value | Location | Basis / Justification |
|---|---:|---|---|
| `_CHI2_1_MEDIAN` | 0.454936423119572 | `_finemap.py` | Exact analytical median of `chi^2_1` |
| Student-t `nu` | 3 | `_finemap.py` | Heavy-tailed finite-variance Phase-1 spectral init |
| `pi_f`, `pi_o` | 0.002 | `_finemap.py` | Conservative per-SNP flip/outlier prior (matched by `log(500)` BMA penalty) |
| `s_min_loo`, `tagged` | 2e-3, 1.4 | `_finemap.py` | Stability floor and `r^2_loo > 0.29` tag requirement for LOO scoring |
| `lbf_enter` | 0.5 | `_finemap.py` | Permissive Phase-1 entry threshold; final inclusion uses `log(1 + m_eff)` |
| `min_purity` | 0.5 | `_finemap.py` | Standard minimum pairwise `|r|` credible-set purity threshold |
| `thrs` | (0.90, 0.70) | `_finemap.py` | Refinement mask radii (optimization schedule; exact ELBO governs acceptance) |
| `V_out` floor | 36.0 | `_finemap.py` | Outlier variance floor `max(36, q99(z^2))` |
| `V_alt` default / floor | 64.0 / 16.0 | `_coloc.py` | Non-null probe prior variance for 0-component traits |
| Dirichlet pseudo-count | 0.25 | `_coloc.py` | Weak symmetric regularization in `coloc_batch` EM |
| `d0`, decay exponent | 10,000 bp, 1.5 | `_link.py` | Standard enhancer-promoter TSS distance decay |
| V2G channel log-odds | body 1.0, exon 1.2, coding 3.5, link 2.5, grn 0.5 | `_link.py` | Fixed literature-informed V2G log-odds weights (not fitted on held-out loci) |
| ARD bounds / precision | `[-6, 6]`, `[1e-4, 1e12]` | `_finemap.py` | Numerical stability bounds for standardized L-BFGS-B ARD |
| LOO target / `s_max` | 1.05, 0.95 | `_finemap.py` | 5% margin above `chi^2_1` median and upper bisection bracket for `s_rob` |
| `pi_c`, `V_c` floor | `min(0.02, 2/p)`, 16.0 | `_finemap.py` | Causal-state protection prior in 4-state LOO corruption model |
| Repair step cap | `min(p // 5, 60)` | `_finemap.py` | Max sequential LOO repair steps per pass |
| IBSS / refine / polish caps | 60, 30, 15 | `_finemap.py` | Phase-2, refinement, and warm-start polish iteration budgets |
| L-BFGS-B / ARD caps | 30, 25 x 40 | `_finemap.py` | Max L-BFGS-B iterations (4-comp M-step and ARD outer x inner) |
| CS overlap dedup | 0.5 | `_finemap.py`, `_multi.py` | Drop duplicate CS overlapping >= 50% of smaller set |
| `rho_grid` | `[0.0, 0.4, 0.75, 0.95]` | `_multi.py` | Cross-ancestry effect-correlation grid |
| Standalone coloc prior | `clip(p*1e-4, 1e-3, 0.25)`, `p4=0.05*p1` | `_coloc.py` | Bounded symmetric prior when no batch EM is supplied |
| `V_alt` upper clip / `H3` cap | 1e4, 2048 / 512 | `_coloc.py` | Upper clip on batch `V_alt`; top-512 `H3` fallback for `p > 2048` |
| Overlap switch | `|rho| > 1e-3` | `_coloc.py` | Switch from independent to 2x2 overlap-adjusted bivariate BF |
| V2G eQTL & DE weights | eQTL 2.0 / 3.0, DE 0.6 | `_link.py` | Fixed gene-level/SNP-level eQTL and Isocline DE log-odds weights |
| `_EIGH_CACHE_MAX_BYTES` | 512 MiB | `_spectral.py` | Byte-bounded LRU cache keyed by `(p, want_cuda, digest)` (retains at least the single most recent entry) |
| Auto-CUDA threshold | `n_cpl >= 1024` | `_spectral.py` | Coupled-block size above which `device="auto"` uses CUDA float64 `eigh` |
| Spectral / convergence tolerances | `1e-12` to `1e-3` | `_spectral.py`, `_finemap.py` | IEEE-754 float64/float32 numerical floors and EM stopping tolerances |
