# APSIDAL Mathematical Specification (v0.3.1)

APSIDAL exposes **zero statistical tuning knobs** in its public API. It is not strictly constant-free: every remaining internal constant is derived from an analytical distribution, standard statistical convention, numerical tolerance, or empirical design choice, and is audited in Section 9.

## 1. Input Validation and Spectral Decomposition (`_spectral.py`)

Given summary z-scores `z` in `R^p` and an LD correlation matrix `R` in `R^{p x p}` (`p >= 1`, finite, `|z| <= 1e100`, `max |R - R^T| <= 1e-3`, `max |diag(R) - 1| <= 1e-3`, `max |R| <= 1 + 1e-3`):

1. Symmetrize, clip, and set unit diagonal:
   `R_sym = clip(0.5 * (R + R^T), -1, 1)` with `diag(R_sym) = 1`.
2. Peel off isolated (uncorrelated or monomorphic) variants with `sum_{k != j} |R_{jk}| <= 1e-12` as exact canonical basis eigenvectors `e_j` with eigenvalue `1.0` (so `eigh` never rotates them and nullspace pooling leaves them intact). Compute the float64 eigendecomposition `R_sub = U_sub diag(vals) U_sub^T` on the remaining coupled variants (cached by `(p, want_cuda, digest)` (where `want_cuda` is `device == "cuda"` or `device in (None, "auto") and p >= 1024`) in a 512 MiB LRU byte budget, retaining at least the 2 most recent entries so same-LD and two-LD `coloc(R1, R2)` on loci larger than 512 MiB do not self-evict; uses PyTorch CUDA `torch.linalg.eigh` when `device="cuda"` or `device in (None, "auto")` with coupled-block size `n_cpl >= 1024` and CUDA available, otherwise SciPy `eigh`).
3. Canonicalize each eigenvector column sign by making its largest-magnitude entry positive.
4. Set `lam_min_raw = vals[0]`, `lam = max(vals, 0)`, and Galwey's effective number of independent tests:

```
m_eff = clip((sum_k sqrt(lam_k))^2 / sum_k lam_k, 1, p)
```

5. **Nullspace pooling (`pool_nullspace_energy`):** Let `lam_max = max(1e-12, max(lam))` and `tol_null = max(1e-5 * lam_max, 4 * max(0, -lam_min_raw))`. Zero eigenvalues `lam_k <= tol_null`. Across the coupled (non-isolated) `ker(R)` nullspace (`lam_k == 0`), replace every `q_k = (U^T r)_k^2` by the nullspace mean `q0_bar = mean(q[null])`. Repeated positive eigenvalues are not pooled so Phase-1 robust Student-t/median scoring is not converted into a mean. Because `d_k` depends only on `lam_k`, nullspace pooling preserves the exact Gaussian log-likelihood while guaranteeing invariance to orthogonal rotations of `ker(R)`.
6. **Active spectral mask (`active_spectral_mask`):** With `tol_q = max(1e-4, 1e-5 * mean(q))`, include all `d_0` nullspace modes together when their pooled mean energy `q0_bar > tol_q`, and exclude all `d_0` nullspace modes together otherwise (ignoring float32 rounding residuals in matched rank-deficient LD without trimming individual nullspace coordinates).

## 2. Generative Model and 3-Component Spectral Covariance

APSIDAL models single-locus summary statistics as:

```
z = R b + delta + eta + eps,    b = sum_{l=1}^{L*} gamma_l * beta_l
```

with:
- Sparse single effects `gamma_l ~ Categorical(pi)`, `beta_l | (gamma_l = j) ~ N(0, V_l)`, where `L*` is grown dynamically up to `max(1, min(p, ceil(2 * m_eff)))` (no fixed `L = 10` cap).
- Three-component spectral background and LD-mismatch covariance:

```
Sigma = sigma^2 ((1 - s) R + s I) + tau^2 R^2
```

subject to `sigma^2 (1 - s) >= 1` (preserving unit GWAS sampling variance along `R`), `s in [0, 1]`, and `tau^2 >= 0`. In the eigenbasis of `R`, `Sigma` is diagonal with entries `d_k = max(sigma^2 ((1 - s) lam_k + s) + tau^2 lam_k^2, 1e-12)`.
- **Exchangeable unobserved-LD variance for monomorphic variants:** When a locus contains both coupled (`n_cpl > 0`) and isolated/monomorphic (`n_iso > 0`) reference variants an isolated variant's correlation to the coupled block is unobserved (set to 0 in `R` due to `MAF = 0` in the reference panel). Treating its true LD row as exchangeable with the coupled block gives expected squared tagging projection `sig_cpl = max(0, mean(uz_cpl^2) - 1)`, weighted smoothly by the exact isotropic LD-mismatch variance fraction `w_mis = mean(clip((sigma^2 * s) / d_cpl, 0, 1))` via the shared helper `apply_isolated_ld_variance`:

```
d_k <- d_k + w_mis * sig_cpl    for isolated k when n_cpl > 0
```

There is no `s > 0` threshold gate: `w_mis = 0` identically at `s = 0` even when `sigma^2 > 1` or `tau^2 > 0`, and `n_cpl = 0` (exact-identity LD) is unaffected. Applied identically in `_run_ibss_fit`, warm-start polish, `finemap_multi_ancestry`, and `_reference`.
- Sparse localized contamination `eta` (allele flips `z_j -> -z_j` and single-variant outliers `eta_j ~ N(0, V_out)`).

## 3. Bayesian Model-Averaged Corruption Repair (`_clean_z_bayesian`)

1. Estimate a robust baseline `(sigma^2_0, s_rob)` using the Phase-1 Student-t spectral estimator and bisection on `[2e-3, 0.95]` for the root `s_rob` where the median tagged-SNP leave-one-out chi-squared (`r^2_loo > 0.29`, scaled precision diagonal `sigma^2 * P_{jj} > 1.4` (10 bisection steps; requires at least 5 tagged variants)) matches `1.05 * 0.454936423119572` (5% margin above the analytical `chi^2_1` median).
2. Run sequential, tie-safe 4-state leave-one-out coordinate repair (`clean`, `allele flip`, `outlier spike`, `true causal`) with per-SNP contamination priors `pi_f = pi_o = 0.002`, causal-state protection prior `pi_c = min(0.02, 2 / p)` with variance floor `V_c >= 16.0`, outlier variance `V_out = max(36, q99(z^2))`, and at most `max(1, p // 5)` sequential repair steps per pass. Ranking by unsaturated log-odds with symmetric damping `1 / (1 + sum_{k != j} |R_{jk}|)` over exact ties prevents cascading false outliers across LD neighbors. Whenever pass 1 modifies at least one entry (`max |z_c1 - z| > 1e-8`), a second sequential pass is also evaluated and exact-Jacobian `log_BF` selects the higher-evidence candidate.
3. Score candidate repaired `z_c` against raw `z` on the union of their active spectral masks via 3-component Gaussian profile-ML log-likelihood with a one-sided pooled nullspace variance floor (evaluated on `lam_pool` and `q_pool[active]` with `ker(R)` variance floored by `max(1e-10, q0_bar)` when the union active mask includes nullspace modes) minus the observed-data outlier Jacobian:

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
- **Phase 1 (greedy growth, `tau^2 = 0`):** Appends components while `lbf_model > 0.5`. Updates `(sigma^2, s)` using a Student-t (`nu = 3`) spectral negative log-likelihood with median plug-in scale `sigma^2 = max(1 / (1 - s), median(q_k / g_k) / 0.4549)` on the positive `range(R)` modes combined with the exact Gaussian likelihood `d_0 * (log(a_0) + q0_bar / a_0)` on `ker(R)`.
- **Phase 2 (joint convergence):** Interleaves full IBSS sweeps (up to 60 iterations) with two-level profile-ML grid updates of `(sigma^2, s, tau^2)` (snapping `s <= 2e-5` to `0.0`) over expected variational spectral energy `q_k = E_q[(U^T (z - R b))_k^2]` (accelerated by C++20 `apsidal_spectral_grid_f64`). Dead components (`V_l = 0` or `lbf <= 1e-6`) are pruned.
- **Multiplicity-calibrated component prior:** Each component carries prior inclusion odds `1 / (1 + m_eff)`, giving `q_active_l = sigmoid(lbf_l - log(1 + m_eff))`, `pip_j = 1 - prod_l (1 - q_active_l * alpha_{lj})`, and `beta_mean_j = sum_l q_active_l * alpha_{lj} * mu_{lj}`.
- **Drop-CS refinement:** Up to 2 rounds, for the top 4 incumbent credible sets and mask radii `0.90` and `0.70`, masks the CS and correlated neighbors (`max |r| >= thr`), re-initializes IBSS, unmasks, and converges (up to 30 iterations) strictly at the incumbent's locked `(sigma^2, s, tau^2)`. Accepts a candidate strictly when exact variational ELBO (including `-KL` and `-L_active log(1 + m_eff)`) improves by `> 1e-3`, followed by a warm-start noise-EM polish (up to 15 iterations, including the same exchangeable `d_iso` variance).
- **Credible sets:** Extracted at nominal `coverage` (default `0.95`, including boundary ties within `1e-8` of the cutoff) from components with `q_active_l >= 0.5`, retaining pure sets with minimum pairwise `|r| >= 0.5` and deduplicating any candidate set whose overlap with a previously retained higher-LBF set satisfies `|A ∩ B| >= 0.5 * min(|A|, |B|)`.

## 5. Multi-Ancestry Fine-Mapping (`_multi.py`)

`finemap_multi_ancestry` shares the causal indicator `gamma_l` across `M` ancestries while maintaining per-ancestry spectral mismatch `(sigma^2_m, s_m, tau^2_m)` and optional per-ancestry variant masks. For any variant masked in ancestry `m` yet observed in at least one other ancestry, projects its cross-LD column onto ancestry `m`'s active eigenbasis via `G_miss = U_m^T R_m[O_m, miss]` (enforcing the exact PSD Schur bound `r_Schur^2 <= 1`, symmetrizing with finite-side preservation on one-sided `NaN`s, using `lam_clean` on ancestries with active cross-LD projection, and purity filtering over all finite observed-or-cross-LD pairs). Note: masked rows/columns of `R_m` are now read and clipped to `[-1, 1]`; pass symmetric entries or `NaN` (not one-sided zeros) for missing cross-LD. Conditional on `gamma_l = j`, the sample-size-scaled ancestral effect vector follows a correlated heterogeneous prior `W = v_sh s s^T + v_in diag(s^2)` searched over `rho_grid = [0.0, 0.4, 0.75, 0.95]` (`v_sh = rho * v`, `v_in = (1 - rho) * v`), evaluated in `O(M p)` via the Woodbury identity and matrix determinant lemma. `FineMapResult.elbo` records the sum of positive component log-BFs. When `annotations` is supplied, runs 2 fixed ARD empirical-Bayes iterations on `res.pip`.

## 6. Overlap-Adjusted Empirical-Bayes Colocalization (`_coloc.py`)

- **Mismatch-attenuated overlap estimation (`_estimate_rho_overlap`):** Computes whitened spectral residuals `u_1, u_2` on positive eigenmodes (`lam > 1e-6 * max(lam)`), transforms them to odd symmetrized signed van der Waerden normal scores `q = sign(u) * Phi^{-1}(0.5 + 0.5 * (rank(|u|) - 0.5) / m)` (invariant to eigenvector sign flips and joint allele recoding), and computes the dimensionless posterior signal energy `eb_t = E[||b_t||^2] / sigma^2_t + sigmoid(lbf_probe - log(1 + m_eff)) * E_probe[||b||^2] / s2_p` combining fitted components with a branch-free marginal single-effect probe on the residual `r_t = z_t - R beta_mean` under a uniform prior and robust marginal scale `s2_p = max(sigma^2_t, median(r_t^2) / _CHI2_1_MEDIAN)` (scale-invariant; near `0` on unit-variance nulls) and isotropic mismatch fraction `wm_{tk} = clip((sigma^2_t * s_t) / d_{tk}, 0, 1)` (`0` on matched LD). Each mode is weighted by `w_k = 1 / ((1 + wm_{1k} * eb_1) * (1 + wm_{2k} * eb_2))`. Applies positive-part James-Stein shrinkage `max(0, 1 - 1 / (sum(w) * rho_raw^2))` multiplied by the conservative noise-to-total attenuation `1 / sqrt((1 + mean(wm_1) * eb_1) * (1 + mean(wm_2) * eb_2))` (clipped to `[-0.95, 0.95]`, returning `0.0` when `m < 10` or `sum(w) <= 1e-12`, with no hard `sum(w)` cutoff or extra exponent).
- **Conditional-marginal component Bayes factors (`_extract_conditional_marginal_comps`):** For each trait, applies `_clean_z_bayesian` to obtain the BMA-repaired `z_clean` (returning exact `z` for `p <= 1` or all-zero `z`). For each active component `l` (uncapped, matching the dynamic rank of `finemap`), forms the conditional marginal residual `r_l = z_clean - R b_{-l}` with unit marginal sampling variance plus exact IBSS posterior-variance propagation `a_{lj} = 1 / (1 + var_other_j)` where `var_other_j = sum_{k != l} ((R^2 (alpha_k * mu2_k))_j - (R (alpha_k * mu_k))_j^2)` when `L > 1`, avoiding `R^{-1}` inversion under out-of-sample LD mismatch. Optimizes `V_l > 0` via `_ser_step(1 / (1 + var_other), r_l / (1 + var_other), log pi)`. Traits with zero active components are probed under a strictly positive alternative prior variance `V_alt` (median active component second moment across the batch clipped to `[16, 1e4]`, standalone default `64`).
- **Exact bivariate overlap adjustment:** Passing an explicit non-zero `rho_overlap` (`|rho| > 1e-3`) with `R2 is not None` raises `ValueError`. When `R2 is None` and `|rho| > 1e-3`, evaluates exact 2x2 overlap-adjusted bivariate Bayes factors on the precision-standardized residuals `u_t = r_t * sqrt(a_t)` (`v_{tj} = v_t * a_{tj}`), reducing identically to `_pair_lbfs_independent` as `rho -> 0`, using the exact product prior `pi_1 * pi_2`. For `p <= 2048`, `H3` integrates over all `p * (p - 1)` off-diagonal pairs via the disjoint-slice C++20 kernel `apsidal_coloc_h3_rows_f64` (zero internal `O(p^2)` heap allocation beyond the caller's scaled `A12_sub`; exact NumPy fallback). For `p > 2048`, restricts `H3` to the top 512 variants per trait. When no `i != j` pair exists (`p == 1`), `lbf_h3` is clamped to `-1e12`.
- **Standalone pair multiplicity and batch EM:** Standalone `coloc` uses `p1 = p2 = clip(p * 1e-4, 1e-3, 0.25)`, `p3 = p1 * p2`, `p4 = 0.05 * p1 / max(1, n_pairs)` (dividing by `L1 * L2` so total locus-level prior probability of sharing stays constant across multi-signal pairs), and `p0 = max(1e-6, 1 - p1 - p2 - p3 - p4)` (renormalized). `coloc_batch` runs EM over all locus pairs (up to 50 iterations) to estimate `(p0, p1, p2, p3, p4)` with symmetric Dirichlet pseudo-count `0.25`.
- **Multi-trait clustering (`coloc_multi`):** Computes the pairwise `PP.H4` and `rho_overlap` matrices and forms colocalized trait clusters via complete-linkage merging at `PP.H4 >= 0.5`.

## 7. Empirical-Bayes Functional Priors (`_fit_ard_logistic_weights`)

In `finemap_batch` (up to 4 outer EM iterations on component responsibilities `(q_active_l, alpha_l)`) and in single-locus `finemap` / `finemap_multi_ancestry` (2 fixed outer EM rounds on `res.pip` when `annotations` is supplied), annotations are standardized across the pooled batch (zero-variance columns remain 0). The outer EM loop fits `logit(pi_{bj}) = alpha_0 + A_{bj}^T theta` using strictly concave penalized multinomial-logit L-BFGS-B against those responsibilities. Per-feature Gaussian prior precisions are updated by MacKay ARD `lambda_f = 1 / (theta_f^2 + (H^{-1})_{ff})`, followed by multiplicity-adjusted Laplace-BMA shrinkage `theta_f <- sigmoid(lbf_f - log(max(1, q_act))) * theta_f`. Weights are returned in original feature units (`theta / std_f`) along with `annotation_enrichment = exp(theta_raw)`.

## 8. Variant-to-Gene Linking (`_link.py`)

`link_genes` combines SNP PIPs with candidate gene coordinates (`tss`, `start`, `end`), coding/exon indicators, `eqtl_coloc` posteriors, and optional regulatory inputs from INTAGLIO (`chrom, start, end, gene_name, p_link`), nomos (`GRNResult` or edge DataFrame), and Isocline (`IsoclineResult` or DE DataFrame). Per-variant distance follows a smooth power-law decay `-1.5 * log1p(|pos - tss| / d0)` (`d0 = 10,000 bp`), and gene-body residency uses the length-normalized bonus `log1p(sqrt(d0 / max(end - start, 1000)))` (reusing `d0` with a 1 kb minimum length floor; selected empirically among 6 candidate formulas on the 29 `dev_odd` + `blind_even` loci), yielding normalized gene posteriors summing to `<= 1.0`.

## 9. Complete Audit of Remaining Internal Constants

| Constant | Value | Location | Basis / Justification |
|---|---:|---|---|
| `_CHI2_1_MEDIAN` | 0.454936423119572 | `_finemap.py` | Exact analytical median of `chi^2_1` |
| Student-t `nu` | 3 | `_finemap.py` | Heavy-tailed finite-variance Phase-1 spectral init |
| `pi_f`, `pi_o` | 0.002 | `_finemap.py` | Conservative per-SNP flip/outlier prior (matched by `log(500)` BMA penalty) |
| `s_min_loo`, `tagged` | 2e-3, 1.4 | `_finemap.py` | Stability floor and `r^2_loo > 0.29` tag requirement for LOO scoring |
| LOO target / `s_max` | 1.05, 0.95 | `_finemap.py` | 5% margin above `chi^2_1` median and upper bisection bracket for `s_rob` |
| `pi_c`, `V_c` floor | `min(0.02, 2/p)`, 16.0 | `_finemap.py` | Causal-state protection prior in 4-state LOO corruption model |
| Repair step fraction | `max(1, p // 5)` | `_finemap.py` | Max sequential LOO repair steps per pass (20% of locus) |
| `lbf_enter` | 0.5 | `_finemap.py` | Permissive Phase-1 entry threshold; final inclusion uses `log(1 + m_eff)` |
| `min_purity` | 0.5 | `_finemap.py` | Standard minimum pairwise `|r|` credible-set purity threshold |
| `thrs` | (0.90, 0.70) | `_finemap.py` | Refinement mask radii (optimization schedule; exact ELBO governs acceptance) |
| IBSS / refine / polish caps | 60, 30, 15 | `_finemap.py` | Phase-2, refinement, and warm-start polish iteration budgets |
| ARD caps / bounds | 25 x 40, `[-6, 6]`, `[1e-4, 1e12]` | `_finemap.py` | L-BFGS-B ARD outer x inner iterations and stability bounds |
| CS overlap dedup | 0.5 | `_finemap.py`, `_multi.py` | Drop duplicate CS overlapping >= 50% of smaller set |
| `V_out` floor | 36.0 | `_finemap.py` | Outlier variance floor `max(36, q99(z^2))` |
| `rho_grid` | `[0.0, 0.4, 0.75, 0.95]` | `_multi.py` | Cross-ancestry effect-correlation grid |
| Standalone coloc prior | `clip(p*1e-4, 1e-3, 0.25)`, `p4=0.05*p1/n_pairs` | `_coloc.py` | Bounded symmetric prior with `L1 * L2` pair-multiplicity scaling |
| `V_alt` default / bounds | 64.0, `[16.0, 1e4]` | `_coloc.py` | Non-null probe prior variance for 0-component traits |
| `H3` exact cap / top-`k` | 2048 / 512 | `_coloc.py` | Exact all-pairs `H3` up to `p = 2048`; top-512 fallback above |
| Overlap switch / min `m` / clip | `|rho| > 1e-3`, `m >= 10`, `[-0.95, 0.95]` | `_coloc.py` | Switch to 2x2 overlap BF; min positive modes; correlation clip |
| Cluster merge threshold | 0.5 | `_coloc.py` | Complete-linkage minimum pairwise `PP.H4` merge threshold |
| `s` snap / min tagged / bisection | `2e-5`, 5, 10 | `_finemap.py` | Grid snap to `s = 0`; min tagged SNPs and bisection steps for `s_rob` |
| CS tie-break tolerance | `1e-8` | `_finemap.py`, `_multi.py` | Include near-tied boundary variants across BLAS thread counts |
| Multi-ancestry IBSS cap | 50 | `_multi.py` | Maximum joint IBSS sweeps in `finemap_multi_ancestry` |
| Min gene-length floor | 1,000 bp | `_link.py` | Prevents degenerate 1-bp `start == end` bonus spike |
| Dirichlet pseudo-count | 0.25 | `_coloc.py` | Weak symmetric regularization in `coloc_batch` EM (max 50 iters) |
| `d0`, decay exponent | 10,000 bp, 1.5 | `_link.py` | Standard enhancer-promoter TSS distance decay (also scales `log_body`) |
| V2G channel log-odds | exon 1.2, coding 3.5, link 2.5, grn 0.5, DE 0.6, eQTL 2.0/3.0 | `_link.py` | Fixed literature-informed V2G log-odds weights |
| `_EIGH_CACHE_MAX_BYTES` | 512 MiB (min 2 entries) | `_spectral.py` | Byte-bounded LRU cache keyed by `(p, want_cuda, digest)` |
| Auto-CUDA threshold | `n_cpl >= 1024` | `_spectral.py` | Coupled-block size above which `device="auto"` uses CUDA float64 `eigh` |
| Spectral / convergence tolerances | `1e-12` to `1e-3` | `_spectral.py`, `_finemap.py` | IEEE-754 float64/float32 numerical floors and EM stopping tolerances |

## 10. Matrix-Free & Factored Large-Locus Solver (v0.3.1)
Dense `np.ndarray` inputs (`p < 32,768`) use the exact `v0.3.0` mathematical core (`0.0` bit-identical diff; dense `p >= 32,768` or free CUDA VRAM `< 6 * 8 * n_cpl^2` raises a pre-copy `ValueError`). Two zero-dense-matrix representations are supported:
- **`FactoredLD(X)` (`n_ref x p`, `R = X^T X / n_ref`):** Computes the **exact** positive spectrum via `n_ref x n_ref` Gram `eigh` (`O(n_ref^2 p)` time, `O(n_ref p)` memory) with exact `col_v^2` isolated-variant detection (`tol = 1e-12`).
- **`scipy.sparse` and symmetric `LinearOperator` (3-probe deterministic symmetry check):** Computes a **truncated leading rank-`k` approximation** (default `max_rank = 64`, overridable via `prepare_spectral_ld(R, max_rank=...)` passed directly to `finemap()` / `coloc()`) via deterministic depth-3 thick-restart Block-Krylov (`oversample = 64`, relative Ritz residual `<= 1e-8` or `200` restarts, whichever comes first; residual exposed on `SpectralLD.ritz_residual`; zero RNG calls). Any exact eigenvalue tie group straddling the rank-`k` cut (`tol = 1e-6 * scale`) is trimmed so the retained span is a unique invariant subspace. The remaining `p - k` eigenvalues are pooled into a single trace-preserving mean `lam_tail = max(0, (p - sum(lam)) / (p - k))` (a low-rank approximation, not exact, on full-rank decaying spectra). When `n_imp_pos_act > 0`, the robust median scale in `_estimate_noise_params` computes the **exact weighted median on both sides** of `n_pos == n_imp_pos_act` (kept modes at weight 1 scaled by `1 / chi2_1_median`, pooled tail at weight `n_imp_pos_act`), avoiding any discontinuity at `n_pos == n_imp_pos_act` while remaining identical to `v0.3.0` when `n_imp_pos_act == 0`. Explicit tied positive-eigenvalue groups of size `m` are pooled before taking the median and scaled by the exact `chi2_m / m` null median `2 * gammaincinv(m/2, 0.5) / m` (reducing to `chi2_1_median` for `m = 1`). Note: truncated sparse/`LinearOperator` inputs compute only leading eigenpairs, so negative eigenvalues are unseen and `diagnostics["lam_min_raw"]` reports the smallest retained eigenvalue; `diagnostics["sparse_ritz_residual"]` exposes the final relative Ritz residual for truncated sparse/`LinearOperator` calls (omitted on dense and `FactoredLD` calls to preserve `v0.3.0` `diagnostics` keys). On truncated spectra with inflated noise (for example variance 2.0), the initial robust variance at the largest retained eigenvalue can sit at roughly 0.55–0.62 of truth (vs 0.78–0.91 dense) because the pooled tail pins scale and elevates the initial mismatch share to 0.06–0.24; final Phase-2 variance converges to 1.76–1.92 (vs 1.93 dense) with 0/376 null false calls observed.
