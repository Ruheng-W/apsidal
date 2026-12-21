# APSIDAL Method Specification (v0.4.0)

APSIDAL performs single-locus fine-mapping, multi-ancestry fine-mapping, empirical-Bayes multi-trait colocalization, functional-annotation fine-mapping, and variant-to-gene (V2G) linking under mismatched LD references using one unified spectral-Bayesian formulation.

## 1. Spectral LD Representation & Large-Locus Solver (`_spectral.py`)

Given a symmetric unit-diagonal LD operator `R` of dimension `p x p`:

- **Dense arrays (`p < 32,768`):** Partitioned into isolated variants (`max_{k != j} |R_{jk}| <= 1e-12`, diagonal eigenvalue `1.0`) and coupled variants (`R_cpl`). Exact float64 `eigh` is run on CPU (or optional PyTorch CUDA when free VRAM `>= 6 * 8 * n_cpl^2`). Dense inputs with `p >= 32,768` are rejected **pre-copy** in `validate_z_R` by inspecting `getattr(R, "shape", None)` before calling `np.asarray(..., dtype=np.float64)`.
- **`FactoredLD(X)` (`n_ref x p`, `R = X^T X / n_ref`):** Computes the **exact** positive spectrum via the `n_ref x n_ref` Gram matrix `X X^T / n_ref` in `O(n_ref^2 p)` time and `O(n_ref p)` memory without forming a `p x p` matrix. Isolated variants are detected using exact `(R^2)_{jj} - R_{jj}^2 <= 1e-12`.
- **`scipy.sparse` and symmetric `LinearOperator`:** Verified by a deterministic 3-probe symmetry check (`tol = 1e-6`).
  - With explicit `max_rank=k` (via `prepare_spectral_ld(R, max_rank=k)` passed directly to `finemap` or `coloc`), computes the leading `k` eigenpairs using warm-started deterministic depth-3 thick-restart Block-Krylov (`oversample = 64`, `tol = 1e-8`, `max_iter = 200`, DCT-IV start, zero RNG calls). Any eigenvalue tie group straddling the rank-`k` cut (`<= 1e-6 * scale`) is trimmed so the retained span is a unique invariant subspace.
  - With `max_rank=None` (default), measures available RAM via `_available_memory_bytes()` (`/proc/meminfo`, cgroup v2/v1, `RLIMIT_AS`, `os.sysconf`), sets `k_cap = min(n_cpl, max(64, int(0.25 * avail_bytes // (64 * n_cpl))))`, and doubles from `min(k_cap, 64)`. For `scipy.sparse`, whenever the full dense `eigh` is already in hand (`8 * n_cpl^2 <= 64 MB`, i.e. `n_cpl <= 2,828`, or the doubling crossover `6 * (k_cur + 64) >= n_cpl` with `32 * n_cpl^2 <= 0.25 * avail_bytes`), all flatness stops are skipped and the exact `full_rank` decomposition is returned unchanged (`0.0` diff vs dense). On the Krylov route (`n_cpl > 2,828` or `LinearOperator`), doubling stops when `lam_min_kept <= 1e-4` or remaining trace `<= 1e-10 * n_cpl` (`exact_rank`), `lam_min_kept <= 1.05 * lam_tail` (`flat_tail`), `lam_pos[r_kept // 2] <= 1.05 * lam_min` for `r_kept >= 64` **excluding** single tie groups (`lam_max - lam_min > 1e-6 * max(1, lam_max)`) (`flat_spectrum`, permutation-invariant; e.g. `p = 10,000` and `p = 50,000` banded `bw = 10` stop at `k = 64`), `k_cur >= k_cap` (`memory_cap`), or full rank (`full_rank`). Both `k_init = 64` and `1.05` remain tracked as open row `#10` in `C3_CONSTANT_AUDIT.md`.
  - Sparse and operator calls expose `diagnostics["sparse_ritz_residual"]`, `diagnostics["sparse_rank_stop_reason"]`, and (when capped) `diagnostics["sparse_rank_memory_capped"] = True`; all three are omitted on dense and `FactoredLD` calls. Because the default `max_rank=None` cap depends on free RAM at call time, pass an explicit `max_rank` for RAM-independent results.
  - Remaining `n_null_implicit = p - k_tot` modes are pooled into a trace-preserving scalar `lam_tail = max(0, (p - sum(lam)) / n_null_implicit)` with residual energy `||z||^2 - ||U^T z||^2`. Truncated sparse inputs observe only leading eigenpairs, so `diagnostics["lam_min_raw"]` reports the smallest retained eigenvalue.

## 2. Four-Component Spectral Noise Covariance (`_spectral.py`, `_finemap.py`)

Under `z = R b + eps`, the diagonal spectral noise variance on retained eigenmode `k` (and pooled tail `lam_tail`) is:

```text
d_k = a_0 + a_1 * (lam_k + gamma * lam_k / (1 + lam_k)) + tau^2 * lam_k^2
```

with `a_0 >= 0` (isotropic mismatch), `a_1 >= 1` (in-sample LD scaling), `tau^2 >= 0` (infinitesimal polygenic term), and Hill-2 mismatch-coupled resolvent weight `gamma = u * c(K * a_0)` where `u in [0, 1]`, `K = p_tot`, and `c(x) = x^2 / (1 + x^2)`. Because `c(0) = c'(0) = 0`, the Stieltjes resolvent term `lam / (1 + lam)` (capturing finite-sample Wishart eigenvalue repulsion) vanishes with zero slope on matched LD (`a_0 = 0`) and permits an exact KKT exit at `u = 0`. Note: `exponent = 2` and `K = p_tot` are smooth modeling choices (swept flat across `K in [0.25, 4.0] * p_tot` on 6 evaluation families).

- **Phase 1 (robust growth):** Fits Gaussian-consistent Student-`t_3` MLE (`c_3 = 3 * s*`, `s* = 0.6296619811716412`, the 16-digit float64 root of `E_{Z~N(0,1)}[4 Z^2 / (3 s* + Z^2)] = 1`, residual `-5.55e-16`) with a nuisance `tau^2 * lam^2` absorbing dense causal signal ramps while returning `tau^2 = 0` for greedy component entry. *Calibration note:* on truncated thin spectra, the pooled implicit tail enters the Student-`t_3` fit as a single weighted mode, which can bias the Phase-1 starting variance upward (measured `1.33–1.38` on a pure `p = 1,000` matched null vs `1.00` in `v0.3.1`; end calls on paired signal/null loci are unaffected).
- **Phase 2 (joint refinement):** Fits exact Itakura-Saito MLE via a two-start active-set damped Newton solver (exact observed Hessian for the 3-parameter `tau^2` subproblem and Gauss-Newton with observed weights for the 4-parameter problem, plus SPD Fisher Information fallback and L-BFGS-B fallback when `max |g_free| >= 1e-10`), combining a multiplicative-MM sparse start and a method-of-moments polygenic start `mom_t2` (bracketed to `[0.05, 10.0]` for initialization only; the lower objective wins). To prevent variational-EM `tau^2` collapse on sparse multi-signal loci, Phase 2 applies a smooth logistic likelihood-ratio weight `q_tau = sigmoid(w_tot * (f_notau - f_tau))` (exact `0.5` at zero log-likelihood gain, converging to `1.0` when polygenic signal is strong; note this is a zero-constant logistic weighting, not derived from a Self-Liang mixture).
- **Nullspace activation & snapping:** Nullspace modes (`lam <= tol_lam = max(1e-5 * lam_max, 4.0 * max(0, -lam_min_raw))`) activate `has_null` when `q0_bar > tol_q = 1e-10 * max(1.0, q_mean)` (tracked as open cliff row `#9`). When `not has_null`, tiny `s <= 2e-5` is snapped to `0` **only** when `a_res <= 1e-12`, preventing loss of a fitted resolvent term at large `p_tot`.
- **Exchangeable isolated-variant variance (`_spectral.py`, `_reference.py`):** Isolated variants receive `d_iso = sigma^2 * (1 - s) + tau^2 + w_mis * max(0, mean(z_cpl^2) - 1)`, where `w_mis = mean(clip((sigma^2 * s + a_res * lam / (1 + lam)) / d_cpl, 0, 1))`.

## 3. Five-State Corruption Repair (`_finemap.py`)

`_clean_z_bayesian` evaluates sequential leave-one-out repair candidates under a five-state mixture in `_score_corruption_against`: (0) clean null, (1) allele sign flip, (2) heavy-tailed outlier, (3) genuine causal variant, and (4) **local LD mismatch** (a clean standardized variant `z ~ N(0, I)` whose reference LD row is perturbed, with exact matrix-free LOO residual variance `v_tot = (P^2)_{jj} / P_{jj}^2 = 1 + ||w_j||_2^2` computed via `spec.precision_diag(inv_d * inv_d, inv_d_tail * inv_d_tail)`). Priors are `pi_f = pi_o = 0.002`, `pi_c = min(0.02, 2 / p)`, `pi_m = min(0.5, max(pi_o, s_est))` (reusing `pi_o`, where `s_est = d_min / max(1, median(diag(Sigma)))`), and `pi_0 = max(1e-6, 1 - pi_f - pi_o - pi_c - pi_m)`. All callers pass `inv_d = 1 / d` with `s_eff >= 2e-3` and `sigma^2 >= 1.0`, so `inv_d > 0` strictly. State 4 leaves `z_eff` unmodified and prevents cross-ancestry LD-mismatched null variants from being misclassified as outliers.

## 4. Dynamic Unbounded IBSS & Credible Sets (`_finemap.py`)

Single-effect regression (SER) steps maximize the marginal log-Bayes factor over prior variance `v > 0` per variant. For `backend="auto"`, the optional C++20/OpenMP SER grid is dispatched only when `n_threads >= 4` and `p >= 4,096` (otherwise SIMD-vectorized NumPy; `0.00e+00` boundary parity). Components grow greedily while `lbf_m > lbf_enter = 0.5` (no fixed `L` cap), are refined jointly in Phase 2, and receive multiplicity-adjusted inclusion probability `q_l = sigmoid(lbf_l - log(1 + m_eff))`. Multi-start escape refinement iterates over **all** active credible sets (`for cs in css_cur:`, no `[:4]` cap). Reported credible sets satisfy minimum pairwise `|r| >= min_purity = 0.5`.

## 5. Multi-Ancestry Fine-Mapping (`_multi.py`)

`_multi.py` is unchanged from `v0.3.1` (behavior changes flow through the shared spectral noise and repair helpers in `_spectral.py` and `_finemap.py`). Variants masked in one ancestry are projected onto its active eigenbasis via exact PSD-bounded cross-LD (clipped to `[-1, 1]`; provide symmetric cross-LD entries or `NaN`).

## 6. Scale-Invariant Empirical-Bayes Colocalization (`_coloc.py`)

`_estimate_rho_overlap` computes sample overlap from post-fit residuals projected onto `range(R_psd)` (returning `0.0` immediately when `lam.size == 0` or `m <= 3`), using odd-symmetrized signed van der Waerden normal scores (invariant to eigenvector sign flips and allele recoding) and continuous Fisher-`z` James-Stein shrinkage (`df = sw - 3`; note that on independent pure nulls with `p < 10`, ~25% of pairs can receive small non-zero estimates where `v0.3.1` returned `0` below `10` modes). Signal-leakage SNR attenuation uses the scale-invariant LD-fidelity fraction `f_tk = (sigma^2_t (1 - s_t) lam_k) / d_tk` (`fid = 1` identically on pure nulls).

Single-locus `coloc()` exposes three validated declared prior defaults (`p1_per_snp=1e-4`, `p12_frac=0.05`, `v_alt1=v_alt2=64.0`; booleans, strings, bytes, NaNs, and out-of-range values are rejected). Use `coloc_batch()` across multiple loci so `(p0..p4, v_alt1, v_alt2)` are estimated directly by empirical-Bayes EM.

## 7. Smooth Bayes-Log-Odds V2G Linking (`_link.py`)

Distance decay uses the continuous geometric mean of TSS and gene-body distance with no gene-length floor: `log_dist = -0.75 * (log1p(d_tss / d0) + log1p(d_body / d0))` (`d0 = 10_000.0`). Coding and exon indicator bonuses remain `3.5` and `1.2`; all five probability channels (eQTL gene/SNP PP, chromatin/ABC, enhancer-gene, and DE) use exact Bayes log-odds `-log1p(-p)` / `log1p(...)` (probabilities clipped to `[0, 0.999999]`). An exchangeable background state `w_0 = mean_g exp(log_dist[g, j])` preserves cross-element activity, and `log_evidence` is returned alongside locus-normalized `posterior`.

## 8. Functional Priors & Constant Audit

`finemap_batch` estimates annotation enrichment weights via empirical-Bayes logistic updates with zero shift on shuffled annotations (`r = 1.0000`). The complete AST literal audit (`1,617 -> 2,101` vs `v0.3.1`), `0.5x / 2x` sweeps, and the **10 remaining open constant-cliff rows** (plus 3 accepted declared priors) live in [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md).
