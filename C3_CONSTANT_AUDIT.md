# APSIDAL v0.4.1 — C3 Constant-Cliff Audit (`2,101 -> 2,141` literals; `11` open rows + `3` accepted declared priors)

> **Current `v0.4.1` state:** AST literals `2,101 -> 2,141` (`+40` vs `v0.4.0`); **`11` open `CLIFF/HEURISTIC` rows** (`10` from `v0.4.0` with `tol_q` kept open as `#9` because it remains live in `_estimate_noise_params`, plus `+1` pre-existing `_coloc.py:304` `k_top = 2048 -> 512` cliff newly added as `#11`) + `3` accepted declared priors (see [v0.4.1 Update](#eliminated-in-v041--newly-tracked-cliffs) below; Sections A–B retain the historical baseline with updated line citations).

- **Repository / Base SHA:** `openevidence/apsidal` @ `16e3faa` (`v0.2.0`, 9 Python files, 1 C++20 file)
- **Inventory totals (AST):** 2 Python named constants, 0 C++ named constants, 303 Python inline non-trivial literals (305 Python total), plus 2 distinct non-trivial C++ literals (`1e-12`, `1e-3`) and 12 skipped small-integer/`0.5` algorithmic literals inspected manually.
- **Outcome:** **`v0.2.1` release candidate** on branch `c3-canon` (base `16e3faa`, verified on all 3 real-LD 1000G splits) (commit `4cfb70257d6195cbe0390f654a25f24a6fff2904`, isolated clone). Removed **5** arbitrary constants/thresholds (`0.85`, `0.80`, `60`, `0.05`, `8`) and closed **1** structural zero-default cliff (`eb = 0` when `L == 0`, replaced with a branch-free residual SER probe) with **0** new constants added, **0** C++ changes, **0** NDA hits, and **31/31** tests passing (`g++` OpenMP and `clang++` no-OpenMP; 30 passed, 1 skipped with native disabled).
- **Compute scope & caveat:** All sweeps and tests ran locally on CPU capped at `<= 2` threads. Because the large real-LD 1000 Genomes `.npz` suites reside on remote storage excluded from this sweep, constants whose replacement could alter real-LD behavior without prior full-suite ablation (such as `loo_target = 1.05` or `gene_len_floor = 1000`) were intentionally left unchanged and flagged for follow-up. Two of the three removed constants (`0.85/0.80` pass-2 trigger and `60` repair cap) were already ablated on full 1,073-case odd-chromosome 1000G LD during `v0.1.0` verification (`5/420` 4th-decimal-only and `0/420` changes, respectively).

---

## 1. Accounting of All 305 Python AST Entries & C++ Literals

| File | AST Named | AST Inline | Category Breakdown (by occurrence count) |
|---|---:|---:|---|
| `src/apsidal/_finemap.py` | 1 | 139 | 1 exact derived (`_CHI2_1_MEDIAN`), 48 IEEE-754 numerical floors/guards (`1e-12`, `1e-10`, `1e-300`, `1e300`, `1e12`, `-1e9`), 22 optimization grid/budget literals, 14 convergence tolerances, 3 user API defaults (`coverage=0.95`), 2 indexing/tuple (`logits[:,3]`, `p//20`), 2 Student-t `nu=3` (`3.0, 4.0`), 48 statistical thresholds/priors/caps audited below |
| `src/apsidal/_coloc.py` | 0 | 87 | 31 IEEE-754 floors/clamps (`1e-12`, `1e-24`, `1e-300`, `1e12`, `1e100`, `1e-6`), 13 hypothesis-count/indexing literals (`0.2`×5 empty uniform, `5`, `3`, `4`), 7 infra/tile/budget (`2048`, `512`, `256`, `4`, `51`, `8`×2), 36 statistical priors/thresholds/clips/EM-init audited below |
| `src/apsidal/_multi.py` | 0 | 24 | 7 IEEE-754 floors, 8 grid/budget/convergence tolerances (`17`, `9`, `50`, `4.0`, `1e-6`, `1e-7`, `1e-4`, `1e-3`), 1 API default (`0.95`), 1 tie-break (`1e-8`), 4 `rho_grid` (`0.4, 0.75, 0.95` + init `0.75`), 3 spectral tolerance (`1e-6, 4.0, 1e-12`) |
| `src/apsidal/_spectral.py` | 1 | 23 | 1 runtime byte counter (`_EIGH_CACHE_BYTES = 0`), 6 infra/cache/CUDA/hash (`512, 1024×2, 1024×2, 16`), 4 API validation guards (`1e-3×3, 1e100`), 4 IEEE-754/isolation (`1e-12×3, 1e-10`), 9 spectral/nullspace tolerances (`1e-5×4, 1e-4×2, 4.0×2, 1e-12`) |
| `src/apsidal/_reference.py` | 0 | 18 | Twin reference mirroring `_finemap.py` / `_spectral.py` exact grid/floors (`25, 13, 24, 80, 4.0, 1e-6, 1e-8, 1e-10, 1e-12, 1e-4`) |
| `src/apsidal/_link.py` | 0 | 12 | 3 numerical floors (`1e-12×3`), 1 open-interval probability clip (`0.999999`), 8 V2G scale/weight literals audited below |
| `src/apsidal/csrc/apsidal_core.cpp` | 0 | 2 distinct | `1e-12` (determinant/variance floor, lines 104, 105, 126, 127, 174, 175) and `1e-3` (`1 - s` floor matching `s <= 0.999`, line 181); all other literals are `0`, `1`, `0.5`, `2.0` from the exact Gaussian log-BF identity |
| **Total** | **2** | **303 Py + 2 C++** | **Every single entry accounted for (305 Python + 2 C++ + 12 skipped small-int/`0.5` literals)** |

---

## 2. Full Classification Table (All Non-Trivial Mathematical, Structural & Infra Constants)

Legend:
- `DERIVED` — Exact analytical constant, statistical convention, or definition.
- `INFRA/TILE` — Memory budget, tile/thread/chunk size, or API validation guard.
- `HARMLESS_FLAT` — Verified flat or negligible delta under perturbation sweeps.
- `CLIFF/HEURISTIC` — Steep empirical sensitivity cliff or hides an edge case (sub-labeled `FIXED` or `KEPT — <reason>`).

### A. Constants & Cliffs Modified on Branch `c3-canon` (5 literals removed + 1 structural cliff closed)

| Location | Symbol / Literal | Value | Class | Empirical Probe / Perturbation Evidence | Action on `c3-canon` |
|---|---|---:|---|---|---|
| `_coloc.py:91-92` | `eb = 0.0` when `L == 0` | `0.0` | `CLIFF/HEURISTIC` | Structural zero-default cliff on strong OOS shared signals where both fits abstain (`L = 0`): base `mean_rho = +0.9302` (`1/20` flipped `H4 -> 0.000` on the 100-trial `(z1, z2, Rr)` seed-7 sweep (`3/19` on the `(Rr, z1, z2)` draw order tested with `max(z^2)`); `1/40` on `dev_odd` real LD). With `SER` probe: `mean_rho = +0.2007`, **`0/20` flipped**, `null_n200 = 0.4683 -> 0.4659`, `c = 1.6`: `0.4470 -> 0.4447`, `c = 2.0`: `0.4469 -> 0.4446`, `recode_diff = 0.00e+00`, `0` native calls under `backend="numpy"`. | **FIXED:** Branch-free `e_fit + sigmoid(lm_p - log(1 + m_eff)) * E_probe[b^2] / s2_p` on residual `r = z - R beta_mean` with uniform prior and robust marginal scale `s2_p = max(sigma^2, median(r^2) / _CHI2_1_MEDIAN)`, 0 new constants. |
| `_finemap.py:561` | Pass-2 repair trigger | `0.85`, `0.80` | `HARMLESS_FLAT` (dead heuristic) | `always` vs `BASE`: identical across all synthetic & adversarial corruption metrics (`cl_rec=0.00, cl_cov=0.87, mod_f=0.95, mod_o=1.00`). Prior full 1,073-case odd-chr 1000G ablation: `5/420` keys changed in 4th decimal only. Exact-Jacobian `log_BF` already selects pass 1 vs pass 2; `s2_1, sr_1` moved inside `max|z_c1 - z| > 1e-8` so clean loci skip wasted work. | **FIXED:** Removed `0.85` and `0.80`; always run pass 2 when pass 1 edits `>= 1` variant. |
| `_finemap.py:369` | Repair-step ceiling | `60` | `HARMLESS_FLAT` (arbitrary cap) | `min(p // 5, 60)` vs `p // 5`: identical below 60 repairs/pass (prior full 1,073-case odd-chr 1000G ablation: `0/420` keys changed). **Not output-neutral above 60 repairs/pass:** e.g. `p=1500` with 150 outliers improves recall `0.83 -> 0.93` (false CS `4 -> 1`), while `p=3000` with 10% gross outliers lifts recall `0 -> 0.94` at `0.84 -> 14.9 s` (and `0 -> 9` CSs, 1 true; pre-existing heavy-contamination behavior). Arbitrarily throttles repair rate below 20% once `p > 300` (e.g. 1.2% at `p = 5,000`). | **FIXED:** Removed `60` cap (`max(1, p // 5)`). |
| `_coloc.py:262` | Re-clean probability gate | `0.05` | `HARMLESS_FLAT` (minor gate) | Drops up to a 5% BMA blend when `max(fp) + max(op) < 0.05` (and `max(fp)+max(op) > 0` on 400/400 fitted loci, so an `<= 0.0` branch would be dead). Cost: `2.2 -> 4.0 ms` at `p=200`, `34 -> 50 ms` at `p=1000`, unchanged at `p >= 2000`. | **FIXED:** Removed gate & branch (`_clean_for_coloc` calls `_clean_z_bayesian` unconditionally for `p > 1` and non-zero `z`). |
| `_coloc.py:322` | Max coloc components cap | `8` | `CLIFF/HEURISTIC` (100% cliff) | `p=600`, trait 1 has 12 signals, trait 2 shares only the weakest 12th signal: base `1/9` (`PP.H4 = 0.000` when dropped); uncapped **`9/9`** (`PP.H4 > 0.9`). | **FIXED:** Removed `comps[:8]` cap (uncapped, matching `finemap`). |

### B. Remaining `CLIFF/HEURISTIC` Constants (Kept & Justified Honestly)

| Location | Symbol / Literal | Value | Class | Empirical Probe / Perturbation Evidence | Disposition / Edge Case Covered |
|---|---|---:|---|---|---|
| `_coloc.py:67` | `p1` clip `1e-3..0.25` (`p1_per_snp` declared) | `1e-4` (clip `1e-3..0.25`) | `CLIFF/HEURISTIC` | Borderline `z=6, r=0.72` standalone `coloc`: `p1=2.5e-5` -> `H3_FPR=0.76, H1_FPR=0.16`; `1e-4` -> `0.64 / 0.20`; `4e-4` -> `0.32 / 0.20` (`-44 pp`). | **ACCEPTED (OPEN — tracked for replacement) (irreducible):** Unidentifiable from `N = 1` pair; matches Wallace `coloc.abf` (`1e-4`). `coloc_batch()` learns `(p0..p4)` via EM. |
| `_coloc.py:72` | Standalone `p4_base` frac | `0.05` | `CLIFF/HEURISTIC` | Borderline `z=6, r=0.72` standalone `coloc`: `0.01` -> `H3_FPR=0.20, H1_FPR=0.08`; `0.05` -> `0.64 / 0.20`; `0.20` -> `0.84 / 0.56` (`+64 pp`). | **ACCEPTED (OPEN — tracked for replacement) (irreducible):** Equivalent to Wallace `p12 = 5e-6` (`0.05 * p1`). `coloc_batch()` eliminates it via EM. |
| `_coloc.py` *(removed)* | Min positive modes for `rho` | `10` | `CLIFF/HEURISTIC` | Independent pure nulls: `p=9` gives `0%` non-zero `rho_overlap`; `p=10` gives `31%` non-zero (max `0.80`). | **ACCEPTED (OPEN — tracked for replacement):** Minimum rank guard (`p >= 20` is recommended in `CLAIM.md`). |
| `_coloc.py:629-630` | `coloc_batch` `v_alt` clip (`v_alt1/2` declared) | `64.0` (batch clip `16..1e4`) | `CLIFF/HEURISTIC` (mild) | Borderline `z1=6, z2=2.5` (`H1`, trait 2 `L=0`): `v_alt=16` -> `H1_FPR=0.32`; `64` -> `0.20`; `256` -> `0.20`. | **ACCEPTED (OPEN — tracked for replacement) (irreducible):** Non-null probe variance for `L = 0` single-locus calls; `coloc_batch()` uses median active `E[b^2]`. |
| `_spectral.py:843,1125` | `iso_mask` off-diag tol | `1e-12` | `CLIFF/HEURISTIC` | `p=120, K=12, z~10+N(0,1)`: `eps=0` (`max_off=0`) -> `12` CSs; `eps=1e-15` (`7.68e-14`) -> `12` CSs; `eps=1e-13` (`7.69e-12`) -> **`0` CSs**. | **ACCEPTED (OPEN — tracked for replacement) (disclosed):** Separates exact monomorphic reference variants (`off_abs ~ 0`) from coupled LD; any sharp tolerance creates a boundary at high causal density (`10%`), disclosed in `CLAIM.md`. |
| `_finemap.py:691`, `_multi.py:168` | `min_purity` | `0.5` | `CLIFF/HEURISTIC` (definition) | Drifted cross-ancestry LD: `0.25` -> `cov/pow = 0.59/0.80`; `0.50` -> `0.56/0.70`; `0.75` -> `0.54/0.35` (`-45 pp` power); OOS power `0.93 -> 0.93 -> 0.86`. | **ACCEPTED (OPEN — tracked for replacement) (convention):** Standard `susieR` `min_abs_corr = 0.5` definition of a localized credible set. |
| `_finemap.py:1204,1209`, `_multi.py:458` | `lbf_enter` | `0.5` | `CLIFF/HEURISTIC` (mild) | Drifted cross-ancestry LD: `0.25` -> `0.54/0.70`; `0.5` -> `0.56/0.70`; `1.0` -> `0.57/0.65`; `2.0` -> `0.71/0.75`. Matched AUPRC `1.000 -> 0.998`, weak suppressor recall flat (`0.147`). | **ACCEPTED (OPEN — tracked for replacement):** Permissive Phase-1 entry threshold (final inclusion uses `log(1 + m_eff)`). Raising to `2.0` would need full 1000G `K=12` validation. |
| `_link.py` *(removed)* | `gene_len` floor | `1000.0` bp | `CLIFF/HEURISTIC` | Degenerate `start == end == tss` gene (`TINY_TSS`): `1 bp` -> `0.9690`; `250 bp` -> `0.6936`; `1000 bp` -> `0.5627`; `4000 bp` -> `0.4438` vs `1 bp off` -> `SHORT 0.4584` (1-bp step cliff). | **ACCEPTED (OPEN — tracked for replacement) (needs real V2G check):** Setting floor to `d0 = 10_000` removes the literal, but could alter short real genes (`PSRC1` 3.6 kb, `ANGPTL3` 8.8 kb) and requires full 45-locus real V2G re-check. |
| `_link.py:81-82` | `d0`, TSS decay exponent | `10_000.0`, `0.75` | `CLIFF/HEURISTIC` | Distal coding gene (40 kb): `d0=2.5k -> 40k` moves posterior `0.9867 -> 0.8107`; `decay=0.75 -> 3.0` moves `0.8103 -> 0.9935`. | **ACCEPTED (OPEN — tracked for replacement) (irreducible):** Fixed literature-informed V2G distance decay; requires labeled multi-locus cohort for EM. Disclosed in `CLAIM.md` & `METHOD.md`. |
| `_link.py:85-86` | V2G channel log-odds | `3.5, 1.2` *(5 other weights eliminated in v0.4.0)* | `CLIFF/HEURISTIC` | `coding=1.75 -> 7.0`: `dist_cod` `0.9206 -> 0.9365`; weights directly control relative channel ranking when channels conflict. | **ACCEPTED (OPEN — tracked for replacement) (irreducible):** Disclosed fixed literature-informed V2G log-odds weights (no labeled cohort at single-locus call time). |

### C. `HARMLESS_FLAT` Constants (Verified Under Perturbation)

| Location | Symbol / Literal | Value | Empirical Perturbation Evidence |
|---|---|---:|---|
| `_finemap.py:163` | Student-t `nu` (`4.0 = nu+1`) | `3.0` | `nu = 1.5, 3, 6, 12`: **0.000** delta on matched, OOS, cross-ancestry, corruption, all 4 nulls, weak suppressors (`0.147`), and `float32` LD (`1.00` cov). |
| `_finemap.py:224` | `s_snap` to zero | `2e-5` | `0, 2e-5, 1e-4, 1e-3`: **0.000** delta across all 5 fine-mapping regimes & nulls; `float32` LD `s_hat = 0.00340..0.00341`, cov `1.00`. |
| `_finemap.py:255-263` | LOO `med_ratio` target | `1.05` | `1.00, 1.05, 1.15, 1.20, 1.50`: **0.000** delta across all synthetic regimes & mild OOS `N_ref=500` + 1 flip (`flip_rec=1.00, cov=1.00, other=0.00`). *(Follow-up candidate for `1.00` after real 1000G verification.)* |
| `_finemap.py:247,372` | LOO `tagged` threshold | `1.4` | `1.05, 1.1, 1.4, 2.0`: **0.000** delta on all flip/outlier/coverage metrics (`r^2_loo > 1 - 1/1.4 = 0.29`); weakly tagged pairs (`r=0.52, 0.62`) stayed `0.00` at all values due to BMA penalty. |
| `_finemap.py:314,315,600` | `pi_f, pi_o` (`log(500)`) | `0.002` | `0.0005, 0.002, 0.008` (matched `log(2000/500/125)`): identical on main & moderate corruption (`mod_f=0.95, mod_o=1.00`); `0.008` nudges clustered-flip recall `0.00 -> 0.01`, cov `0.87 -> 0.93`. |
| `_finemap.py:316` | `pi_c` causal protection | `min(0.02, 2/p)` | `0.5×, 1×, 2×`: **0.000** delta across all corruption & matched regimes. |
| `_finemap.py:298,574` | `v_out` floor & quantile | `36.0`, `99.0` | `v_out = 9.0, 36.0, 144.0`: **0.000** delta across all corruption regimes (note `36 = 6^2`, genome-wide spike floor; `q99` dominates on strong signals). |
| `_finemap.py:309` | `v_c` floor | `16.0` | `4^2 = 16`, lower floor below data-driven `max(c_c^2 / a_c^2)` which dominates whenever a real signal exists. |
| `_finemap.py:254,357,565,590` | LOO `s_min, s_max`, floor | `2e-3, 0.95`, `1e-2` | Bracket for 10-step bisection and precision-inversion stability (`2e-3` avoids singular `R^{-1}` in LOO; fallback `1e-2` only if `< max(5, p//20)` tagged SNPs). |
| `_finemap.py:904,905,896` | Drop-CS `thrs`, top-4, 2 rounds | `(0.90, 0.70)`, `4`, `2` | `(0.80, 0.50)` vs `(0.90, 0.70)` vs `(0.95, 0.80)`: matched/OOS/cor/null identical; `(0.80, 0.50)` slightly raised `xanc` `0.56/0.70 -> 0.62/0.75`. Exact ELBO (`> +1e-3`) governs acceptance. |
| `_finemap.py:501`, `_multi.py:206` | CS overlap dedup | `0.5` | Standard Jaccard/overlap-coefficient majority deduplication of duplicate IBSS components. |
| `_finemap.py:1093,1156,1160` | ARD `theta` & score clips | `±6.0`, `±15.0` | Strong binary annotation (15 loci, 100% causal enrichment): `±6` and `±12` give identical `w = 10.237` (in raw units), `mean_pip = 0.998`. |
| `_finemap.py:1137,1148,1245` | ARD `lam` bounds / prune | `1e-4..1e12`, `1e6` | Standard MacKay ARD precision regularization bounds; uninformative features already shrink to `lam >= 1e6`. |
| `_coloc.py:519` | `coloc_batch` Dirichlet `pseudo` | `0.25` | `0.05, 0.25, 1.0`: **0.000** delta on all 5 coloc suites. (Half of Jeffreys' `0.5` symmetric Dirichlet.) |
| `_coloc.py:518` | `coloc_batch` EM init `pi` | `[0.4,0.2,0.2,0.1,0.1]` | Strictly concave mixture EM converges to the same fixed point within `1e-5` (up to 50 iters). |
| `_coloc.py:106,112,348` | `rho` clip | `±0.95` | Prevents `1 / (1 - rho^2)` blow-up; at extreme true `rho = 0.98` (near-duplicate cohorts), base clips `0.9447` vs `0.9731` at `0.99`. |
| `_coloc.py:360` | Overlap switch | `1e-3` | `0.0, 1e-3, 0.05`: **0.000** delta on all coloc suites including borderline `z=6, r=0.72` (both paths share per-SNP `a_l`, `0.05–0.06` nat step). |
| `_multi.py:84` | `rho_grid` | `[0.0, 0.4, 0.75, 0.95]` | Covers independent (`0.0`) through near-identical (`0.95`) cross-ancestry effects; tested extreme opposite-sign (`+9, -9`): `pip[100] = 1.0000`, `n_cs = 1` (via `rho = 0.0`). |
| `_spectral.py:291,322` | `tol_lam` / `tol_null` | `1e-5 * lam_max` | PSD-only sweep (`1e-8..1e-3`): identical; **`4.0 * (-lam_min)` reclassified `CLIFF/HEURISTIC` — see row #12 below.** |
| `_spectral.py:301,339` | `tol_q` nullspace energy floor | `max(1e-4, 1e-5 * q_mean)` | **Reclassified `CLIFF/HEURISTIC` — see row #11 below** (the historical `0.000` delta held only on the initial PSD suite; rank-deficient `K=12` jumps across `5e-5 -> 2e-4`). |
| `_finemap.py:480`, `_multi.py:178` | CS boundary tie-break | `1e-8` | Absorbs `~6e-10` BLAS thread-count rounding (`0/30` multi-ancestry CS diffs across 1/8/32 threads). |
| `_finemap.py:381` | Repair tie damping window | `1e-7` | Identifies exact symmetric LD ties (`score >= best - 1e-7 * max(1, |best|)`). |
| `_finemap.py:666,942`, `_multi.py:356`, `_reference.py:99` | Positive subspace `tol_lam_loc` | `1e-6 * lam_max` | Above `float32` rounding noise (`~1.2e-7`); **`4.0 * (-lam_min)` reclassified `CLIFF/HEURISTIC` — see row #12 below.** |

### D. `DERIVED` Constants & `INFRA/TILE` Constants

- **`DERIVED`:**
  - `_finemap.py:27` `_CHI2_1_MEDIAN = 0.454936423119572` (exact analytical median of $\chi^2_1$).
  - `_finemap.py:819,1169,1198`, `_multi.py:567` `coverage = 0.95` (user-facing nominal reporting default).
  - `_finemap.py:376,471,577`, `_coloc.py:596`, `_multi.py:171` `0.5` (exact Bayes-optimal 0–1 posterior inclusion threshold / MAP odds `1:1`).
  - `_coloc.py:469` `0.2`×5 (`1/5` uniform empty-batch fallback over 5 hypotheses `H0..H4`).
  - All `0.5`, `2.0` Gaussian log-likelihood / quadratic-form factors (Python and C++ `apsidal_core.cpp:40,53,108,109,130,131`).
  - `_finemap.py:163` `4.0 = nu + 1` for Student-t `nu = 3`.
  - `_finemap.py:600` `log(500.0) = -log(0.002)` matching `pi_f = pi_o = 0.002`.
  - IEEE-754 floating-point guards (`1e-12`, `1e-10`, `1e-24`, `1e-300`, `±1e300`, `±1e12`, `-1e9`, `1e-3` `1-s` guard in Python & C++, `0.999999` open-interval clip).
- **`INFRA/TILE`:**
  - `_spectral.py:11-12` `_EIGH_CACHE_MAX_BYTES = 512 * 1024 * 1024` (512 MiB LRU byte budget, retaining `>= 2` entries), `_EIGH_CACHE_BYTES = 0` (runtime counter).
  - `_spectral.py:94,114` `1024` (auto-CUDA float64 `eigh` size threshold; note line 94 uses `n_dim = n_cpl`, line 114 uses `p` for cache key).
  - `_spectral.py:115` `16` (BLAKE2b 128-bit digest size).
  - `_spectral.py:43,47,49,51`, `_coloc.py:429,485` `1e-3` correlation-matrix validation tolerances and `1e100` overflow guard.
  - `_coloc.py:213` `2048` / `512` (exact all-pairs `H3` cutoff vs top-512 fallback above `p = 2048`), `_coloc.py:227` `256` / `4` (default C++ thread count), `_coloc.py:322` `8` (reclassified to `CLIFF/HEURISTIC` and removed on `c3-canon`).
  - Optimization grid sizes & iteration budgets: SER `25/13` (`_finemap.py:64,82`, `_reference.py:35,43`), noise grid `11/9/7/6` (`_finemap.py:194-215`), multi-anc SER `17/9` (`_multi.py:83,114`), bisection `10` (`_finemap.py:261`), Phase-2 `60`, refine `30`, polish `15`, ARD `25×40`, batch EM `4` (`_finemap.py`), coloc EM `50` (`_coloc.py:521`), multi-anc IBSS `50` (`_multi.py:453`), twin-ref `80` (`_reference.py:136`), Phase-1 sweep cadence `6` (`_finemap.py:712`), and convergence tolerances (`1e-4`, `1e-5`, `1e-3`, `1e-2`, `1e-11`, `1e-7`, `1e-6`).
  - `_finemap.py:883`, `_multi.py:406` `max_components = min(p, ceil(2 * m_eff))` (data-driven upper bound, never `L = 10`).

---

## 3. Before (`16e3faa`) vs After (`4cfb702`, `c3-canon`) Verification

| Check / Suite | `16e3faa` (Before) | `4cfb702` (`c3-canon`) | Delta |
|---|---:|---:|---:|
| Strong OOS both-empty shared `coloc` (`mean_rho`, 20/100) | `+0.9302` (max `+0.9367`) | **`+0.2007`** (max `+0.5941`) | `-0.7295` |
| Strong OOS both-empty `H4 -> non-H4` flips (20/100, seed 7) | `1/20` | **`0/20`** | Eliminated |
| Finite-ref pure null `rho_overlap` (`n_ref=200`, true `0.5`, 50 seeds) | `0.4683` | within `-0.001` of base | `-0.0004..-0.0012` (pre-`s2_p`: `0.4659`) |
| Inflated pure null `rho_overlap` (`c=1.6 / 2.0`, true `0.5`, 50 seeds) | `0.4470 / 0.4469` | within `-0.001` of base | `-0.0004..-0.0012` (pre-`s2_p`: `0.4447 / 0.4446`) |
| Empty-fit allele-recoding invariance (`max |Δrho|`) | `0.00e+00` | **`0.00e+00`** | Exact |
| Matched LD (`AUPRC / cov`, 20 loci) | `1.000 / 1.00` | `1.000 / 1.00` | `0.000` |
| `K = 12` recall (`p = 500`, 5 loci) | `1.00` | `1.00` | `0.00` |
| OOS `N_ref=180` (`cov / pow`, 20 loci) | `1.00 / 0.93` | `1.00 / 0.93` | `0.00` |
| Cross-ancestry + 20 mono (`cov / pow`, 20 loci) | `0.56 / 0.70` | `0.56 / 0.70` | `0.00` |
| Corrupted (`cov / pow / flip AUROC / out AUROC`, 20 loci) | `0.95 / 1.00 / 0.952 / 1.000` | `0.95 / 1.00 / 0.952 / 1.000` | `0.000` |
| Pure nulls (`matched / OOS / infl / poly`, 80 loci) | `0.00 / 0.00 / 0.00 / 0.00` | `0.00 / 0.00 / 0.00 / 0.00` | `0.00` |
| Coloc (`bal`, `mul`, `ov`, `oos`, `nref`) | `1.00/0.00`, `0.00/1.00`, `0.00/+0.34`, `1.00/0.00/0.00`, `+0.45` | Identical | `0.00` |
| 12-signal coloc sharing weakest 12th signal (`p=600`, 9 seeds) | `1/9` | **`9/9`** | +8/9 (100% cliff closed) |
| Paired inflated-overlap null `PP.H4 > 0.5` (`n_ref=200, c=2.0, ov=0.8`, /400) | `91` | `97` (`+6/-0`) | `+1.5 pp` (down from `+5.5 pp` pre-`s2_p`) |
| Paired inflated-overlap null `PP.H4 > 0.5` (`matched, c=2.0, ov=0.8`, /400) | `72` | `73` (`+1/-0`) | `+0.25 pp` (down from `+2.0 pp`) |
| Paired inflated-overlap null `PP.H4 > 0.5` (`n_ref=200, c=2.0, ov=0.5`, /400) | `32` | `33` (`+1/-0`) | `+0.25 pp` (down from `+1.0 pp`) |
| Paired inflated-overlap null `PP.H4 > 0.5` (`n_ref=200, c=1.6, ov=0.5`, /400) | `20` | **`19`** (`+0/-1`) | `-0.25 pp` |
| `pytest` (`g++` OMP / `clang++` no-OMP / pure-Python) | 27/27 (26+1) | **31/31 / 31/31 / 30+1** | +4 regression tests |
| C++20 `-Wall -Wextra -Werror` (`clang++` no-OMP & `g++` OMP) | PASS | **PASS** | Unchanged `.cpp` |
| `backend="numpy"` spy on R1 empty-fit path | — | **`0` native calls** | PASS |
| NDA / restricted-token grep on diff & report | `0` hits | **`0` hits** | PASS |

**Diff stat (see `git diff --stat 16e3faa..4cfb702`):** 4 files changed, 141 insertions(+), 22 deletions(-) (`METHOD.md`, `src/apsidal/_coloc.py`, `src/apsidal/_finemap.py`, `tests/test_apsidal.py`). No push, release, or PyPI publish performed.

**Independent review & residual limits:** Passed read-only verification (`0 B3`, `0` new constants, `5` removed, `0` confidentiality hits, `1,440` realistic `n_ref=200/500` coloc pairs identical except `+1` extra correct `H4`). Known residual limits: (a) two shared signals when both fits are empty attenuate only partially (`0.934 -> 0.549` / `0.936 -> 0.632`); (b) when a signal's LD shadow spans most of the locus (`AR(0.98–0.995)`), the median scale absorbs it (`rho_overlap = 0.937`, same as base); (c) on heavily inflated (`c >= 1.6`) overlapped pure nulls, `9` extra false `PP.H4 > 0.5` occur across `2,800` paired trials (`0` at `c <= 1.3`); (d) when a fitted signal, finite reference, and true overlap `0.5–0.8` coincide, `rho_overlap` shrinks to `0.02–0.10` (pre-existing); (e) `test_coloc_inflated_overlap_null_no_collapse` checks mean overlap at `ov = 0.5` rather than the `PP.H4` tail at `ov = 0.8`.

---

## 4. Real-LD 1000 Genomes GRCh38 3-Split Verification (`v0.2.0` vs `v0.2.1`, 8 CPU Threads)

All three disjoint 1,073-case 1000 Genomes GRCh38 suites (`dev_odd`, `blind_even`, `blind_v2`), 45 real GWAS loci, and 117 real GWAS null blocks were re-run at `8` CPU threads (`16e3faa` live parity on `blind_even` matched stored `v0.2.0` with `0` diffs across all keys):

| Split / Metric | `v0.2.0` (`16e3faa`) | `v0.2.1` (`4cfb702`) | Delta |
|---|---:|---:|---:|
| `dev_odd` frozen gates (16/16) & score | PASS (`0.64339`) | **PASS (`0.64212`)** | `-0.00127` |
| `dev_odd` `S2c_oos_highN` `n_cs` / power / AUPRC | `37` / `0.800` / `0.366` | `36` / `0.778` / `0.356` | `-1` CS |
| `dev_odd` `S7d_oos` AUROC / `H4` TPR | `0.9775` / `0.900` | **`1.0000` / `1.000`** | **`+0.0225` / `+0.100`** |
| `dev_odd` `S7d_oos` `mean` / `max |rho_hat|` | `0.0847` / `0.7810` | **`0.0675` / `0.1897`** | **`-0.0172` / `-0.5913`** |
| `dev_odd` `S7d` case 5 `rho_hat` / `PP.H4` | `+0.7810` / `0.000` | **`+0.0821` / `1.000`** | Empty-fit cliff closed |
| `blind_even` frozen gates (16/16) & score | PASS (`0.62980`) | **PASS (`0.63155`)** | **`+0.00175`** |
| `blind_even` `OOS` mean power / AUPRC | `0.4556` / `0.1683` | **`0.4630` / `0.1780`** | **`+0.0074` / `+0.0097`** |
| `blind_even` `S2c_oos_highN` `n_cs` / power / AUPRC | `33` / `0.733` / `0.305` | **`34` / `0.756` / `0.334`** | **`+1` CS (`+0.029` AUPRC)** |
| `blind_even` `S3_xanc` AUPRC | `0.04826` | **`0.04881`** | `+0.00055` |
| `blind_v2` `OOS` mean AUPRC (`S2a` / `S2b`) | `0.1905` (`0.1666` / `0.1115`) | **`0.1909` (`0.1668` / `0.1125`)** | **`+0.0004`** |
| `blind_v2` `S7d_oos` AUROC / FPR / TPR | `1.000` / `0.000` / `1.000` | **`1.000` / `0.000` / `1.000`** | `0.000` |
| All 3 splits nulls (`900` synthetic, `117` real) | `5/900`, `0/117` | **`5/900`, `0/117`** | `0` |
| All 3 splits real GWAS recall & V2G Top-1 | unchanged | **unchanged** (`0.929 / 0.933 / 0.688`) | `0.000` |

## v0.4.0 Update (2026-12-20) — `10` Open Cliffs (`-3` vs `v0.3.1`, `+3` Accepted Declared Priors)

- **Open `CLIFF/HEURISTIC` rows remaining: `10`** (down from `13` in `v0.3.1` and `12` in `v0.3.0`; **2 full rows eliminated** [`min_modes=10`, `gene_len=1000`], **3 single-locus `coloc()` defaults accepted as declared priors**, **5 of 7 V2G channel weights eliminated**, arbitrary `css_cur[:4]` refinement cap removed; **`tol_q` remains open as `#9`** and **adaptive sparse `(64, 1.05)` remains open as `#10`** because rank `64` and flatness ratio `1.05` are still operative on decaying sparse spectra). Exact `v0.3.1 -> v0.4.0` typed AST numeric literal totals (all constants excluding booleans across `src/apsidal/*.py`): `1,617 -> 2,101` (**net `+484`**; vs `v0.3.0` `1,152 -> 2,101`).

### Eliminated & Accepted Rows (vs `v0.3.1`)
| Prior Row | Symbol / Value | Disposition in `v0.4.0` |
|---|---|---|
| `_coloc.py:78` | `min_modes = 10` | **ELIMINATED:** Replaced by Fisher-`z` James-Stein shrinkage `df = sw - 3` (smooth `p=9 -> p=10`). |
| `_link.py:76` | `gene_len` floor `1000.0` bp | **ELIMINATED:** Replaced by smooth geometric-mean TSS + body decay `-0.75 * (log1p(d_tss/d0) + log1p(d_body/d0))`. |
| `_link.py` | 5 V2G weights (`2.5, 2.0, 3.0, 0.5, 0.6`) | **ELIMINATED:** Replaced by Bayes log-odds `-log1p(-p)` / `log1p(...)` (only `3.5, 1.2` coding/exon remain). |
| `_coloc.py:515-518` | `p1_per_snp=1e-4`, `p12_frac=0.05`, `v_alt1=v_alt2=64.0` | **ACCEPTED DECLARED PRIORS (3):** Exposed as validated optional kwargs on `coloc()` (rejecting bool/str/bytes/NaN) with README sensitivity range (`0.25x/1x/4x`); `coloc_batch()` is recommended. |

### Eliminated in `v0.4.1` & Newly Tracked Cliffs
| Row | Symbol / Value | Disposition in `v0.4.1` |
|---|---|---|
| `_finemap.py:208` (in `v0.4.0`) | `has_null`-gated `s = max(s, 1e-5)` | **ELIMINATED in `_estimate_noise_4`:** Single-locus `_estimate_noise_4` now includes explicit/implicit `ker(R)` modes unconditionally when `n_null_tot > 0` (`max(0.0, q0_val)`), eliminating the `tol_q` discontinuity in single-locus `finemap()` (jump `<= 3e-14`). *Note:* `tol_q` remains **OPEN** as row `#9` below because `_estimate_noise_params` (`_finemap.py:229, 367`) is still the primary estimator of `finemap_multi_ancestry` (`_multi.py:395, 488`) and z-cleaning. |
| `_coloc.py:304` (pre-existing since `v0.2.x`) | `k_top = p if p <= 2048 else min(p, 512)` | **NEWLY ADDED OPEN (row `#11`):** Previously treated as a speed-only cutoff; drops 94% of `H3` pairs at `p = 2,049` (`4.2M -> 262k`), jumping `PP.H4` `0.204 -> 0.803` (`+0.599`). Queued for exact tiled `H3` accumulation in `v0.5.0`. |

### Exact 11 Remaining Open `CLIFF/HEURISTIC` Rows (`v0.4.1`)
| # | Location | Symbol / Value | Status / Notes |
|---:|---|---|---|
| 1 | `_coloc.py:67` | `p1` clip `1e-3..0.25` | **OPEN (row #1):** Clip on single-locus `p * p1_per_snp`; `p1_per_snp=1e-4` is an accepted declared prior. |
| 2 | `_coloc.py:629-630` | `coloc_batch` `v_alt` clip `16.0..1e4` | **OPEN (row #2):** Clip on batch median active `E[b^2]`; `v_alt1/2=64.0` are accepted declared priors. |
| 3 | `_spectral.py:843, 1125` | `iso_mask` tol `1e-12` | **OPEN (row #3):** Off-diagonal partition between isolated and coupled variants (plus `col_v^2` tol `1e-12` in `_prepare_factored_ld`). |
| 4 | `_finemap.py:691`, `_multi.py:168` | `min_purity = 0.5` | **OPEN (row #4):** Credible-set minimum pairwise `|r|` reporting convention (matches `susieR`). |
| 5 | `_finemap.py:1204, 1209`, `_multi.py:458` | `lbf_enter = 0.5` | **OPEN (row #5):** Minimum single-effect log-BF to enter a component (shared by `p >= 2` IBSS and the `p = 1` gate at `:1209`). |
| 6 | `_link.py:81-82` | `d0 = 10_000.0`, decay `0.75` | **OPEN (row #6):** Geometric-mean distance scale (`0.75 = 1.5 / 2`). |
| 7 | `_link.py:85-86` | Coding `3.5`, exon `1.2` | **OPEN (row #7):** Remaining 2 V2G log-odds weights after eliminating 5 channel weights in `v0.4.0`. |
| 8 | `_spectral.py:1301, 1339`, `_finemap.py:993, 1319`, `_multi.py:356`, `_reference.py:100` | Indefinite-LD multiplier `4.0` | **OPEN (row #8):** Pre-existing `4.0 * max(0, -lam_min_raw)` (`0.0` on PSD LD). |
| 9 | `_spectral.py:1315, 1361`, `_finemap.py:229, 367` | `tol_q = 1e-10 * max(1.0, q_mean)` | **OPEN (row #9):** Eliminated in single-locus `_estimate_noise_4` (jump `<= 3e-14`), but still live in `_estimate_noise_params` (primary estimator for `finemap_multi_ancestry` at `_multi.py:395, 488` and z-cleaning; `sigma2` steps `1.873 -> 1.000`, `max |dPIP| 0.003–0.108` across 6 rank-deficient multi-ancestry loci). Queued for `v0.5.0`. |
| 10 | `_spectral.py:918, 934, 937, 939, 948` | Sparse adaptive `k_init = 64` & flatness `1.05` | **OPEN (row #10):** Initial/floor Block-Krylov rank `64` and `1.05` flatness ratio (`flat_tail` and `flat_spectrum`, Krylov route `n_cpl > 2,828` only when not a single tie group). Skipped whenever full dense `eigh` is already in hand (`n_cpl <= 2,828` or dense crossover). Overridable via `prepare_spectral_ld(R, max_rank=...)`. |
| 11 | `_coloc.py:304` | `k_top = 2048 -> 512` | **OPEN (row #11, pre-existing):** Above `p = 2,048`, `coloc` switches from exact `p x p` `H3` pairs to top `512 x 512` (dropping 94% of pairs; reproduced jumping `PP.H4` `0.204 -> 0.803` at `p = 2,049`). Queued for exact tiled `H3` accumulation in `v0.5.0`. |

### Added `DERIVED`, `HARMLESS_FLAT` & `INFRA/TILE` Constants (`v0.4.0`–`v0.4.1`)
- **`DERIVED`:**
  - `_STUDENT_T3_GAUSS_SCALE = 0.6296619811716412` (`_spectral.py:1390`, 16-digit root of `E[4 Z^2 / (3 s* + Z^2)] = 1`, residual `-5.55e-16`).
  - `_student_t3_mult_scale(m)` (`_spectral.py:1394-1420`, `v0.4.1`): exact Gaussian-consistent scale `s_m` for `m` pooled modes under multivariate Student-`t` with `nu = 3m` (`E_{Q~chi2_m}[4 (Q/m) / (3 s_m + Q/m)] = 1`), evaluated via shifted log-Gamma quadrature (`193` nodes, `[-max(14, 38/sqrt(a)), 14]`, exp guard `-700.0`) and 12 Newton iterations (`tol = 1e-15`, residual `<= 7.3e-15` for `m = 2..1e7`, `@lru_cache(maxsize=4096)`). Starting guess `max(0.6, 1.0 - 0.5 / m)` is strictly `>= 0.75` for all `m >= 2` and converges independent of `0.6`.
  - `_softplus_scalar(x)` (`_finemap.py:907-912`, `v0.4.1`): IEEE-754 overflow/underflow guard `±30.0` (`exp(-30) = 9.36e-14`, matches `log1p(exp(x))` to float64 precision).
  - `_finemap.py:1272` (`v0.4.1`): fixed `0.95` reference coverage inside the internal drop-and-refit loop so posterior inclusion probabilities (`pip`) are strictly invariant (`0.000e+00`) to caller-requested `coverage`.
  - State 4 local LD-mismatch unit background variance `v_bg = 1.0` (`(P^2)_jj / P_jj^2`) and local LOO extrapolation norm `||w_j||_2^2 = max(0, (P^2)_jj / P_jj^2 - 1)` (`_finemap.py:538-539, 556`, `v0.4.1`, hinge at `1.0` = exact boundary between norm-preserving interpolation `||w||_2 <= 1` and noise-amplifying extrapolation `||w||_2 > 1`; swept `h in {0.5, 1.0, 2.0}`: `blind_even S5c FP = 0/0/0`, `dev_odd S4 TP/FP = 54/4, 56/3, 56/1`).
  - `df = sw - 3.0`; `0.999999` (probability clip preventing `-log(0)`).
- **`HARMLESS_FLAT` (all swept across 6 `dev_odd` families `S1/S1b/S2a/S3/S4/S5c`):**
  - Hill-2 coupling `K = p_tot` (`_spectral.py:1537`) and `_cap(a0) = x^2 / (1 + x^2)` (`_spectral.py:1573`, swept `0.25x..4x` -> identical; `c3_val <= 1e-6` swept `1e-7..1e-5` -> identical).
  - `_finemap.py:204` `s <= 2e-5 and a_res <= 1e-12 and (n_null_tot == 0 or q0_val <= 0.0)` snap: preserves fitted `a_res > 1e-12` at large `p_tot` **and** never snaps when `ker(R)` carries energy (`q0_val > 0.0`), preventing `1e-12` null-mode variance ELBO collapse on rounded `z` (verified on `FactoredLD n=250, p=1,000` rounded to 4/3/2 decimals: `elbo = +7.20e3 / +5.50e3 / +3.77e3`).
  - `pi_m` upper cap `0.5` and floor `pi_o = 0.002` (`_finemap.py:480`, swept `0.25/0.5/0.75` and `0.001/0.002/0.004` -> identical).
  - Exact-rank sparse stop tolerances `1e-4` and `1e-10`; `_sparse_ut_matvec` cutoff `1e-12`; Phase-2 prune `lbfs[i] > 1e-6`.
- **`INFRA/TILE`:** `_DENSE_MAX_P = 32768`; `6 * 8 * n_cpl^2` CUDA VRAM guard; `_SPARSE_MEM_SHARE = 0.25`; `_SPARSE_DENSE_EIGH_MAX_BYTES = 64 MB`; `_SER_NATIVE_MIN_P = 4096` and `nt >= 4`; `0.05 / 10.0` (`_spectral.py:1725`, multi-start init bracket for `mom_t2`); depth-3 Block-Krylov (`oversample = 64`, `krylov_tol = 1e-8`, `max_iter = 200`, tie-group trim `1e-6 * scale`); `LRU maxsize = 4096`; `_norm_chrom` prefix slice `s[:3]` (`_link.py:19`, length of `"chr"`).

### New Numerical Clamp Guard Exemptions (`v0.4.0`–`v0.4.1`)
| Location | Symbol | Value | Class | Evidence | Disposition |
|---|---|---:|---|---|---|
| `_spectral.py:1412` | `s` init floor | `0.6` | `DERIVED` | Newton initial-guess floor `max(0.6, 1.0 - 0.5 / m)` in `_student_t3_mult_scale`; for all `m >= 2`, `1.0 - 0.5 / m >= 0.75 > 0.6` and Newton converges to the unique root to `< 1e-15`. | **EXEMPT / ACCEPTED** |
| `_finemap.py:208` | `s_floor` *(removed in `_estimate_noise_4`)* | `1e-05` | `DERIVED` | Removed when `_estimate_noise_4` dropped the `has_null`-gated `max(s, 1e-5)` floor in `v0.4.1` (still present in `_estimate_noise_params` at `:367`). | **ELIMINATED (main path)** |
| `_finemap.py:278,309,326` | `s2_floor` | `0.001` | `DERIVED` | Pre-existing `1/(1 - s)` denominator guard (`1e-3`). | **EXEMPT / ACCEPTED** |
| `_finemap.py:480` | `pi_m` bounds | `0.002` | `HARMLESS_FLAT` | Reuses existing `pi_o = 0.002` floor and `0.5` majority cap (`0.25/0.5/0.75` and `0.001/0.002/0.004` identical). | **EXEMPT / ACCEPTED** |
| `_link.py:211` | `eqtl_gene_pp` clip | `0.999999` | `DERIVED` | IEEE-754 probability clip preventing `-log1p(-1.0) = +inf`. | **EXEMPT / ACCEPTED** |
| `_link.py:212` | `eqtl_snp_pp` clip | `0.999999` | `DERIVED` | IEEE-754 probability clip preventing `-log1p(-1.0) = +inf`. | **EXEMPT / ACCEPTED** |
