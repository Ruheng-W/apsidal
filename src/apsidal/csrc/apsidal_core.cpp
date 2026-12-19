// Portable C++20 numeric kernels for APSIDAL (Apache-2.0).
// Disjoint-slice parallelism guarantees bit-identical output across thread counts (1t == Nt).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {

// Exact vectorized SER marginal log-BF objective across a prior-variance grid v_grid[0..G-1].
// Parallelized strictly over disjoint grid indices g in [0, G).
void apsidal_ser_grid_f64(
    const double* a,
    const double* z2,
    const double* lp,
    int32_t m,
    const double* v_grid,
    int32_t G,
    double lp_norm,
    double* out_obj,
    int32_t n_threads
) {
    if (m <= 0 || G <= 0) {
        return;
    }
#ifdef _OPENMP
    const int nt = (n_threads > 0) ? static_cast<int>(n_threads) : 1;
    #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1 && G >= 4)
#else
    (void)n_threads;
#endif
    for (int32_t g = 0; g < G; ++g) {
        const double v = v_grid[g];
        double mx = -std::numeric_limits<double>::infinity();
        for (int32_t j = 0; j < m; ++j) {
            const double av = v * a[j];
            const double lbf = 0.5 * (-std::log1p(av) + z2[j] * (av / (1.0 + av)));
            const double val = lp[j] + lbf;
            if (val > mx) {
                mx = val;
            }
        }
        if (!std::isfinite(mx)) {
            out_obj[g] = mx;
            continue;
        }
        double acc = 0.0;
        for (int32_t j = 0; j < m; ++j) {
            const double av = v * a[j];
            const double lbf = 0.5 * (-std::log1p(av) + z2[j] * (av / (1.0 + av)));
            acc += std::exp((lp[j] + lbf) - mx);
        }
        out_obj[g] = (mx + std::log(acc)) - lp_norm;
    }
}

// Exact all-pairs (i != j) overlap-adjusted 2x2 bivariate H3 logsumexp, returning one
// exact row reduction per i in [0, k1-1]. Zero O(k1 * k2) heap allocation.
// Parallelized strictly over disjoint row indices i for exact 1t == Nt bit-identity.
void apsidal_coloc_h3_rows_f64(
    const double* m11,
    const double* m22,
    const double* s1,
    const double* s2,
    const double* lp1,
    const double* lp2,
    const double* A12,
    const int64_t* idx1,
    const int64_t* idx2,
    int32_t k1,
    int32_t k2,
    double sqrt_v12,
    double* out_row_lse,
    int32_t n_threads
) {
    if (k1 <= 0 || k2 <= 0) {
        return;
    }
#ifdef _OPENMP
    const int nt = (n_threads > 0) ? static_cast<int>(n_threads) : 1;
    #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1 && k1 >= 16)
#else
    (void)n_threads;
#endif
    for (int32_t i = 0; i < k1; ++i) {
        const double a_i = m11[i];
        const double s1_i = s1[i];
        const double s1_sq = s1_i * s1_i;
        const double lp1_i = lp1[i];
        const int64_t id_i = idx1[i];
        const double* row_a12 = A12 + static_cast<std::size_t>(i) * static_cast<std::size_t>(k2);

        double mx = -std::numeric_limits<double>::infinity();
        for (int32_t j = 0; j < k2; ++j) {
            if (id_i == idx2[j]) {
                continue;
            }
            const double b_j = m22[j];
            const double m12 = row_a12[j] * sqrt_v12;
            double det = a_i * b_j - m12 * m12;
            if (det < 1e-12) {
                det = 1e-12;
            }
            const double s2_j = s2[j];
            const double quad = (b_j * s1_sq + a_i * (s2_j * s2_j) - 2.0 * m12 * s1_i * s2_j) / det;
            const double val = 0.5 * (-std::log(det) + quad) + lp1_i + lp2[j];
            if (val > mx) {
                mx = val;
            }
        }
        if (!std::isfinite(mx)) {
            out_row_lse[i] = mx;
            continue;
        }
        double acc = 0.0;
        for (int32_t j = 0; j < k2; ++j) {
            if (id_i == idx2[j]) {
                continue;
            }
            const double b_j = m22[j];
            const double m12 = row_a12[j] * sqrt_v12;
            double det = a_i * b_j - m12 * m12;
            if (det < 1e-12) {
                det = 1e-12;
            }
            const double s2_j = s2[j];
            const double quad = (b_j * s1_sq + a_i * (s2_j * s2_j) - 2.0 * m12 * s1_i * s2_j) / det;
            const double val = 0.5 * (-std::log(det) + quad) + lp1_i + lp2[j];
            acc += std::exp(val - mx);
        }
        out_row_lse[i] = mx + std::log(acc);
    }
}

// Exact Gaussian profile-ML grid evaluation for Sigma = sigma2*((1-s)*R + s*I + g*R^2)
// subject to sigma2 * (1 - s) >= 1. Disjoint-slice parallelism over flattened grid cells.
void apsidal_spectral_grid_f64(
    const double* lam,
    const double* qa,
    int32_t m,
    const double* s_vals,
    int32_t ns,
    const double* g_vals,
    int32_t ng,
    double* out_s2,
    double* out_nll,
    int32_t n_threads
) {
    const int32_t total = ns * ng;
    if (m <= 0 || total <= 0) {
        return;
    }
    const double inv_m = 1.0 / static_cast<double>(m);
#ifdef _OPENMP
    const int nt = (n_threads > 0) ? static_cast<int>(n_threads) : 1;
    #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1 && total >= 8)
#else
    (void)n_threads;
#endif
    for (int32_t flat = 0; flat < total; ++flat) {
        const int32_t si = flat / ng;
        const int32_t gi = flat % ng;
        const double sv = s_vals[si];
        const double gv = g_vals[gi];
        const double one_m_s = 1.0 - sv;
        double sum_log = 0.0;
        double sum_rk = 0.0;
        for (int32_t k = 0; k < m; ++k) {
            const double lk = lam[k];
            double gk = one_m_s * lk + sv + gv * lk * lk;
            if (gk < 1e-12) {
                gk = 1e-12;
            }
            sum_log += std::log(gk);
            sum_rk += qa[k] / gk;
        }
        const double ratio = sum_rk * inv_m;
        const double s2_floor = 1.0 / ((one_m_s > 1e-3) ? one_m_s : 1e-3);
        const double s2 = (ratio > s2_floor) ? ratio : s2_floor;
        out_s2[flat] = s2;
        out_nll[flat] = sum_log * inv_m + std::log(s2) + ratio / s2;
    }
}

int32_t apsidal_has_openmp(void) {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

}  // extern "C"
