"""Cached spectral decomposition, matrix-free LD operators, and input validation utilities."""
from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator

_EIGH_CACHE_MAX_BYTES = 512 * 1024 * 1024  # 512 MiB byte budget
_EIGH_CACHE_BYTES = 0
_EIGH_CACHE: OrderedDict[tuple[Any, ...], tuple[int, "SpectralLD"]] = OrderedDict()

_DENSE_MAX_P = 32768


class FactoredLD:
    """Factored reference-panel LD representation R = X^T X / n_ref (unit diagonal).

    Parameters
    ----------
    X : array-like of shape (n_ref, p)
        Reference genotype/haplotype matrix whose polymorphic columns have unit
        mean-square (mean(X[:, j]^2) == 1 within 1e-3). Zero-variance columns
        (mean(X[:, j]^2) <= 1e-12) represent isolated/monomorphic variants with
        unit diagonal and zero off-diagonal correlation.
    """

    def __init__(self, X: np.ndarray) -> None:
        X_arr = np.ascontiguousarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"FactoredLD X must be 2D (n_ref, p), got shape {X_arr.shape}")
        n_ref, p = X_arr.shape
        if n_ref < 1 or p < 1:
            raise ValueError(f"FactoredLD X must be non-empty, got shape {X_arr.shape}")
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("FactoredLD X contains non-finite values")
        col_var = np.sum(X_arr * X_arr, axis=0) / float(n_ref)
        zero_mask = col_var <= 1e-12
        nz = ~zero_mask
        if np.any(nz) and float(np.max(np.abs(col_var[nz] - 1.0))) > 1e-3:
            raise ValueError(
                "FactoredLD non-zero columns must have unit mean-square "
                "(max |mean(X[:, j]^2) - 1| > 1e-3)"
            )
        if np.any(zero_mask):
            X_arr = X_arr.copy()
            X_arr[:, zero_mask] = 0.0
        self.X = X_arr
        self.n_ref = int(n_ref)
        self.p = int(p)
        self.shape = (self.p, self.p)
        self.zero_mask = zero_mask

    def rmatvec(self, v: np.ndarray) -> np.ndarray:
        v_arr = np.asarray(v, dtype=np.float64)
        out = (self.X.T @ (self.X @ v_arr)) / float(self.n_ref)
        if np.any(self.zero_mask):
            out[self.zero_mask] = v_arr[self.zero_mask]
        return out

    def rmatmat(self, V: np.ndarray) -> np.ndarray:
        V_arr = np.asarray(V, dtype=np.float64)
        out = (self.X.T @ (self.X @ V_arr)) / float(self.n_ref)
        if np.any(self.zero_mask):
            out[self.zero_mask, :] = V_arr[self.zero_mask, :]
        return out

    def __matmul__(self, other: np.ndarray) -> np.ndarray:
        arr = np.asarray(other, dtype=np.float64)
        if arr.ndim == 1:
            return self.rmatvec(arr)
        return self.rmatmat(arr)

    def columns(self, idx: np.ndarray | list[int]) -> np.ndarray:
        idx_a = np.asarray(idx, dtype=np.int64)
        cols = (self.X.T @ self.X[:, idx_a]) / float(self.n_ref)
        np.clip(cols, -1.0, 1.0, out=cols)
        cols[idx_a, np.arange(idx_a.size)] = 1.0
        return cols

    def submatrix(self, idx1: np.ndarray | list[int], idx2: np.ndarray | list[int]) -> np.ndarray:
        i1 = np.asarray(idx1, dtype=np.int64)
        i2 = np.asarray(idx2, dtype=np.int64)
        sub = (self.X[:, i1].T @ self.X[:, i2]) / float(self.n_ref)
        np.clip(sub, -1.0, 1.0, out=sub)
        same = i1[:, None] == i2[None, :]
        if np.any(same):
            sub[same] = 1.0
        return sub


def _is_sparse_ld(R: Any) -> bool:
    return bool(sp.issparse(R))


def _is_matrix_free_ld(R: Any) -> bool:
    return isinstance(R, (FactoredLD, LinearOperator)) or _is_sparse_ld(R)


@dataclass(frozen=True)
class SpectralLD:
    """Symmetrized LD matrix (or matrix-free operator) and its exact or thin eigendecomposition."""

    R: np.ndarray | None
    U: np.ndarray
    U2: np.ndarray
    lam: np.ndarray
    is_isolated: np.ndarray
    lam_min_raw: float
    m_eff: float
    rank_pos: int
    p: int = 0
    n_null_implicit: int = 0
    lam_tail: float = 0.0
    u2_row_sum: np.ndarray | None = None
    r2_diag: np.ndarray | None = None
    ritz_residual: float = 0.0
    _ld_op: Any = None

    def __post_init__(self) -> None:
        if self.p == 0:
            object.__setattr__(self, "p", int(self.U.shape[0]))

    @property
    def is_thin(self) -> bool:
        return self.n_null_implicit > 0

    @property
    def shape(self) -> tuple[int, int]:
        return (self.p, self.p)

    @property
    def ndim(self) -> int:
        return 2

    def rmatvec(self, v: np.ndarray) -> np.ndarray:
        v_arr = np.asarray(v, dtype=np.float64)
        if self.R is not None:
            return self.R @ v_arr
        op = self._ld_op
        if isinstance(op, FactoredLD):
            return op.rmatvec(v_arr)
        if _is_sparse_ld(op):
            return np.asarray(op @ v_arr, dtype=np.float64).ravel()
        if isinstance(op, LinearOperator):
            return np.asarray(op.matvec(v_arr), dtype=np.float64).ravel()
        raise RuntimeError("SpectralLD has neither dense R nor matrix-free operator")

    def rmatmat(self, V: np.ndarray) -> np.ndarray:
        V_arr = np.asarray(V, dtype=np.float64)
        if self.R is not None:
            return self.R @ V_arr
        op = self._ld_op
        if isinstance(op, FactoredLD):
            return op.rmatmat(V_arr)
        if _is_sparse_ld(op):
            return np.asarray(op @ V_arr, dtype=np.float64)
        if isinstance(op, LinearOperator):
            return np.asarray(op.matmat(V_arr), dtype=np.float64)
        raise RuntimeError("SpectralLD has neither dense R nor matrix-free operator")

    def columns(self, idx: np.ndarray | list[int]) -> np.ndarray:
        idx_a = np.asarray(idx, dtype=np.int64)
        if self.R is not None:
            return self.R[:, idx_a]
        op = self._ld_op
        if isinstance(op, FactoredLD):
            return op.columns(idx_a)
        if _is_sparse_ld(op):
            cols = op[:, idx_a].toarray().astype(np.float64, copy=False)
            np.clip(cols, -1.0, 1.0, out=cols)
            cols[idx_a, np.arange(idx_a.size)] = 1.0
            return cols
        if isinstance(op, LinearOperator):
            cols = np.empty((self.p, idx_a.size), dtype=np.float64)
            e = np.zeros(self.p, dtype=np.float64)
            for c_i, j in enumerate(idx_a):
                e[j] = 1.0
                cols[:, c_i] = np.asarray(op.matvec(e), dtype=np.float64).ravel()
                e[j] = 0.0
            np.clip(cols, -1.0, 1.0, out=cols)
            cols[idx_a, np.arange(idx_a.size)] = 1.0
            return cols
        raise RuntimeError("SpectralLD has neither dense R nor matrix-free operator")

    def submatrix(self, idx1: np.ndarray | list[int], idx2: np.ndarray | list[int]) -> np.ndarray:
        i1 = np.asarray(idx1, dtype=np.int64)
        i2 = np.asarray(idx2, dtype=np.int64)
        if self.R is not None:
            return self.R[np.ix_(i1, i2)]
        op = self._ld_op
        if isinstance(op, FactoredLD):
            return op.submatrix(i1, i2)
        if _is_sparse_ld(op):
            sub = op[i1, :][:, i2].toarray().astype(np.float64, copy=False)
            np.clip(sub, -1.0, 1.0, out=sub)
            same = i1[:, None] == i2[None, :]
            if np.any(same):
                sub[same] = 1.0
            return sub
        if isinstance(op, LinearOperator):
            return self.columns(i2)[i1, :]
        raise RuntimeError("SpectralLD has neither dense R nor matrix-free operator")

    def precision_diag(self, inv_d: np.ndarray, inv_d_tail: float = 0.0) -> np.ndarray:
        if not self.is_thin:
            return self.U2 @ inv_d
        rem = 1.0 - self.u2_row_sum
        return self.U2 @ inv_d + rem * inv_d_tail

    def precision_matvec(
        self,
        z_vec: np.ndarray,
        uz: np.ndarray,
        inv_d: np.ndarray,
        inv_d_tail: float = 0.0,
    ) -> np.ndarray:
        if not self.is_thin:
            return self.U @ (uz * inv_d)
        return self.U @ (uz * (inv_d - inv_d_tail)) + inv_d_tail * z_vec

    def a_diag(self, lam_clean: np.ndarray, inv_d: np.ndarray, inv_d_tail: float = 0.0) -> np.ndarray:
        if not self.is_thin or self.lam_tail <= 0.0:
            return self.U2 @ ((lam_clean * lam_clean) * inv_d)
        w = lam_clean * inv_d
        w_tail = self.lam_tail * inv_d_tail
        return np.maximum(self.U2 @ (lam_clean * (w - w_tail)) + w_tail, 0.0)

    def c_matvec(
        self,
        r_vec: np.ndarray | None,
        ur: np.ndarray,
        lam_clean: np.ndarray,
        inv_d: np.ndarray,
        inv_d_tail: float = 0.0,
    ) -> np.ndarray:
        if not self.is_thin or self.lam_tail <= 0.0:
            return self.U @ ((lam_clean * inv_d) * ur)
        w = lam_clean * inv_d
        w_tail = self.lam_tail * inv_d_tail
        return self.U @ ((w - w_tail) * ur) + w_tail * r_vec

    def rp_diag(self, lam_clean: np.ndarray, inv_d: np.ndarray, inv_d_tail: float = 0.0) -> np.ndarray:
        if not self.is_thin or self.lam_tail <= 0.0:
            return self.U2 @ (lam_clean * inv_d)
        w = lam_clean * inv_d
        w_tail = self.lam_tail * inv_d_tail
        return self.U2 @ (w - w_tail) + w_tail

    def tail_energy_from_z(self, z_vec: np.ndarray, uz: np.ndarray) -> float:
        if not self.is_thin:
            return 0.0
        return max(0.0, float(np.dot(z_vec, z_vec)) - float(np.dot(uz, uz)))


def validate_z_R(z: np.ndarray, R: Any) -> tuple[np.ndarray, Any]:
    """Validate summary z-scores and LD correlation matrix/operator, raising ValueError on bad input."""
    z_arr = np.asarray(z, dtype=np.float64)
    if z_arr.ndim != 1:
        raise ValueError(f"z must be 1D, got shape {z_arr.shape}")
    p = z_arr.shape[0]
    if p == 0:
        raise ValueError("z must be non-empty")
    if not np.all(np.isfinite(z_arr)):
        raise ValueError("z contains non-finite values")
    if np.any(np.abs(z_arr) > 1e100):
        raise ValueError("z contains values exceeding float64 square-safe limit (1e100)")

    if isinstance(R, SpectralLD):
        if R.p != p:
            raise ValueError(f"SpectralLD p={R.p} != z length {p}")
        return z_arr.copy(), R

    if isinstance(R, FactoredLD):
        if R.p != p:
            raise ValueError(f"FactoredLD must have p={p} columns, got {R.p}")
        return z_arr.copy(), R

    if _is_sparse_ld(R):
        if R.ndim != 2 or R.shape != (p, p):
            raise ValueError(f"Sparse R must have shape ({p}, {p}), got {R.shape}")
        R_csr = R.tocsr().astype(np.float64, copy=False)
        if R_csr.nnz > 0:
            if not np.all(np.isfinite(R_csr.data)):
                raise ValueError("Sparse R contains non-finite values")
            if float(np.max(np.abs(R_csr.data))) > 1.0 + 1e-3:
                raise ValueError("Sparse R entries must lie in [-1, 1] (within 1e-3 tolerance)")
            diff_sp = (R_csr - R_csr.T).tocsr()
            if diff_sp.nnz > 0 and float(np.max(np.abs(diff_sp.data))) > 1e-3:
                raise ValueError("Sparse R must be symmetric (max |R - R^T| > 1e-3)")
        diag = R_csr.diagonal()
        if float(np.max(np.abs(diag - 1.0))) > 1e-3:
            raise ValueError("Sparse R must have unit diagonal (max |diag(R) - 1| > 1e-3)")
        return z_arr.copy(), R_csr

    if isinstance(R, LinearOperator):
        if R.shape != (p, p):
            raise ValueError(f"LinearOperator R must have shape ({p}, {p}), got {R.shape}")
        e0 = np.zeros(p, dtype=np.float64)
        e0[0] = 1.0
        v0 = np.asarray(R.matvec(e0), dtype=np.float64).ravel()
        if v0.shape != (p,) or not np.all(np.isfinite(v0)):
            raise ValueError("LinearOperator R.matvec returned invalid or non-finite output")
        if abs(float(v0[0]) - 1.0) > 1e-3:
            raise ValueError("LinearOperator R must have unit diagonal (|R[0, 0] - 1| > 1e-3)")
        return z_arr.copy(), R

    # Check shape before converting/copying dense R so oversized views fail immediately with zero allocation
    r_shape = getattr(R, "shape", None)
    if r_shape is not None:
        if len(r_shape) != 2 or tuple(int(s) for s in r_shape) != (p, p):
            raise ValueError(f"R must have shape ({p}, {p}), got {r_shape}")
        if p >= _DENSE_MAX_P:
            raise ValueError(
                f"Dense p x p LD matrix with p={p} >= {_DENSE_MAX_P} is not supported "
                f"(requires ~{8 * p * p / 1e9:.1f} GB). Pass a FactoredLD(X), scipy.sparse matrix, "
                f"or scipy.sparse.linalg.LinearOperator instead."
            )
    elif p >= _DENSE_MAX_P:
        raise ValueError(
            f"Dense p x p LD matrix with p={p} >= {_DENSE_MAX_P} is not supported "
            f"(requires ~{8 * p * p / 1e9:.1f} GB). Pass a FactoredLD(X), scipy.sparse matrix, "
            f"or scipy.sparse.linalg.LinearOperator instead."
        )

    R_arr = np.asarray(R, dtype=np.float64)
    if R_arr.ndim != 2 or R_arr.shape != (p, p):
        raise ValueError(f"R must have shape ({p}, {p}), got {R_arr.shape}")
    if not np.all(np.isfinite(R_arr)):
        raise ValueError("R contains non-finite values")
    if float(np.max(np.abs(R_arr - R_arr.T))) > 1e-3:
        raise ValueError("R must be symmetric (max |R - R^T| > 1e-3)")
    if float(np.max(np.abs(np.diag(R_arr) - 1.0))) > 1e-3:
        raise ValueError("R must have unit diagonal (max |diag(R) - 1| > 1e-3)")
    if float(np.max(np.abs(R_arr))) > 1.0 + 1e-3:
        raise ValueError("R entries must lie in [-1, 1] (within 1e-3 tolerance)")
    return z_arr.copy(), R_arr


def validate_runtime_args(
    device: str | None,
    backend: str | None,
    n_threads: int | None,
) -> tuple[str | None, str, int]:
    """Validate public runtime controls (device, backend, n_threads)."""
    if device is not None and device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device must be one of None, 'auto', 'cpu', 'cuda'; got {device!r}")
    if backend is not None and backend not in ("auto", "cpp", "numpy"):
        raise ValueError(f"backend must be one of None, 'auto', 'cpp', 'numpy'; got {backend!r}")
    be = "auto" if backend is None else str(backend)
    if be == "cpp":
        from . import _native
        if not _native.native_available():
            raise RuntimeError("backend='cpp' requested, but optional C++20 accelerator is not built")
    if n_threads is None:
        nt = 1
    else:
        if isinstance(n_threads, bool) or not isinstance(n_threads, (int, np.integer)) or int(n_threads) < 1:
            raise ValueError(f"n_threads must be a positive integer or None; got {n_threads!r}")
        nt = int(n_threads)
    return device, be, nt


def validate_optional_n(n: float | None, name: str = "n") -> float | None:
    if n is None:
        return None
    if isinstance(n, bool):
        raise ValueError(f"{name} must be a positive finite number")
    nv = float(n)
    if not np.isfinite(nv) or nv <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {n!r}")
    return nv


def _want_cuda(device: str | None, n_dim: int) -> bool:
    if device == "cpu":
        return False
    if device == "cuda" or (device in (None, "auto") and n_dim >= 1024):
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:
            return False
    return False


def _check_cuda_vram(p: int, n_dim: int, device: str | None) -> None:
    """Verify CUDA has >= 6 * 8 * n_dim^2 free VRAM for dense eigh, raising ValueError if not."""
    if device == "cuda" and p >= _DENSE_MAX_P:
        raise ValueError(
            f"Dense CUDA eigendecomposition for p={p} >= {_DENSE_MAX_P} is not supported. "
            "Pass a FactoredLD(X), scipy.sparse matrix, or scipy.sparse.linalg.LinearOperator instead."
        )
    try:
        import torch
        if torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info()
            req_bytes = 6 * 8 * n_dim * n_dim
            if free_bytes < req_bytes:
                raise ValueError(
                    f"Dense CUDA eigendecomposition for p={p} requires ~{req_bytes / 1e9:.2f} GB VRAM, "
                    f"but only {free_bytes / 1e9:.2f} GB is free. Pass a FactoredLD(X), scipy.sparse matrix, "
                    "or scipy.sparse.linalg.LinearOperator instead."
                )
    except ValueError:
        raise
    except Exception:
        pass


def clear_ld_cache() -> None:
    global _EIGH_CACHE_BYTES
    _EIGH_CACHE.clear()
    _EIGH_CACHE_BYTES = 0


def _canonicalize_signs(U: np.ndarray) -> np.ndarray:
    """Deterministic sign canonicalization: largest-magnitude entry of each column is positive."""
    k = U.shape[1]
    if k == 0:
        return U
    max_idx = np.argmax(np.abs(U), axis=0)
    signs = np.sign(U[max_idx, np.arange(k)])
    signs[signs == 0.0] = 1.0
    return U * signs[None, :]


def _cache_put(key: tuple[Any, ...], spec: SpectralLD) -> None:
    global _EIGH_CACHE_BYTES
    nbytes = int(
        (spec.R.nbytes if spec.R is not None else 0)
        + spec.U.nbytes
        + spec.U2.nbytes
        + spec.lam.nbytes
        + spec.is_isolated.nbytes
        + (spec.u2_row_sum.nbytes if spec.u2_row_sum is not None else 0)
        + (spec.r2_diag.nbytes if spec.r2_diag is not None else 0)
    )
    while len(_EIGH_CACHE) >= 2 and (_EIGH_CACHE_BYTES + nbytes) > _EIGH_CACHE_MAX_BYTES:
        _, (old_sz, _) = _EIGH_CACHE.popitem(last=False)
        _EIGH_CACHE_BYTES -= old_sz
    # Always retain at least the 2 most recent entries so same-LD and two-LD coloc(R1, R2)
    # on loci larger than 512 MiB (e.g. p = 5,000) do not self-evict and recompute eigh.
    _EIGH_CACHE[key] = (nbytes, spec)
    _EIGH_CACHE_BYTES += nbytes


def _prepare_factored_ld(R: FactoredLD, device: str | None = None) -> SpectralLD:
    """Exact thin spectral decomposition of R = X^T X / n_ref via tiny n_ref x n_ref Gram eigh."""
    p = R.p
    n_ref = R.n_ref
    want_cuda_key = (device == "cuda") or (device in (None, "auto") and n_ref >= 1024)
    digest = hashlib.blake2b(R.X.ravel().view(np.uint8), digest_size=16).digest()
    key = ("factored", n_ref, p, want_cuda_key, digest)
    cached = _EIGH_CACHE.get(key)
    if cached is not None:
        _EIGH_CACHE.move_to_end(key)
        return cached[1]

    if p == 1:
        spec = SpectralLD(
            R=None,
            U=np.ones((1, 1), dtype=np.float64),
            U2=np.ones((1, 1), dtype=np.float64),
            lam=np.ones(1, dtype=np.float64),
            is_isolated=np.ones(1, dtype=bool),
            lam_min_raw=1.0,
            m_eff=1.0,
            rank_pos=1,
            p=1,
            n_null_implicit=0,
            lam_tail=0.0,
            u2_row_sum=np.ones(1, dtype=np.float64),
            r2_diag=np.ones(1, dtype=np.float64),
            ritz_residual=0.0,
            _ld_op=R,
        )
        _cache_put(key, spec)
        return spec

    def _gram_eigh(X_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        G = (X_sub @ X_sub.T) / float(n_ref)
        G = 0.5 * (G + G.T)
        use_cuda = _want_cuda(device, n_ref)
        if use_cuda:
            import torch
            tG = torch.from_numpy(G).to(device="cuda", dtype=torch.float64)
            tv, tw = torch.linalg.eigh(tG)
            vg, wg = tv.cpu().numpy(), tw.cpu().numpy()
        else:
            vg, wg = eigh(G, check_finite=False)
        lam_max_g = max(1e-12, float(vg[-1])) if vg.size > 0 else 1.0
        tol_g = 1e-12 * max(1.0, lam_max_g)
        pos_g = vg > tol_g
        if not np.any(pos_g):
            return np.zeros(0, dtype=np.float64), np.zeros((X_sub.shape[1], 0), dtype=np.float64)
        lp = vg[pos_g]
        wp = wg[:, pos_g]
        up = (X_sub.T @ wp) / np.sqrt(float(n_ref) * lp)[None, :]
        return lp, up

    iso_mask = R.zero_mask.copy()
    cpl_idx = np.flatnonzero(~iso_mask)
    lam_cpl = np.zeros(0, dtype=np.float64)
    U_cpl_sub = np.zeros((cpl_idx.size, 0), dtype=np.float64)
    if cpl_idx.size > 0:
        X_cpl = R.X if not np.any(iso_mask) else R.X[:, cpl_idx]
        lam_cpl, U_cpl_sub = _gram_eigh(X_cpl)
        # Check for any non-zero columns that are orthogonal to all other coupled columns
        if lam_cpl.size > 0:
            r2_cpl = (U_cpl_sub * U_cpl_sub) @ (lam_cpl * lam_cpl)
            col_v = np.sum(X_cpl * X_cpl, axis=0) / float(n_ref)
            extra_iso = (r2_cpl - col_v * col_v) <= 1e-12
            if np.any(extra_iso):
                iso_mask[cpl_idx[extra_iso]] = True
                cpl_idx = np.flatnonzero(~iso_mask)
                if cpl_idx.size > 0:
                    lam_cpl, U_cpl_sub = _gram_eigh(R.X[:, cpl_idx])
                else:
                    lam_cpl = np.zeros(0, dtype=np.float64)
                    U_cpl_sub = np.zeros((0, 0), dtype=np.float64)

    U_cpl_sub = _canonicalize_signs(U_cpl_sub)
    iso_idx = np.flatnonzero(iso_mask)
    n_iso = int(iso_idx.size)
    r_cpl = int(lam_cpl.size)
    k_tot = r_cpl + n_iso

    vals = np.empty(k_tot, dtype=np.float64)
    vecs = np.zeros((p, k_tot), dtype=np.float64)
    is_isolated = np.zeros(k_tot, dtype=bool)
    if r_cpl > 0:
        vals[:r_cpl] = lam_cpl
        if n_iso == 0:
            vecs[:, :r_cpl] = U_cpl_sub
        else:
            vecs[cpl_idx, :r_cpl] = U_cpl_sub
    if n_iso > 0:
        vals[r_cpl:] = 1.0
        vecs[iso_idx, np.arange(r_cpl, k_tot)] = 1.0
        is_isolated[r_cpl:] = True

    ord_e = np.argsort(vals, kind="mergesort")
    vals = vals[ord_e]
    vecs = vecs[:, ord_e]
    is_isolated = is_isolated[ord_e]

    n_null_imp = int(p - k_tot)
    lam_min_raw = 0.0 if n_null_imp > 0 else (float(vals[0]) if vals.size > 0 else 0.0)
    lam = np.maximum(vals, 0.0)
    tol_pos = 1e-10 * max(1.0, float(lam[-1]) if lam.size > 0 else 1.0)
    rank_pos = int(np.sum(lam > tol_pos))
    lam_sum = float(np.sum(lam))
    if lam_sum > 0.0:
        m_eff = float((np.sum(np.sqrt(lam))) ** 2 / lam_sum)
    else:
        m_eff = float(p)
    m_eff = float(np.clip(m_eff, 1.0, float(p)))

    U2 = vecs * vecs
    u2_row_sum = np.clip(np.sum(U2, axis=1), 0.0, 1.0)
    r2_diag = U2 @ (lam * lam)

    spec = SpectralLD(
        R=None,
        U=vecs,
        U2=U2,
        lam=lam,
        is_isolated=is_isolated,
        lam_min_raw=lam_min_raw,
        m_eff=m_eff,
        rank_pos=max(1, rank_pos),
        p=p,
        n_null_implicit=n_null_imp,
        lam_tail=0.0,
        u2_row_sum=u2_row_sum,
        r2_diag=r2_diag,
        ritz_residual=0.0,
        _ld_op=R,
    )
    _cache_put(key, spec)
    return spec


def _orth_against_blocks(V: np.ndarray, Q_list: list[np.ndarray], tol_drop: float = 1e-8) -> np.ndarray:
    """Two-pass classical Gram-Schmidt against Q_list, followed by Gram-eigh rank filtering."""
    n_rows = V.shape[0]
    used = sum(Q.shape[1] for Q in Q_list)
    rem = n_rows - used
    if V.shape[1] == 0 or rem <= 0:
        return np.zeros((n_rows, 0), dtype=np.float64)
    W = V.copy()
    for _ in range(2):
        for Q in Q_list:
            if Q.shape[1] > 0:
                W -= Q @ (Q.T @ W)
    # Gram-eigh in sigma^2; require sigma > tol_drop (so sigma^2 > tol_drop^2 = 1e-16 -> use 1e-12 >> eps)
    G = W.T @ W
    G = 0.5 * (G + G.T)
    gv, gu = eigh(G, check_finite=False)
    gmax = float(gv[-1]) if gv.size > 0 else 0.0
    if gmax <= 1e-14:
        return np.zeros((n_rows, 0), dtype=np.float64)
    thresh = max(1e-14, (tol_drop * tol_drop) * gmax, 1e-12 * gmax)
    idx = np.flatnonzero(gv > thresh)
    if idx.size == 0:
        return np.zeros((n_rows, 0), dtype=np.float64)
    if idx.size > rem:
        idx = idx[-rem:]
    Q_new = (W @ gu[:, idx]) / np.sqrt(gv[idx])[None, :]
    for _ in range(2):
        for Q in Q_list:
            if Q.shape[1] > 0:
                Q_new -= Q @ (Q.T @ Q_new)
    norms = np.linalg.norm(Q_new, axis=0)
    ok = norms > 0.5
    if not np.any(ok):
        return np.zeros((n_rows, 0), dtype=np.float64)
    Q_new = Q_new[:, ok] / norms[ok][None, :]
    Q_new, r_mat = np.linalg.qr(Q_new, mode="reduced")
    r_ok = np.abs(np.diag(r_mat)) > 0.5
    return Q_new[:, r_ok]


def _subspace_eigh(
    op: Any,
    n_dim: int,
    k: int,
    oversample: int = 64,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Deterministic thick-restart depth-3 Block-Krylov eigensolver (DCT-IV start, zero RNG).

    Handles repeated eigenvalues cleanly via full block Krylov expansion with rank-filtered
    orthonormalization and trims any exact eigenvalue tie group straddling the rank-``k``
    truncation boundary so the returned span is a unique invariant subspace (order-,
    allele-flip-, and thread-invariant).
    """
    l_dim = min(n_dim, k + oversample)
    ii = (np.arange(n_dim, dtype=np.float64) + 0.5)[:, None]
    jj = (np.arange(l_dim, dtype=np.float64) + 0.5)[None, :]
    Q0 = np.cos((np.pi / float(n_dim)) * (ii * jj))
    Q0, _ = np.linalg.qr(Q0, mode="reduced")
    k_take = min(k, Q0.shape[1])
    if k_take == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((n_dim, 0), dtype=np.float64), 0.0
    mm = (lambda M: np.asarray(op.matmat(M), dtype=np.float64)) if isinstance(op, LinearOperator) else (lambda M: np.asarray(op @ M, dtype=np.float64))

    Y0 = mm(Q0)
    B0 = Q0.T @ Y0
    B0 = 0.5 * (B0 + B0.T)
    ev, ec = eigh(B0, check_finite=False)
    Q0 = Q0 @ ec
    Y0 = Y0 @ ec
    if l_dim == n_dim:
        ev_k = ev[-k_take:]
        U_k = Q0[:, -k_take:]
        RU_k = Y0[:, -k_take:]
        scale = max(1.0, float(np.max(np.abs(ev_k))))
        res = float(np.max(np.linalg.norm(RU_k - U_k * ev_k[None, :], axis=0))) / scale
        return ev_k, U_k, res

    def _trim_ties(ev_all: np.ndarray, Q_all: np.ndarray, Y_all: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        ev_k = ev_all[-k_take:]
        U_k = Q_all[:, -k_take:]
        RU_k = Y_all[:, -k_take:]
        scale = max(1.0, float(np.max(np.abs(ev_k))))
        if l_dim > k_take and k_take < n_dim:
            cut_val = float(ev_all[-(k_take + 1)])
            if abs(float(ev_k[0]) - cut_val) <= 1e-6 * scale:
                keep = ev_k > cut_val + 1e-6 * scale
                ev_k = ev_k[keep]
                U_k = U_k[:, keep]
                RU_k = RU_k[:, keep]
        if ev_k.size == 0:
            return ev_k, U_k, 0.0
        scale_out = max(1.0, float(np.max(np.abs(ev_k))))
        res_out = float(np.max(np.linalg.norm(RU_k - U_k * ev_k[None, :], axis=0))) / scale_out
        return ev_k, U_k, res_out

    for it in range(1, max_iter + 1):
        ev_k = ev[-k_take:]
        U_k = Q0[:, -k_take:]
        RU_k = Y0[:, -k_take:]
        scale = max(1.0, float(np.max(np.abs(ev_k))))
        res = float(np.max(np.linalg.norm(RU_k - U_k * ev_k[None, :], axis=0))) / scale
        if res <= tol or it == max_iter:
            return _trim_ties(ev, Q0, Y0)

        R1 = Y0 - Q0 * ev[None, :]
        Q1 = _orth_against_blocks(R1, [Q0])
        if Q1.shape[1] == 0:
            return _trim_ties(ev, Q0, Y0)
        Y1 = mm(Q1)

        if Q0.shape[1] + Q1.shape[1] < n_dim:
            Q2 = _orth_against_blocks(Y1, [Q0, Q1])
        else:
            Q2 = np.zeros((n_dim, 0), dtype=np.float64)

        if Q2.shape[1] > 0:
            Y2 = mm(Q2)
            W = np.hstack((Q0, Q1, Q2))
            YW = np.hstack((Y0, Y1, Y2))
        else:
            W = np.hstack((Q0, Q1))
            YW = np.hstack((Y0, Y1))

        B = W.T @ YW
        B = 0.5 * (B + B.T)
        ev_w, ec_w = eigh(B, check_finite=False)
        ev = ev_w[-l_dim:]
        ec_l = ec_w[:, -l_dim:]
        Q0 = W @ ec_l
        if it % 20 == 0:
            Q0, _ = np.linalg.qr(Q0, mode="reduced")
            Y0 = mm(Q0)
            B_ref = Q0.T @ Y0
            B_ref = 0.5 * (B_ref + B_ref.T)
            ev, ec_r = eigh(B_ref, check_finite=False)
            Q0 = Q0 @ ec_r
            Y0 = Y0 @ ec_r
        else:
            Y0 = YW @ ec_l

    return _trim_ties(ev, Q0, Y0)


def _prepare_operator_ld(
    R: Any,
    max_rank: int | None = None,
) -> SpectralLD:
    """Truncated leading rank-k spectral approximation for scipy.sparse or LinearOperator LD matrices."""
    is_sp = _is_sparse_ld(R)
    p = int(R.shape[0])

    if is_sp:
        R_csr = R.tocsr().astype(np.float64, copy=False)
        R_sym = (0.5 * (R_csr + R_csr.T)).tocsr()
        diag_cur = R_sym.diagonal()
        if float(np.max(np.abs(diag_cur - 1.0))) > 0.0:
            R_sym = (R_sym + sp.diags(1.0 - diag_cur, format="csr")).tocsr()
        if R_sym.nnz > 0:
            R_sym.data = np.clip(R_sym.data, -1.0, 1.0)
        h = hashlib.blake2b(digest_size=16)
        h.update(R_sym.data.view(np.uint8))
        h.update(R_sym.indices.view(np.uint8))
        h.update(R_sym.indptr.view(np.uint8))
        key = ("sparse", p, int(R_sym.nnz), max_rank, h.digest())
        cached = _EIGH_CACHE.get(key)
        if cached is not None:
            _EIGH_CACHE.move_to_end(key)
            return cached[1]
        op_use: Any = R_sym
        R_abs = R_sym.copy()
        R_abs.data = np.abs(R_abs.data)
        off_abs = np.asarray(R_abs.sum(axis=1)).ravel() - 1.0
        iso_mask = off_abs <= 1e-12
        r2_diag_exact: np.ndarray | None = np.asarray(R_sym.multiply(R_sym).sum(axis=1)).ravel()
    else:
        if p > 1:
            idx_p = np.arange(p, dtype=np.float64) + 0.5
            for a_k, b_k in ((1.0, 2.0), (1.0, 3.0), (2.0, 5.0)):
                u_p = np.cos((np.pi * a_k / float(p)) * idx_p)
                v_p = np.cos((np.pi * b_k / float(p)) * idx_p)
                rv = np.asarray(R.matvec(v_p), dtype=np.float64).ravel()
                ru = np.asarray(R.matvec(u_p), dtype=np.float64).ravel()
                denom = max(
                    1.0,
                    float(np.linalg.norm(u_p) * np.linalg.norm(rv)),
                    float(np.linalg.norm(v_p) * np.linalg.norm(ru)),
                )
                if abs(float(np.dot(u_p, rv) - np.dot(v_p, ru))) > 1e-6 * denom:
                    raise ValueError("LinearOperator LD must be symmetric (|u^T R v - v^T R u| > 1e-6)")
        key = None
        op_use = R
        iso_mask = np.zeros(p, dtype=bool)
        r2_diag_exact = None

    if p == 1:
        spec = SpectralLD(
            R=None,
            U=np.ones((1, 1), dtype=np.float64),
            U2=np.ones((1, 1), dtype=np.float64),
            lam=np.ones(1, dtype=np.float64),
            is_isolated=np.ones(1, dtype=bool),
            lam_min_raw=1.0,
            m_eff=1.0,
            rank_pos=1,
            p=1,
            n_null_implicit=0,
            lam_tail=0.0,
            u2_row_sum=np.ones(1, dtype=np.float64),
            r2_diag=np.ones(1, dtype=np.float64),
            ritz_residual=0.0,
            _ld_op=op_use,
        )
        if key is not None:
            _cache_put(key, spec)
        return spec

    iso_idx = np.flatnonzero(iso_mask)
    cpl_idx = np.flatnonzero(~iso_mask)
    n_iso = int(iso_idx.size)
    n_cpl = int(cpl_idx.size)

    if max_rank is not None:
        if max_rank < 1:
            raise ValueError(f"max_rank must be >= 1, got {max_rank}")
        k_req = min(n_cpl, int(max_rank))
    else:
        k_req = min(n_cpl, 64)

    lam_cpl = np.zeros(0, dtype=np.float64)
    U_cpl_sub = np.zeros((n_cpl, 0), dtype=np.float64)
    ritz_res = 0.0
    if n_cpl > 0 and k_req > 0:
        if is_sp and n_iso > 0:
            op_sub: Any = op_use[cpl_idx, :][:, cpl_idx].tocsr()
        else:
            op_sub = op_use

        if k_req >= n_cpl - 1:
            if is_sp and n_cpl < _DENSE_MAX_P:
                vs, us = eigh(op_sub.toarray(), check_finite=False)
                lam_cpl, U_cpl_sub = vs[-k_req:], us[:, -k_req:]
                ritz_res = 0.0
            else:
                lam_cpl, U_cpl_sub, ritz_res = _subspace_eigh(op_sub, n_cpl, k_req, oversample=0)
        else:
            lam_cpl, U_cpl_sub, ritz_res = _subspace_eigh(op_sub, n_cpl, k_req)

    U_cpl_sub = _canonicalize_signs(U_cpl_sub)
    r_cpl = int(lam_cpl.size)
    k_tot = r_cpl + n_iso

    vals = np.empty(k_tot, dtype=np.float64)
    vecs = np.zeros((p, k_tot), dtype=np.float64)
    is_isolated = np.zeros(k_tot, dtype=bool)
    if r_cpl > 0:
        vals[:r_cpl] = lam_cpl
        if n_iso == 0:
            vecs[:, :r_cpl] = U_cpl_sub
        else:
            vecs[cpl_idx, :r_cpl] = U_cpl_sub
    if n_iso > 0:
        vals[r_cpl:] = 1.0
        vecs[iso_idx, np.arange(r_cpl, k_tot)] = 1.0
        is_isolated[r_cpl:] = True

    ord_e = np.argsort(vals, kind="mergesort")
    vals = vals[ord_e]
    vecs = vecs[:, ord_e]
    is_isolated = is_isolated[ord_e]

    n_null_imp = int(p - k_tot)
    lam = np.maximum(vals, 0.0)
    trace_rem = max(0.0, float(p) - float(np.sum(lam)))
    if n_null_imp > 0 and trace_rem > 1e-10 * float(p):
        lam_tail = trace_rem / float(n_null_imp)
    else:
        lam_tail = 0.0

    lam_min_raw = (
        min(lam_tail, float(vals[0])) if (n_null_imp > 0 and vals.size > 0)
        else (lam_tail if n_null_imp > 0 else float(vals[0]))
    )
    tol_pos = 1e-10 * max(1.0, float(lam[-1]) if lam.size > 0 else 1.0)
    rank_pos = int(np.sum(lam > tol_pos)) + (n_null_imp if lam_tail > tol_pos else 0)

    # Exact trace-preserving Galwey m_eff = (sum sqrt(lam))^2 / sum(lam)
    sqrt_sum = float(np.sum(np.sqrt(lam))) + (float(n_null_imp) * math.sqrt(lam_tail) if lam_tail > 0.0 else 0.0)
    lam_sum = float(np.sum(lam)) + (float(n_null_imp) * lam_tail if lam_tail > 0.0 else 0.0)
    if lam_sum > 0.0:
        m_eff = float((sqrt_sum * sqrt_sum) / lam_sum)
    else:
        m_eff = float(p)
    m_eff = float(np.clip(m_eff, 1.0, float(p)))

    U2 = vecs * vecs
    u2_row_sum = np.clip(np.sum(U2, axis=1), 0.0, 1.0)
    if r2_diag_exact is not None:
        r2_diag = r2_diag_exact
    else:
        r2_diag = U2 @ (lam * lam) + (lam_tail * lam_tail) * (1.0 - u2_row_sum)

    spec = SpectralLD(
        R=None,
        U=vecs,
        U2=U2,
        lam=lam,
        is_isolated=is_isolated,
        lam_min_raw=lam_min_raw,
        m_eff=m_eff,
        rank_pos=max(1, rank_pos),
        p=p,
        n_null_implicit=n_null_imp,
        lam_tail=lam_tail,
        u2_row_sum=u2_row_sum,
        r2_diag=r2_diag,
        ritz_residual=ritz_res,
        _ld_op=op_use,
    )
    if key is not None:
        _cache_put(key, spec)
    return spec


def prepare_spectral_ld(
    R: Any,
    device: str | None = None,
    max_rank: int | None = None,
) -> SpectralLD:
    """Return cached exact (dense/FactoredLD) or truncated rank-k (sparse/LinearOperator) eigendecomposition.

    Unlike dense arrays and ``FactoredLD(X)`` (which compute the exact positive spectrum),
    ``scipy.sparse`` and ``LinearOperator`` inputs retain only the leading ``max_rank``
    eigenpairs (default ``64``) and pool the remaining ``p - k`` eigenvalues into a single
    trace-preserving mean ``lam_tail``. Pass a precomputed ``SpectralLD`` with a larger
    ``max_rank`` directly to ``finemap()`` or ``coloc()`` when higher rank is needed.
    """
    if isinstance(R, SpectralLD):
        return R
    if isinstance(R, FactoredLD):
        return _prepare_factored_ld(R, device=device)
    if _is_sparse_ld(R) or isinstance(R, LinearOperator):
        return _prepare_operator_ld(R, max_rank=max_rank)

    r_shape = getattr(R, "shape", None)
    if r_shape is not None and len(r_shape) >= 1 and int(r_shape[0]) >= _DENSE_MAX_P:
        p_big = int(r_shape[0])
        raise ValueError(
            f"Dense p x p LD matrix with p={p_big} >= {_DENSE_MAX_P} is not supported "
            f"(requires ~{8 * p_big * p_big / 1e9:.1f} GB). Pass a FactoredLD(X), scipy.sparse matrix, "
            f"or scipy.sparse.linalg.LinearOperator instead."
        )
    R_c = np.ascontiguousarray(R, dtype=np.float64)
    p = R_c.shape[0]
    if p >= _DENSE_MAX_P:
        raise ValueError(
            f"Dense p x p LD matrix with p={p} >= {_DENSE_MAX_P} is not supported "
            f"(requires ~{8 * p * p / 1e9:.1f} GB). Pass a FactoredLD(X), scipy.sparse matrix, "
            f"or scipy.sparse.linalg.LinearOperator instead."
        )
    if device == "cuda":
        _check_cuda_vram(p, p, device)

    want_cuda_key = (device == "cuda") or (device in (None, "auto") and p >= 1024)
    digest = hashlib.blake2b(R_c.ravel().view(np.uint8), digest_size=16).digest()
    key = (p, want_cuda_key, digest)
    cached = _EIGH_CACHE.get(key)
    if cached is not None:
        _EIGH_CACHE.move_to_end(key)
        return cached[1]

    R_sym = 0.5 * (R_c + R_c.T)
    np.fill_diagonal(R_sym, 1.0)
    np.clip(R_sym, -1.0, 1.0, out=R_sym)

    if p == 1:
        spec = SpectralLD(
            R=R_sym,
            U=np.ones((1, 1), dtype=np.float64),
            U2=np.ones((1, 1), dtype=np.float64),
            lam=np.ones(1, dtype=np.float64),
            is_isolated=np.ones(1, dtype=bool),
            lam_min_raw=1.0,
            m_eff=1.0,
            rank_pos=1,
            p=1,
        )
    else:
        # Peel off isolated/uncorrelated variants (exact canonical basis vectors e_j, lam = 1)
        # so eigh never mixes them into an arbitrary rotation and pooling leaves them intact.
        off_abs = np.sum(np.abs(R_sym), axis=1) - 1.0
        iso_mask = off_abs <= 1e-12
        iso_idx = np.flatnonzero(iso_mask)
        cpl_idx = np.flatnonzero(~iso_mask)
        n_iso = int(iso_idx.size)
        n_cpl = int(cpl_idx.size)
        vals = np.empty(p, dtype=np.float64)
        vecs = np.zeros((p, p), dtype=np.float64)
        is_isolated = np.zeros(p, dtype=bool)
        if n_cpl > 0:
            R_sub = np.ascontiguousarray(R_sym[np.ix_(cpl_idx, cpl_idx)], dtype=np.float64)
            use_cuda = _want_cuda(device, n_cpl)
            if use_cuda:
                _check_cuda_vram(p, n_cpl, device)
                import torch
                tR = torch.from_numpy(R_sub).to(device="cuda", dtype=torch.float64)
                tv, tu = torch.linalg.eigh(tR)
                vs, us = tv.cpu().numpy(), tu.cpu().numpy()
            else:
                vs, us = eigh(R_sub, check_finite=False)
            us = _canonicalize_signs(us)
            vals[:n_cpl] = vs
            vecs[np.ix_(cpl_idx, np.arange(n_cpl))] = us
        if n_iso > 0:
            vals[n_cpl:] = 1.0
            vecs[iso_idx, np.arange(n_cpl, p)] = 1.0
            is_isolated[n_cpl:] = True
        # Keep ascending eigenvalue order (stable so isolated variants keep canonical index order)
        ord_e = np.argsort(vals, kind="mergesort")
        vals = vals[ord_e]
        vecs = vecs[:, ord_e]
        is_isolated = is_isolated[ord_e]
        lam_min_raw = float(vals[0])
        lam = np.maximum(vals, 0.0)
        tol_pos = 1e-10 * max(1.0, float(lam[-1]))
        rank_pos = int(np.sum(lam > tol_pos))
        # Smooth Galwey effective number of independent tests: (sum sqrt(lam))^2 / sum(lam)
        lam_sum = float(np.sum(lam))
        if lam_sum > 0.0:
            m_eff = float((np.sum(np.sqrt(lam))) ** 2 / lam_sum)
        else:
            m_eff = float(p)
        m_eff = float(np.clip(m_eff, 1.0, float(p)))
        spec = SpectralLD(
            R=R_sym,
            U=vecs,
            U2=vecs * vecs,
            lam=lam,
            is_isolated=is_isolated,
            lam_min_raw=lam_min_raw,
            m_eff=m_eff,
            rank_pos=max(1, rank_pos),
            p=p,
        )

    _cache_put(key, spec)
    return spec


def spectral_variance(
    lam: np.ndarray,
    sigma2: float,
    s: float,
    tau2: float,
) -> np.ndarray:
    """Compute diagonal eigenvalues d_k of Sigma = sigma2*((1-s)*R + s*I) + tau2*R^2."""
    d = sigma2 * ((1.0 - s) * lam + s) + tau2 * (lam * lam)
    return np.maximum(d, 1e-12)


def spectral_variance_scalar(
    lam_val: float,
    sigma2: float,
    s: float,
    tau2: float,
) -> float:
    """Scalar version of spectral_variance for implicit tail/nullspace modes."""
    d = sigma2 * ((1.0 - s) * lam_val + s) + tau2 * (lam_val * lam_val)
    return max(float(d), 1e-12)


def apply_isolated_ld_variance(
    spec: SpectralLD,
    dv: np.ndarray,
    lam_clean: np.ndarray,
    uz: np.ndarray,
    sigma2: float,
    s: float,
    z_vec: np.ndarray | None = None,
) -> np.ndarray:
    """Add continuous exchangeable unobserved-LD variance to isolated (monomorphic) variants.

    When a locus contains both coupled (n_cpl > 0) and isolated (n_iso > 0) reference variants,
    an isolated variant has unobserved LD to the coupled block. Weighting the coupled block's
    excess signal energy sig_cpl = max(0, mean(uz_cpl^2) - 1) by the exact isotropic mismatch
    variance fraction w_mis = mean(clip((sigma2 * s) / d_cpl, 0, 1)) gives a smooth law with
    w_mis = 0 identically at s = 0 (even when sigma2 > 1 or tau2 > 0) and zero threshold gate.
    """
    iso_m = spec.is_isolated
    if not np.any(iso_m):
        return dv
    cpl_m = ~iso_m
    cpl_pos = cpl_m & (lam_clean > 0.0)
    if not np.any(cpl_pos):
        return dv
    if spec.is_thin and z_vec is not None:
        q_tail = spec.tail_energy_from_z(z_vec, uz)
        n_cpl_tot = int(np.sum(cpl_m)) + int(spec.n_null_implicit)
        sig_cpl = max(0.0, (float(np.sum(uz[cpl_m] * uz[cpl_m])) + q_tail) / float(max(1, n_cpl_tot)) - 1.0)
    else:
        sig_cpl = max(0.0, float(np.mean(uz[cpl_m] * uz[cpl_m])) - 1.0)
    if sig_cpl <= 0.0:
        return dv
    w_mis = float(np.mean(np.clip((sigma2 * s) / dv[cpl_pos], 0.0, 1.0)))
    if w_mis <= 0.0:
        return dv
    out = dv.copy()
    out[iso_m] = out[iso_m] + w_mis * sig_cpl
    return out


def logsumexp_1d(x: np.ndarray) -> float:
    """Numerically stable logsumexp for a 1D array."""
    if x.size == 0:
        return -np.inf
    m = float(np.max(x))
    if not np.isfinite(m):
        return m
    return m + float(np.log(np.sum(np.exp(x - m))))


def softmax_1d(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax for a 1D array."""
    m = float(np.max(x))
    if not np.isfinite(m):
        return np.full_like(x, 1.0 / max(1, x.size), dtype=np.float64)
    ex = np.exp(x - m)
    s = float(np.sum(ex))
    if s <= 0.0 or not np.isfinite(s):
        return np.full_like(x, 1.0 / max(1, x.size), dtype=np.float64)
    return ex / s


def sigmoid(x: float) -> float:
    """Numerically stable scalar sigmoid."""
    if x >= 0.0:
        ex = float(np.exp(-x))
        return 1.0 / (1.0 + ex)
    ex = float(np.exp(x))
    return ex / (1.0 + ex)


def active_spectral_mask(
    lam: np.ndarray,
    q: np.ndarray,
    lam_min_raw: float = 0.0,
    is_isolated: np.ndarray | None = None,
    n_null_implicit: int = 0,
    q_null_implicit: float = 0.0,
    lam_tail: float = 0.0,
) -> np.ndarray:
    """Rotation-invariant active eigenmode mask (includes/excludes the full nullspace together)."""
    lam_max = max(1e-12, float(np.max(lam)) if lam.size > 0 else float(lam_tail))
    tol_lam = max(1e-5 * lam_max, 4.0 * max(0.0, -float(lam_min_raw)))
    pos = lam > tol_lam
    if is_isolated is not None:
        pos = pos | np.asarray(is_isolated, dtype=bool)
    null = ~pos
    d0_exp = int(np.sum(null))
    d0_imp = int(n_null_implicit) if (n_null_implicit > 0 and lam_tail <= tol_lam) else 0
    d0 = d0_exp + d0_imp
    if d0 == 0:
        return pos
    q_pos = np.maximum(q, 0.0)
    if n_null_implicit == 0:
        q_mean = float(np.mean(q_pos)) if q_pos.size else 0.0
        tol_q = max(1e-4, 1e-5 * q_mean)
        q0_bar = float(np.sum(q_pos[null])) / float(d0)
    else:
        q_imp = max(0.0, float(q_null_implicit))
        tot_modes = int(q_pos.size) + int(n_null_implicit)
        q_mean = float(np.sum(q_pos) + q_imp) / float(max(1, tot_modes))
        tol_q = max(1e-4, 1e-5 * q_mean)
        q0_sum = float(np.sum(q_pos[null])) + (q_imp if d0_imp > 0 else 0.0)
        q0_bar = q0_sum / float(d0)
    if q0_bar > tol_q:
        return np.ones_like(pos, dtype=bool)
    return pos


def pool_nullspace_summary(
    lam: np.ndarray,
    q: np.ndarray,
    lam_min_raw: float = 0.0,
    is_isolated: np.ndarray | None = None,
    n_null_implicit: int = 0,
    q_null_implicit: float = 0.0,
    lam_tail: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, bool, float, int]:
    """Pool explicit and implicit ker(R) nullspace energies; return (lam_out, q_out, has_null, q0_bar, d0_imp)."""
    lam_arr = np.asarray(lam, dtype=np.float64)
    q_out = np.maximum(np.asarray(q, dtype=np.float64), 0.0).copy()
    k = lam_arr.shape[0]
    if k == 0 and n_null_implicit == 0:
        return lam_arr.copy(), q_out, False, 0.0, 0
    lam_max = max(1e-12, float(np.max(lam_arr)) if k > 0 else float(lam_tail))
    tol_null = max(1e-5 * lam_max, 4.0 * max(0.0, -float(lam_min_raw)))
    lam_out = np.where(lam_arr <= tol_null, 0.0, lam_arr)
    if is_isolated is not None:
        lam_out = np.where(np.asarray(is_isolated, dtype=bool), lam_arr, lam_out)

    # Pool only the coupled ker(R) nullspace (lam == 0); never pool repeated positive
    # eigenvalues (which would turn robust Student-t/median scoring into a mean).
    null = lam_out == 0.0
    if is_isolated is not None:
        null = null & (~np.asarray(is_isolated, dtype=bool))
    d0_exp = int(np.sum(null))
    d0_imp = int(n_null_implicit) if (n_null_implicit > 0 and lam_tail <= tol_null) else 0
    d0_tot = d0_exp + d0_imp

    q0_bar = 0.0
    has_null = False
    if n_null_implicit == 0:
        if d0_exp > 1:
            q_out[null] = float(np.mean(q_out[null]))
        if d0_exp > 0:
            q0_bar = float(q_out[null][0])
            q_mean = float(np.mean(q_out))
            tol_q = max(1e-4, 1e-5 * q_mean)
            has_null = q0_bar > tol_q
    elif d0_tot > 0:
        q_imp = max(0.0, float(q_null_implicit))
        q0_sum = float(np.sum(q_out[null])) + (q_imp if d0_imp > 0 else 0.0)
        q0_bar = q0_sum / float(d0_tot)
        if d0_exp > 0:
            q_out[null] = q0_bar
        tot_modes = k + int(n_null_implicit)
        q_mean = float(np.sum(q_out) + q_imp) / float(max(1, tot_modes))
        tol_q = max(1e-4, 1e-5 * q_mean)
        has_null = q0_bar > tol_q
    return lam_out, q_out, has_null, q0_bar, d0_imp


def pool_nullspace_energy(
    lam: np.ndarray,
    q: np.ndarray,
    lam_min_raw: float = 0.0,
    is_isolated: np.ndarray | None = None,
    n_null_implicit: int = 0,
    q_null_implicit: float = 0.0,
    lam_tail: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Replace energies inside ker(R) with their rotation-invariant pooled mean."""
    lam_out, q_out, has_null, _, _ = pool_nullspace_summary(
        lam,
        q,
        lam_min_raw=lam_min_raw,
        is_isolated=is_isolated,
        n_null_implicit=n_null_implicit,
        q_null_implicit=q_null_implicit,
        lam_tail=lam_tail,
    )
    return lam_out, q_out, has_null
