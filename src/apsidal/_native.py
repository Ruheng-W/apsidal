"""Optional portable C++20 ctypes accelerator with exact NumPy fallback."""
from __future__ import annotations

import ctypes
import glob
import os
from pathlib import Path

import numpy as np

_LIB: ctypes.CDLL | None = None
_TRIED = False
_F64_P = ctypes.POINTER(ctypes.c_double)
_I64_P = ctypes.POINTER(ctypes.c_int64)


def _find_library() -> str | None:
    here = Path(__file__).resolve().parent
    patterns = [
        str(here / "_core*.so"),
        str(here / "_core*.dylib"),
        str(here / "_core*.pyd"),
        str(here / "libapsidal_core.so"),
        str(here / "libapsidal_core.dylib"),
        str(here / "libapsidal_core.pyd"),
    ]
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    return None


def _load_library() -> ctypes.CDLL | None:
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    if os.environ.get("APSIDAL_DISABLE_NATIVE", "") == "1":
        return None
    path = _find_library()
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(path)
        lib.apsidal_ser_grid_f64.argtypes = [
            _F64_P, _F64_P, _F64_P, ctypes.c_int32,
            _F64_P, ctypes.c_int32, ctypes.c_double,
            _F64_P, ctypes.c_int32,
        ]
        lib.apsidal_ser_grid_f64.restype = None
        lib.apsidal_coloc_h3_rows_f64.argtypes = [
            _F64_P, _F64_P, _F64_P, _F64_P, _F64_P, _F64_P, _F64_P,
            _I64_P, _I64_P, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_double, _F64_P, ctypes.c_int32,
        ]
        lib.apsidal_coloc_h3_rows_f64.restype = None
        lib.apsidal_spectral_grid_f64.argtypes = [
            _F64_P, _F64_P, ctypes.c_int32,
            _F64_P, ctypes.c_int32, _F64_P, ctypes.c_int32,
            _F64_P, _F64_P, ctypes.c_int32,
        ]
        lib.apsidal_spectral_grid_f64.restype = None
        lib.apsidal_has_openmp.argtypes = []
        lib.apsidal_has_openmp.restype = ctypes.c_int32
        _LIB = lib
    except OSError:
        _LIB = None
    return _LIB


def native_available() -> bool:
    return _load_library() is not None


def native_has_openmp() -> bool:
    lib = _load_library()
    return bool(lib is not None and lib.apsidal_has_openmp())


def _as_f64(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def ser_grid(
    a: np.ndarray,
    z2: np.ndarray,
    lp: np.ndarray,
    v_grid: np.ndarray,
    lp_norm: float,
    n_threads: int = 1,
) -> np.ndarray | None:
    lib = _load_library()
    if lib is None:
        return None
    ac, zc, lpc, vc = _as_f64(a), _as_f64(z2), _as_f64(lp), _as_f64(v_grid)
    out = np.empty(vc.shape[0], dtype=np.float64)
    lib.apsidal_ser_grid_f64(
        ac.ctypes.data_as(_F64_P), zc.ctypes.data_as(_F64_P), lpc.ctypes.data_as(_F64_P),
        ctypes.c_int32(ac.shape[0]), vc.ctypes.data_as(_F64_P), ctypes.c_int32(vc.shape[0]),
        ctypes.c_double(lp_norm), out.ctypes.data_as(_F64_P), ctypes.c_int32(max(1, int(n_threads))),
    )
    return out


def coloc_h3_rows(
    m11: np.ndarray,
    m22: np.ndarray,
    s1: np.ndarray,
    s2: np.ndarray,
    lp1: np.ndarray,
    lp2: np.ndarray,
    A12: np.ndarray,
    idx1: np.ndarray,
    idx2: np.ndarray,
    sqrt_v12: float,
    n_threads: int = 1,
) -> np.ndarray | None:
    lib = _load_library()
    if lib is None:
        return None
    a1, a2, x1, x2 = _as_f64(m11), _as_f64(m22), _as_f64(s1), _as_f64(s2)
    p1, p2, mat = _as_f64(lp1), _as_f64(lp2), _as_f64(A12)
    i1 = np.ascontiguousarray(idx1, dtype=np.int64)
    i2 = np.ascontiguousarray(idx2, dtype=np.int64)
    out = np.empty(a1.shape[0], dtype=np.float64)
    lib.apsidal_coloc_h3_rows_f64(
        a1.ctypes.data_as(_F64_P), a2.ctypes.data_as(_F64_P),
        x1.ctypes.data_as(_F64_P), x2.ctypes.data_as(_F64_P),
        p1.ctypes.data_as(_F64_P), p2.ctypes.data_as(_F64_P),
        mat.ctypes.data_as(_F64_P),
        i1.ctypes.data_as(_I64_P), i2.ctypes.data_as(_I64_P),
        ctypes.c_int32(a1.shape[0]), ctypes.c_int32(a2.shape[0]),
        ctypes.c_double(sqrt_v12), out.ctypes.data_as(_F64_P), ctypes.c_int32(max(1, int(n_threads))),
    )
    return out


def spectral_grid_gauss(
    lam: np.ndarray,
    qa: np.ndarray,
    s_vals: np.ndarray,
    g_vals: np.ndarray,
    n_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray] | None:
    lib = _load_library()
    if lib is None:
        return None
    lc, qc, sc, gc = _as_f64(lam), _as_f64(qa), _as_f64(s_vals), _as_f64(g_vals)
    ns, ng = sc.shape[0], gc.shape[0]
    out_s2 = np.empty((ns, ng), dtype=np.float64)
    out_nll = np.empty((ns, ng), dtype=np.float64)
    lib.apsidal_spectral_grid_f64(
        lc.ctypes.data_as(_F64_P), qc.ctypes.data_as(_F64_P), ctypes.c_int32(lc.shape[0]),
        sc.ctypes.data_as(_F64_P), ctypes.c_int32(ns),
        gc.ctypes.data_as(_F64_P), ctypes.c_int32(ng),
        out_s2.ctypes.data_as(_F64_P), out_nll.ctypes.data_as(_F64_P),
        ctypes.c_int32(max(1, int(n_threads))),
    )
    return out_s2, out_nll
