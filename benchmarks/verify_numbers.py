#!/usr/bin/env python3
"""Verify structural and numerical integrity of APSIDAL v0.2.1 benchmarks/numbers.json.

This script checks the packaged provenance JSON for non-finite values, schema
fields, and invariant counts. Re-running the full benchmark suite from scratch
requires downloading the public GRCh38 datasets listed in README.md (1000 Genomes
30x NYGC phased VCFs, GWAS Catalog harmonized summary statistics, eQTL Catalogue
GTEx v8, and GENCODE v47) alongside external R/CLI tools (susieR 0.14.2,
coloc 5.2.3, FINEMAP 1.4.2, and CARMA 1.0).

Usage:
    python3 benchmarks/verify_numbers.py benchmarks/numbers.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _reject_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {tok}")


def verify_numbers(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    data = json.loads(text, parse_constant=_reject_nonfinite)
    assert data["package"] == "apsidal"
    assert data["version"] == "0.2.1"
    assert data["dev_odd"]["n_cases"] == 1073
    assert data["blind_even"]["n_cases"] == 1073
    assert data["blind_v2"]["n_cases"] == 1073
    assert data["diagnostics"]["nan_count"] == 0
    assert data["diagnostics"]["inf_count"] == 0
    assert data["verification"]["mutation_selftest"]["killed"] == 6
    assert data["verification"]["real_gwas_null_total"]["total_hits"] == 0
    assert data["verification"]["real_gwas_null_total"]["total_n"] == 117
    print(f"Verified {path} (v{data['version']}, dev_odd={data['dev_odd']['n_cases']}, blind_even={data['blind_even']['n_cases']})")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify APSIDAL benchmark provenance JSON.")
    ap.add_argument("path", nargs="?", type=Path, default=Path(__file__).resolve().parent / "numbers.json")
    args = ap.parse_args()
    verify_numbers(args.path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
