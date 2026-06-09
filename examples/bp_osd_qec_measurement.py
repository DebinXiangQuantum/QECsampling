#!/usr/bin/env python3
"""Actual decoder measurement example for ibmsample.

This script wires a real BP-OSD decoder into ibmsample's decoder-agnostic
fixed-weight sampler.  The failure predicate matches the rebuttal dense LER
runners:

    physical error -> syndrome -> decoder correction -> logical comparison

Run from the repository root:

    python ibmsample/examples/bp_osd_qec_measurement.py \
      --code TOR_50_2_5 --p 0.005 --shots-per-weight 256 --bootstrap 200
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from ibmsample import (
    default_weight_range,
    estimate_ler_from_weight_samples,
    estimate_mc_speedup,
    sample_fixed_weight_spectrum,
    wilson_ci,
)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return str(obj)


def _load_code(name: str) -> Any:
    from experiments.codes.isca_revision_codes import load_isca_revision_code

    return load_isca_revision_code(name.upper())


def _setup_bp_osd(H: np.ndarray, p: float, args: argparse.Namespace) -> Any:
    try:
        from ldpc import BpOsdDecoder
    except Exception as exc:
        raise RuntimeError("This example requires the `ldpc` package with BpOsdDecoder.") from exc

    channel_probs = np.full(H.shape[1], float(p), dtype=np.float64)
    return BpOsdDecoder(
        H,
        error_rate=float(p),
        channel_probs=channel_probs,
        max_iter=int(args.bp_max_iter),
        bp_method=str(args.bp_method),
        osd_method=str(args.osd_method),
        osd_order=int(args.osd_order),
    )


class BpOsdLogicalFailureOracle:
    """Callable failure oracle consumed by ibmsample.sample_fixed_weight_spectrum."""

    def __init__(self, H: np.ndarray, L: np.ndarray, decoder: Any) -> None:
        self.H = np.asarray(H, dtype=np.uint8)
        self.L = np.asarray(L, dtype=np.uint8)
        if self.L.ndim == 1:
            self.L = self.L.reshape(1, -1)
        self._H_int = self.H.astype(np.int8)
        self._L_int = self.L.astype(np.int8)
        self.decoder = decoder
        self.calls = 0
        self.decode_total_ms = 0.0

    def __call__(self, error_bits: np.ndarray) -> bool:
        error = np.asarray(error_bits, dtype=np.uint8)
        syndrome = (error @ self._H_int.T) % 2
        true_logical = tuple(int(x) for x in ((error @ self._L_int.T) % 2))
        t0 = time.perf_counter()
        correction = np.asarray(self.decoder.decode(syndrome.astype(np.uint8)), dtype=np.int8)
        self.decode_total_ms += (time.perf_counter() - t0) * 1e3
        self.calls += 1
        predicted_logical = tuple(int(x) for x in ((correction @ self._L_int.T) % 2))
        return predicted_logical != true_logical


def _sample_bernoulli_error(n: int, p: float, rng: np.random.Generator) -> np.ndarray:
    return (rng.random(int(n)) < float(p)).astype(np.uint8)


def _run_same_budget_mc(oracle: BpOsdLogicalFailureOracle, n: int, p: float, shots: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    before_calls = oracle.calls
    before_ms = oracle.decode_total_ms
    failures = 0
    for _ in range(int(shots)):
        failures += int(oracle(_sample_bernoulli_error(n, p, rng)))
    lo, hi = wilson_ci(failures, shots)
    calls = oracle.calls - before_calls
    decode_ms = oracle.decode_total_ms - before_ms
    return {
        "method": "direct_mc_same_decoder_calls",
        "logical_error_rate": failures / max(1, int(shots)),
        "ci95_low": lo,
        "ci95_high": hi,
        "shots": int(shots),
        "failures": int(failures),
        "decoder_calls": int(calls),
        "decode_total_ms": float(decode_ms),
        "per_call_ms": float(decode_ms / max(1, calls)),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["weight", "shots", "failures", "failure_fraction", "wilson95_low", "wilson95_high"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def run(args: argparse.Namespace) -> dict[str, Any]:
    code = _load_code(args.code)
    H = np.asarray(code.hz, dtype=np.uint8)
    L = np.asarray(code.lz, dtype=np.uint8)
    if L.ndim == 1:
        L = L.reshape(1, -1)
    decoder = _setup_bp_osd(H, args.p, args)
    oracle = BpOsdLogicalFailureOracle(H, L, decoder)

    weights = default_weight_range(
        int(code.N),
        float(code.D),
        float(args.p),
        weights=args.weights,
        weight_start=args.weight_start,
        weight_end=args.weight_end,
    )
    t0 = time.perf_counter()
    sampled = sample_fixed_weight_spectrum(
        n=int(code.N),
        weights=weights,
        shots_per_weight=int(args.shots_per_weight),
        failure_fn=oracle,
        seed=int(args.seed),
    )
    estimate = estimate_ler_from_weight_samples(
        n=int(code.N),
        k_logicals=int(L.shape[0]),
        target_p=float(args.p),
        weight_rows=sampled["weight_rows"],
        forced_w0=args.w0,
        bootstrap=int(args.bootstrap),
        seed=int(args.seed) + 1,
    )
    spectrum_wall_ms = (time.perf_counter() - t0) * 1e3
    estimate["speedup_100_failures"] = estimate_mc_speedup(
        estimate["logical_error_rate"],
        estimate["decoder_calls"],
        target_failures=100,
    )
    estimate["spectrum_wall_ms"] = float(spectrum_wall_ms)
    estimate["decoder_decode_total_ms"] = float(oracle.decode_total_ms)
    estimate["decoder_per_call_ms"] = float(oracle.decode_total_ms / max(1, sampled["decoder_calls"]))

    payload: dict[str, Any] = {
        "example": "bp_osd_qec_measurement",
        "code": args.code.upper(),
        "N": int(code.N),
        "K": int(code.K),
        "D": float(code.D),
        "logical_shape": list(L.shape),
        "noise_p": float(args.p),
        "decoder": "ldpc.BpOsdDecoder",
        "decoder_settings": {
            "bp_max_iter": int(args.bp_max_iter),
            "bp_method": str(args.bp_method),
            "osd_method": str(args.osd_method),
            "osd_order": int(args.osd_order),
        },
        "weights": weights,
        "shots_per_weight": int(args.shots_per_weight),
        "spectrum": estimate,
    }

    if args.same_budget_mc:
        payload["same_budget_mc"] = _run_same_budget_mc(
            oracle,
            n=int(code.N),
            p=float(args.p),
            shots=int(estimate["decoder_calls"]),
            seed=int(args.seed) + 2,
        )

    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", default="TOR_50_2_5", help="ISCA revision code name")
    parser.add_argument("--p", type=float, default=0.005, help="physical error probability")
    parser.add_argument("--shots-per-weight", type=int, default=256)
    parser.add_argument("--weights", type=int, nargs="*", default=None)
    parser.add_argument("--weight-start", type=int, default=None)
    parser.add_argument("--weight-end", type=int, default=None)
    parser.add_argument("--w0", type=int, default=None)
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260606)
    parser.add_argument("--same-budget-mc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, default=Path("ibmsample/results/bp_osd_qec_measurement.json"))
    parser.add_argument("--weight-csv", type=Path, default=None)
    parser.add_argument("--bp-max-iter", type=int, default=50)
    parser.add_argument("--bp-method", default="ms")
    parser.add_argument("--osd-method", default="osd_cs")
    parser.add_argument("--osd-order", type=int, default=10)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.shots_per_weight <= 0:
        raise SystemExit("--shots-per-weight must be positive")
    payload = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")
    print(args.output)
    if args.weight_csv is not None:
        _write_csv(args.weight_csv, payload["spectrum"]["weight_rows"])
        print(args.weight_csv)
    speedup = payload["spectrum"]["speedup_100_failures"]["speedup"]
    ler = payload["spectrum"]["logical_error_rate"]
    calls = payload["spectrum"]["decoder_calls"]
    print(f"spectrum_ler={ler:.6g} decoder_calls={calls} speedup_100_failures={speedup:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
