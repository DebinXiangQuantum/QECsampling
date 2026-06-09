"""CLI for the reusable IBM-style failure-spectrum estimator."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from .spectrum import assess_spectrum_fit_quality, estimate_ler_from_weight_samples, estimate_mc_speedup


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    return obj


def _read_weight_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            rows = payload
        elif isinstance(payload, dict):
            rows = payload.get("weight_rows") or payload.get("records") or []
        else:
            rows = []
        return [dict(row) for row in rows if isinstance(row, dict)]
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


def _write_output(path: Path | None, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, default=_json_default)
    if path is None:
        print(text)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
        print(path)


def _cmd_fit(args: argparse.Namespace) -> int:
    rows = _read_weight_rows(Path(args.samples))
    result = estimate_ler_from_weight_samples(
        n=int(args.n),
        k_logicals=int(args.k_logicals),
        target_p=float(args.target_p),
        weight_rows=rows,
        forced_w0=args.w0,
        bootstrap=int(args.bootstrap),
        seed=int(args.seed),
    )
    result["speedup"] = estimate_mc_speedup(
        result["logical_error_rate"],
        result["decoder_calls"],
        target_failures=int(args.mc_target_failures),
    )
    _write_output(args.output, result)
    return 0


def _cmd_speedup(args: argparse.Namespace) -> int:
    payload = estimate_mc_speedup(
        ler=float(args.ler),
        spectrum_calls=int(args.spectrum_calls),
        target_failures=int(args.mc_target_failures),
        relative_half_width=args.relative_half_width,
    )
    _write_output(args.output, payload)
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    rows = _read_weight_rows(Path(args.samples))
    payload = assess_spectrum_fit_quality(
        n=int(args.n),
        target_p=float(args.target_p),
        weight_rows=rows,
        k_logicals=int(args.k_logicals),
        forced_w0=args.w0,
        min_shots_per_weight=int(args.min_shots_per_weight),
        min_failures_per_positive_weight=int(args.min_failures_per_positive_weight),
        min_positive_weights=int(args.min_positive_weights),
        zero_contribution_rtol=float(args.zero_contribution_rtol),
        zero_contribution_atol=float(args.zero_contribution_atol),
        relative_ci_target=float(args.relative_ci_target),
        tail_mass_tolerance=float(args.tail_mass_tolerance),
    )
    _write_output(args.output, payload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    fit = subparsers.add_parser("fit", help="fit ansatz from fixed-weight sample rows")
    fit.add_argument("--samples", type=Path, required=True, help="CSV/JSON with weight,shots,failures columns")
    fit.add_argument("--n", type=int, required=True, help="number of physical error bits")
    fit.add_argument("--k-logicals", type=int, required=True, help="number of logical bits in the failure predicate")
    fit.add_argument("--target-p", type=float, required=True, help="physical error rate at which to estimate LER")
    fit.add_argument("--w0", type=int, default=None, help="force ansatz starting weight")
    fit.add_argument("--bootstrap", type=int, default=0, help="bootstrap refits for CI")
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--mc-target-failures", type=int, default=100)
    fit.add_argument("--output", type=Path, default=None)
    fit.set_defaults(func=_cmd_fit)

    speedup = subparsers.add_parser("speedup", help="estimate direct-MC speedup")
    speedup.add_argument("--ler", type=float, required=True)
    speedup.add_argument("--spectrum-calls", type=int, required=True)
    speedup.add_argument("--mc-target-failures", type=int, default=100)
    speedup.add_argument("--relative-half-width", type=float, default=None)
    speedup.add_argument("--output", type=Path, default=None)
    speedup.set_defaults(func=_cmd_speedup)

    audit = subparsers.add_parser("audit", help="audit whether fixed-weight rows are safe to fit/report")
    audit.add_argument("--samples", type=Path, required=True, help="CSV/JSON with weight,shots,failures columns")
    audit.add_argument("--n", type=int, required=True, help="number of physical error bits")
    audit.add_argument("--k-logicals", type=int, required=True, help="number of logical bits in the failure predicate")
    audit.add_argument("--target-p", type=float, required=True, help="physical error rate at which to estimate LER")
    audit.add_argument("--w0", type=int, default=None, help="force ansatz starting weight")
    audit.add_argument("--min-shots-per-weight", type=int, default=256)
    audit.add_argument("--min-failures-per-positive-weight", type=int, default=25)
    audit.add_argument("--min-positive-weights", type=int, default=3)
    audit.add_argument("--zero-contribution-rtol", type=float, default=0.25)
    audit.add_argument("--zero-contribution-atol", type=float, default=1e-12)
    audit.add_argument("--relative-ci-target", type=float, default=0.5)
    audit.add_argument("--tail-mass-tolerance", type=float, default=1e-6)
    audit.add_argument("--output", type=Path, default=None)
    audit.set_defaults(func=_cmd_audit)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))
