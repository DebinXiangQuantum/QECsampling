"""IBM-style fixed-weight failure-spectrum LER estimators.

The module is intentionally decoder-agnostic.  To sample a decoder, provide a
callable ``failure_fn(error_bits) -> bool``.  To reuse existing measurements,
pass rows containing ``weight``, ``shots``, and ``failures`` to
``fit_ansatz3`` or ``estimate_ler_from_weight_samples``.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

import numpy as np


class FailureOracle(Protocol):
    """Decoder abstraction accepted by the sampling routines."""

    def is_failure(self, error_bits: np.ndarray) -> bool:
        """Return whether the decoder fails on a binary physical error."""


@dataclass(frozen=True)
class WeightSample:
    """Failure observations conditioned on one physical-error Hamming weight."""

    weight: int
    shots: int
    failures: int

    @property
    def failure_fraction(self) -> float:
        return self.failures / max(1, self.shots)

    def to_dict(self, include_wilson: bool = True) -> dict[str, Any]:
        row: dict[str, Any] = {
            "weight": int(self.weight),
            "shots": int(self.shots),
            "failures": int(self.failures),
            "failure_fraction": float(self.failure_fraction),
        }
        if include_wilson:
            lo, hi = wilson_ci(self.failures, self.shots)
            row["wilson95_low"] = lo
            row["wilson95_high"] = hi
        return row

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "WeightSample":
        return cls(
            weight=int(row["weight"]),
            shots=int(row["shots"]),
            failures=int(row["failures"]),
        )


def wilson_ci(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float | None, float | None]:
    """Wilson score interval for a binomial proportion."""

    if trials <= 0:
        return None, None
    phat = successes / trials
    denom = 1.0 + z * z / trials
    centre = phat + z * z / (2.0 * trials)
    delta = z * math.sqrt((phat * (1.0 - phat) + z * z / (4.0 * trials)) / trials)
    return max(0.0, (centre - delta) / denom), min(1.0, (centre + delta) / denom)


def binom_pmf(n: int, w: int, p: float) -> float:
    """Stable binomial mass ``Pr[W=w]`` for ``W~Binomial(n,p)``."""

    if p <= 0.0:
        return 1.0 if w == 0 else 0.0
    if p >= 1.0:
        return 1.0 if w == n else 0.0
    logp = (
        math.lgamma(n + 1)
        - math.lgamma(w + 1)
        - math.lgamma(n - w + 1)
        + w * math.log(p)
        + (n - w) * math.log1p(-p)
    )
    return float(math.exp(logp))


def sample_weight_error(n: int, weight: int, rng: np.random.Generator) -> np.ndarray:
    """Uniformly sample a binary error vector with exactly ``weight`` ones."""

    if weight < 0 or weight > n:
        raise ValueError(f"weight must be in [0, {n}], got {weight}")
    error = np.zeros(int(n), dtype=np.uint8)
    if weight > 0:
        error[rng.choice(int(n), size=int(weight), replace=False)] = 1
    return error


def evaluate_failure_oracle(
    oracle: Callable[[np.ndarray], bool] | FailureOracle,
    error_bits: np.ndarray,
) -> bool:
    """Evaluate either a failure function or a decoder-like object.

    Accepted decoder abstractions:

    - a function ``failure_fn(error_bits) -> bool``;
    - an object implementing ``is_failure(error_bits) -> bool``.
    """

    if callable(oracle):
        return bool(oracle(error_bits))
    method = getattr(oracle, "is_failure", None)
    if method is None or not callable(method):
        raise TypeError("oracle must be callable or implement is_failure(error_bits)")
    return bool(method(error_bits))


def stable_seed(*parts: Any) -> int:
    """Deterministically combine arbitrary values into a uint32 seed."""

    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**32)


def enumerate_fixed_weight_failures(
    n: int,
    weights: Sequence[int],
    failure_oracle: Callable[[np.ndarray], bool] | FailureOracle,
    *,
    cache_dir: str | Path | None = None,
    cache_key: str | None = None,
) -> list[dict[str, Any]]:
    """Exhaustively enumerate selected fixed weights.

    This is intended for very low weights where random fixed-weight sampling is
    a poor way to prove that the failure probability is zero or tiny.  Returned
    rows include ``exact_exhaustive=True`` so downstream audits do not attach a
    Wilson random-sampling upper bound to zero failures.
    """

    selected = sorted({int(weight) for weight in weights if 0 <= int(weight) <= int(n)})
    if not selected:
        return []

    cache_path: Path | None = None
    if cache_dir is not None:
        cache_payload = {
            "n": int(n),
            "weights": selected,
            "cache_key": str(cache_key or "default"),
        }
        digest = hashlib.sha256(json.dumps(cache_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        cache_path = Path(cache_dir) / f"exact_n{int(n)}_w{max(selected)}_{digest}.json"
        if cache_path.exists():
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            rows = [dict(row) for row in payload.get("weight_rows", [])]
            if rows:
                return rows

    error = np.zeros(int(n), dtype=np.uint8)
    rows: list[dict[str, Any]] = []
    for weight in selected:
        population = math.comb(int(n), int(weight))
        failures = 0
        for combo in itertools.combinations(range(int(n)), int(weight)):
            if combo:
                error[list(combo)] = 1
            failures += int(evaluate_failure_oracle(failure_oracle, error))
            if combo:
                error[list(combo)] = 0
        frac = failures / max(1, population)
        rows.append({
            "weight": int(weight),
            "shots": int(population),
            "failures": int(failures),
            "failure_fraction": float(frac),
            "wilson95_low": float(frac),
            "wilson95_high": float(frac),
            "exact_exhaustive": True,
            "population": int(population),
        })

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "n": int(n),
                    "weights": selected,
                    "cache_key": str(cache_key or "default"),
                    "weight_rows": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return rows


def default_weight_range(
    n: int,
    distance: float,
    target_p: float,
    *,
    weights: Sequence[int] | None = None,
    weight_start: int | None = None,
    weight_end: int | None = None,
) -> list[int]:
    """Choose a compact default fixed-weight range for spectrum sampling."""

    if weights is not None:
        return sorted({int(w) for w in weights if 0 <= int(w) <= int(n)})
    d_int = max(2, int(math.ceil(float(distance))))
    start = max(1, int(weight_start)) if weight_start is not None else 1
    end = weight_end
    if end is None:
        end = max(d_int + 8, int(math.ceil(4.0 * max(float(target_p) * int(n), d_int / 2.0))))
    end = min(int(n), max(start, int(end)))
    return list(range(start, end + 1))


def _normalize_weight_rows(weight_rows: Iterable[WeightSample | Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in weight_rows:
        if isinstance(row, WeightSample):
            rows.append(row.to_dict())
        else:
            sample = WeightSample.from_mapping(row)
            merged = dict(row)
            merged.update(sample.to_dict(include_wilson=False))
            if "wilson95_low" not in merged or "wilson95_high" not in merged:
                lo, hi = wilson_ci(sample.failures, sample.shots)
                merged["wilson95_low"] = lo
                merged["wilson95_high"] = hi
            rows.append(merged)
    rows.sort(key=lambda item: int(item["weight"]))
    return rows


def ansatz3_value(weight: float, *, a: float, w0: int, f0: float, gamma: float) -> float:
    """Evaluate IBM's three-parameter failure-spectrum ansatz."""

    if weight < int(w0):
        return 0.0
    x = max(float(weight) / float(w0), 1.0e-12)
    if not (math.isfinite(f0) and math.isfinite(gamma)):
        return 1.0e-12
    value = float(a) * (1.0 - math.exp(-(max(float(f0), 1.0e-15) / float(a)) * (x ** float(gamma))))
    return min(1.0 - 1.0e-12, max(1.0e-12, value))


def fit_ansatz3(
    n: int,
    k_logicals: int,
    weight_rows: Iterable[WeightSample | Mapping[str, Any]],
    forced_w0: int | None = None,
) -> dict[str, Any]:
    """Fit ``f(w)=a[1-exp(-(f0/a)(w/w0)^gamma)]`` by binomial likelihood.

    SciPy's Nelder-Mead optimizer is used when available.  Without SciPy, a
    deterministic log-linear slope estimate is used as a fallback.
    """

    rows = [row for row in _normalize_weight_rows(weight_rows) if int(row["shots"]) > 0]
    if not rows:
        raise RuntimeError("cannot fit ansatz without weight samples")
    a = 1.0 - 2.0 ** (-max(1, int(k_logicals)))
    if forced_w0 is not None:
        w0 = int(forced_w0)
    else:
        observed = [int(row["weight"]) for row in rows if int(row["failures"]) > 0]
        w0 = min(observed) if observed else min(int(row["weight"]) for row in rows)
    w0 = max(1, min(int(n), int(w0)))

    def model(weight: float, f0: float, gamma: float) -> float:
        return ansatz3_value(weight, a=a, w0=w0, f0=f0, gamma=gamma)

    def nll_from_params(f0: float, gamma: float) -> float:
        total = 0.0
        for row in rows:
            shots = int(row["shots"])
            fails = int(row["failures"])
            prob = min(1.0 - 1.0e-12, max(1.0e-300, model(float(row["weight"]), f0, gamma)))
            total -= fails * math.log(prob) + (shots - fails) * math.log1p(-prob)
        return total

    initial_f0 = None
    for row in rows:
        if int(row["weight"]) == w0 and int(row["shots"]) > 0:
            initial_f0 = (int(row["failures"]) + 0.5) / (int(row["shots"]) + 1.0)
            break
    if initial_f0 is None:
        initial_f0 = max(1.0e-6, min(0.25, 1.0 / max(10.0, rows[0]["shots"])))
    initial_f0 = min(max(float(initial_f0), 1.0e-12), a * 0.999)
    initial_gamma = max(0.5, float(w0))
    fit_status = "log_linear_fallback"

    try:
        from scipy.optimize import minimize

        def objective(theta: np.ndarray) -> float:
            log_f0, log_gamma = float(theta[0]), float(theta[1])
            f0 = min(a * 0.999, max(1.0e-12, math.exp(log_f0)))
            gamma = min(100.0, max(0.05, math.exp(log_gamma)))
            return nll_from_params(f0, gamma)

        result = minimize(
            objective,
            np.asarray([math.log(initial_f0), math.log(initial_gamma)], dtype=float),
            method="Nelder-Mead",
            options={"maxiter": 300, "xatol": 1.0e-8, "fatol": 1.0e-6},
        )
        if (result.success or math.isfinite(float(result.fun))) and np.all(np.isfinite(result.x)):
            initial_f0 = min(a * 0.999, max(1.0e-12, math.exp(float(result.x[0]))))
            initial_gamma = min(100.0, max(0.05, math.exp(float(result.x[1]))))
            fit_status = "scipy_nelder_mead"
    except Exception:
        xs: list[float] = []
        ys: list[float] = []
        for row in rows:
            weight = int(row["weight"])
            shots = int(row["shots"])
            fails = int(row["failures"])
            if weight <= w0 or shots <= 0 or fails <= 0:
                continue
            frac = min(a * 0.999, max(1.0e-12, fails / shots))
            transformed = -a * math.log(max(1.0e-12, 1.0 - frac / a))
            if transformed <= 0.0:
                continue
            xs.append(math.log(weight / w0))
            ys.append(math.log(transformed / max(initial_f0, 1.0e-12)))
        if len(xs) >= 2:
            initial_gamma = min(100.0, max(0.05, float(np.polyfit(xs, ys, 1)[0])))

    fit_nll = nll_from_params(initial_f0, initial_gamma)
    estimated = [
        {
            "weight": int(w),
            "failure_fraction_fit": 0.0 if w < w0 else model(float(w), initial_f0, initial_gamma),
            "binomial_mass_at_target": None,
        }
        for w in range(int(n) + 1)
    ]
    return {
        "ansatz": "f3",
        "status": fit_status,
        "a": float(a),
        "w0": int(w0),
        "f0": float(initial_f0),
        "gamma": float(initial_gamma),
        "nll": float(fit_nll),
        "spectrum_fit": estimated,
    }


def estimate_from_fit(n: int, target_p: float, fit: Mapping[str, Any]) -> float:
    """Integrate a fitted failure spectrum against the binomial error weight."""

    total = 0.0
    for row in fit["spectrum_fit"]:
        w = int(row["weight"])
        f = float(row["failure_fraction_fit"])
        total += binom_pmf(int(n), w, float(target_p)) * f
    return min(1.0, max(0.0, float(total)))


def bootstrap_spectrum_ci(
    n: int,
    k_logicals: int,
    target_p: float,
    weight_rows: Iterable[WeightSample | Mapping[str, Any]],
    forced_w0: int | None = None,
    bootstrap: int = 100,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[float | None, float | None]:
    """Bootstrap fixed-weight counts and refit the ansatz."""

    if bootstrap <= 0:
        return None, None
    rows = _normalize_weight_rows(weight_rows)
    local_rng = rng if rng is not None else np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(int(bootstrap)):
        sampled: list[dict[str, Any]] = []
        for row in rows:
            shots = int(row["shots"])
            frac = int(row["failures"]) / max(1, shots)
            sampled.append({
                **row,
                "failures": int(local_rng.binomial(shots, min(1.0, max(0.0, frac)))),
            })
        try:
            fit = fit_ansatz3(n, k_logicals, sampled, forced_w0)
            values.append(estimate_from_fit(n, target_p, fit))
        except Exception:
            continue
    if len(values) < 4:
        return None, None
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def sample_fixed_weight_spectrum(
    n: int,
    weights: Sequence[int],
    shots_per_weight: int,
    failure_fn: Callable[[np.ndarray], bool] | FailureOracle,
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Run fixed-weight sampling with an arbitrary decoder failure oracle."""

    if shots_per_weight <= 0:
        raise ValueError("shots_per_weight must be positive")
    local_rng = rng if rng is not None else np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    calls = 0
    for weight in weights:
        failures = 0
        for _ in range(int(shots_per_weight)):
            error = sample_weight_error(int(n), int(weight), local_rng)
            failures += int(evaluate_failure_oracle(failure_fn, error))
            calls += 1
        sample = WeightSample(weight=int(weight), shots=int(shots_per_weight), failures=int(failures))
        rows.append(sample.to_dict())
    return {
        "method": "spectrum",
        "n": int(n),
        "shots_per_weight": int(shots_per_weight),
        "weights": [int(w) for w in weights],
        "decoder_calls": int(calls),
        "weight_rows": rows,
    }


def assess_spectrum_fit_quality(
    n: int,
    target_p: float,
    weight_rows: Iterable[WeightSample | Mapping[str, Any]],
    *,
    k_logicals: int | None = None,
    fit: Mapping[str, Any] | None = None,
    forced_w0: int | None = None,
    min_shots_per_weight: int = 256,
    min_failures_per_positive_weight: int = 25,
    min_positive_weights: int = 3,
    zero_contribution_rtol: float = 0.25,
    zero_contribution_atol: float = 1.0e-12,
    relative_ci_target: float = 0.5,
    tail_mass_tolerance: float = 1.0e-6,
) -> dict[str, Any]:
    """Audit whether fixed-weight samples are adequate for ansatz reporting.

    The audit is intentionally conservative.  Zero-failure low-weight samples
    are not treated as proof that ``f(w)=0`` unless their Wilson upper bound has
    negligible contribution to the target ``P(p)``.  This prevents the common
    failure mode where high-weight failures satisfy a global target count while
    the low-weight region driving the LER estimate remains unconstrained.
    """

    rows = _normalize_weight_rows(weight_rows)
    if not rows:
        return {
            "safe_to_report": False,
            "status": "no_weight_rows",
            "issues": ["no fixed-weight samples were provided"],
            "suggested_weights": [],
            "rows": [],
        }

    fit_obj: Mapping[str, Any] | None = fit
    fit_error: str | None = None
    if fit_obj is None and k_logicals is not None:
        try:
            fit_obj = fit_ansatz3(int(n), int(k_logicals), rows, forced_w0)
        except Exception as exc:  # pragma: no cover - diagnostic path
            fit_error = repr(exc)

    estimate: float | None = None
    fit_by_weight: dict[int, float] = {}
    if fit_obj is not None:
        try:
            estimate = estimate_from_fit(int(n), float(target_p), fit_obj)
            fit_by_weight = {
                int(row["weight"]): float(row["failure_fraction_fit"])
                for row in fit_obj.get("spectrum_fit", [])
            }
        except Exception as exc:  # pragma: no cover - diagnostic path
            fit_error = repr(exc)
            fit_obj = None

    positive_rows = [row for row in rows if int(row["failures"]) > 0]
    positive_weights = [int(row["weight"]) for row in positive_rows]
    first_positive_weight = min(positive_weights) if positive_weights else None
    onset_weight = int(forced_w0) if forced_w0 is not None else (
        int(fit_obj["w0"]) if fit_obj is not None and "w0" in fit_obj else first_positive_weight
    )
    if onset_weight is None:
        onset_weight = min(int(row["weight"]) for row in rows)

    estimate_floor = max(float(estimate or 0.0), 1.0e-300)
    zero_threshold = max(float(zero_contribution_atol), float(zero_contribution_rtol) * estimate_floor)
    ci_threshold = max(float(zero_contribution_atol), float(relative_ci_target) * estimate_floor)

    diagnostics: list[dict[str, Any]] = []
    zero_upper_contribution = 0.0
    ci_width_contribution = 0.0
    suggested: list[tuple[float, int]] = []
    issues: list[str] = []
    unsupported_zero_weights: list[int] = []
    under_sampled_positive_weights: list[int] = []

    for row in rows:
        weight = int(row["weight"])
        shots = int(row["shots"])
        failures = int(row["failures"])
        exact_exhaustive = bool(row.get("exact_exhaustive"))
        frac = failures / max(1, shots)
        if exact_exhaustive:
            lo_f = frac
            hi_f = frac
        else:
            lo, hi = wilson_ci(failures, shots)
            lo_f = 0.0 if lo is None else float(lo)
            hi_f = 1.0 if hi is None else float(hi)
        mass = binom_pmf(int(n), weight, float(target_p))
        fit_frac = fit_by_weight.get(weight)
        fit_contribution = None if fit_frac is None else float(fit_frac) * mass
        upper_contribution = hi_f * mass
        width_contribution = max(0.0, hi_f - lo_f) * mass
        ci_width_contribution += width_contribution

        reasons: list[str] = []
        if not exact_exhaustive and shots < int(min_shots_per_weight):
            reasons.append("below_min_shots")

        below_forced_onset = forced_w0 is not None and weight < int(forced_w0)
        if failures == 0 and not exact_exhaustive and not below_forced_onset:
            zero_upper_contribution += upper_contribution
            if upper_contribution > zero_threshold:
                reasons.append("zero_count_upper_bound_can_dominate")
                unsupported_zero_weights.append(weight)

        near_onset = first_positive_weight is not None and weight <= first_positive_weight + 2
        material_positive = (
            upper_contribution > zero_threshold
            or (fit_contribution is not None and fit_contribution > zero_threshold)
            or near_onset
        )
        if (
            failures > 0
            and not exact_exhaustive
            and failures < int(min_failures_per_positive_weight)
            and material_positive
        ):
            reasons.append("too_few_failures_at_positive_weight")
            under_sampled_positive_weights.append(weight)

        if width_contribution > ci_threshold and not below_forced_onset:
            reasons.append("wide_contribution_interval")

        priority = 0.0
        if reasons:
            priority = max(
                upper_contribution,
                width_contribution,
                0.0 if fit_contribution is None else float(fit_contribution),
                mass * max(frac, 1.0 / max(1, shots + 1)),
            )
            if "zero_count_upper_bound_can_dominate" in reasons:
                priority *= 10.0
            if "too_few_failures_at_positive_weight" in reasons:
                priority *= 5.0
            suggested.append((priority, weight))

        diagnostics.append({
            "weight": weight,
            "shots": shots,
            "failures": failures,
            "failure_fraction": frac,
            "wilson95_low": lo_f,
            "wilson95_high": hi_f,
            "binomial_mass_at_target": mass,
            "fit_failure_fraction": fit_frac,
            "fit_contribution": fit_contribution,
            "wilson_upper_contribution": upper_contribution,
            "wilson_width_contribution": width_contribution,
            "exact_exhaustive": exact_exhaustive,
            "needs_more_sampling": bool(reasons),
            "reasons": reasons,
        })

    if fit_error is not None:
        issues.append(f"fit failed: {fit_error}")
    if fit_obj is None:
        issues.append("no usable ansatz fit")
    if len(positive_rows) < int(min_positive_weights):
        issues.append(
            f"only {len(positive_rows)} positive fixed-weight points; "
            f"need at least {int(min_positive_weights)}"
        )
    if unsupported_zero_weights:
        issues.append(
            "zero-failure weights still have material Wilson upper-bound "
            f"contribution: {unsupported_zero_weights[:12]}"
        )
    if under_sampled_positive_weights:
        issues.append(
            "positive fixed-weight points have too few observed failures: "
            f"{sorted(set(under_sampled_positive_weights))[:12]}"
        )
    if ci_width_contribution > ci_threshold:
        issues.append(
            "aggregate fixed-weight Wilson interval contribution is too wide "
            f"({ci_width_contribution:.3g} > {ci_threshold:.3g})"
        )

    min_weight = min(int(row["weight"]) for row in rows)
    max_weight = max(int(row["weight"]) for row in rows)
    lower_mass = sum(binom_pmf(int(n), w, float(target_p)) for w in range(0, min_weight))
    upper_mass = sum(binom_pmf(int(n), w, float(target_p)) for w in range(max_weight + 1, int(n) + 1))
    if upper_mass > float(tail_mass_tolerance):
        issues.append(
            f"sampled weight range misses high-weight binomial mass {upper_mass:.3g}; "
            "extend weight_end"
        )

    suggested_weights = [
        weight for _priority, weight in sorted(set(suggested), key=lambda item: (-item[0], item[1]))
    ]
    safe_to_report = not issues
    return {
        "safe_to_report": bool(safe_to_report),
        "status": "ok" if safe_to_report else "needs_more_sampling",
        "issues": issues,
        "suggested_weights": suggested_weights,
        "estimate": estimate,
        "fit_w0": int(fit_obj["w0"]) if fit_obj is not None and "w0" in fit_obj else None,
        "forced_w0": None if forced_w0 is None else int(forced_w0),
        "first_positive_weight": first_positive_weight,
        "positive_weight_count": int(len(positive_rows)),
        "zero_upper_contribution": float(zero_upper_contribution),
        "ci_width_contribution": float(ci_width_contribution),
        "zero_contribution_threshold": float(zero_threshold),
        "ci_width_threshold": float(ci_threshold),
        "sampled_lower_binomial_mass": float(lower_mass),
        "sampled_upper_binomial_mass": float(upper_mass),
        "rows": diagnostics,
    }


def sample_standard_failure_spectrum(
    n: int,
    distance: float,
    target_p: float,
    k_logicals: int,
    failure_fn: Callable[[np.ndarray], bool] | FailureOracle,
    *,
    initial_weight_rows: Iterable[WeightSample | Mapping[str, Any]] | None = None,
    weights: Sequence[int] | None = None,
    weight_start: int | None = None,
    weight_end: int | None = None,
    forced_w0: int | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    initial_shots_per_weight: int = 64,
    batch_size: int = 64,
    min_shots_per_weight: int = 256,
    min_failures_per_positive_weight: int = 25,
    min_positive_weights: int = 3,
    zero_contribution_rtol: float = 0.25,
    zero_contribution_atol: float = 1.0e-12,
    relative_ci_target: float = 0.5,
    tail_mass_tolerance: float = 1.0e-6,
    max_calls: int = 250_000,
    max_shots_per_weight: int = 100_000,
    max_active_weights_per_round: int = 8,
    bootstrap: int = 0,
) -> dict[str, Any]:
    """Run a conservative IBM fixed-weight spectrum sampling schedule.

    This is the recommended decoder-agnostic entry point.  It keeps sampling
    low/uncertain weights until the fixed-weight evidence is adequate for the
    ansatz fit, or reports that the requested budget cannot certify the fit.
    """

    if initial_shots_per_weight <= 0:
        raise ValueError("initial_shots_per_weight must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if min_shots_per_weight <= 0:
        raise ValueError("min_shots_per_weight must be positive")
    if max_calls <= 0:
        raise ValueError("max_calls must be positive")
    if max_shots_per_weight <= 0:
        raise ValueError("max_shots_per_weight must be positive")
    if max_active_weights_per_round <= 0:
        raise ValueError("max_active_weights_per_round must be positive")

    selected_weights = default_weight_range(
        int(n),
        float(distance),
        float(target_p),
        weights=weights,
        weight_start=weight_start,
        weight_end=weight_end,
    )
    if not selected_weights:
        raise ValueError("empty weight range")

    local_rng = rng if rng is not None else np.random.default_rng(seed)
    state = {int(w): {"weight": int(w), "shots": 0, "failures": 0} for w in selected_weights}
    initial_weight_calls = 0
    if initial_weight_rows is not None:
        for row in _normalize_weight_rows(initial_weight_rows):
            weight = int(row["weight"])
            if weight not in state:
                continue
            merged = {
                "weight": weight,
                "shots": int(row["shots"]),
                "failures": int(row["failures"]),
            }
            if bool(row.get("exact_exhaustive")):
                merged["exact_exhaustive"] = True
                if "population" in row:
                    merged["population"] = int(row["population"])
            state[weight].update(merged)
            initial_weight_calls += int(row["shots"])
    calls = 0
    rounds = 0
    stop_reason = "max_calls"

    def take(weight: int, count: int) -> None:
        nonlocal calls
        row = state[int(weight)]
        if bool(row.get("exact_exhaustive")):
            return
        budget = min(
            int(count),
            int(max_calls) - calls,
            int(max_shots_per_weight) - int(row["shots"]),
        )
        for _ in range(max(0, budget)):
            error = sample_weight_error(int(n), int(weight), local_rng)
            row["failures"] += int(evaluate_failure_oracle(failure_fn, error))
            row["shots"] += 1
            calls += 1

    # Initial broad sweep: every selected weight receives a floor before any
    # global stopping decision is considered.
    for weight in selected_weights:
        if calls >= int(max_calls):
            break
        row = state[int(weight)]
        if bool(row.get("exact_exhaustive")):
            continue
        take(int(weight), max(0, int(initial_shots_per_weight) - int(row["shots"])))
    rounds += 1

    final_fit: dict[str, Any] | None = None
    final_estimate: float | None = None
    final_quality: dict[str, Any] | None = None

    while calls < int(max_calls):
        rows = [dict(state[int(w)]) for w in selected_weights]
        try:
            final_fit = fit_ansatz3(int(n), int(k_logicals), rows, forced_w0)
            final_estimate = estimate_from_fit(int(n), float(target_p), final_fit)
        except Exception:
            final_fit = None
            final_estimate = None
        final_quality = assess_spectrum_fit_quality(
            int(n),
            float(target_p),
            rows,
            k_logicals=int(k_logicals),
            fit=final_fit,
            forced_w0=forced_w0,
            min_shots_per_weight=int(min_shots_per_weight),
            min_failures_per_positive_weight=int(min_failures_per_positive_weight),
            min_positive_weights=int(min_positive_weights),
            zero_contribution_rtol=float(zero_contribution_rtol),
            zero_contribution_atol=float(zero_contribution_atol),
            relative_ci_target=float(relative_ci_target),
            tail_mass_tolerance=float(tail_mass_tolerance),
        )
        if bool(final_quality["safe_to_report"]):
            stop_reason = "quality_target_reached"
            break

        candidates = [
            int(w)
            for w in final_quality.get("suggested_weights", [])
            if int(state[int(w)]["shots"]) < int(max_shots_per_weight)
            and not bool(state[int(w)].get("exact_exhaustive"))
        ]
        if not candidates:
            # If the fit is not ready but no row-specific suggestion remains,
            # sample the highest binomial-mass weights that still have budget.
            candidates = [
                int(w)
                for w in sorted(
                    selected_weights,
                    key=lambda item: binom_pmf(int(n), int(item), float(target_p)),
                    reverse=True,
                )
                if int(state[int(w)]["shots"]) < int(max_shots_per_weight)
                and not bool(state[int(w)].get("exact_exhaustive"))
            ]
        if not candidates:
            stop_reason = "quality_unmet_max_shots_per_weight"
            break

        for weight in candidates[: int(max_active_weights_per_round)]:
            if calls >= int(max_calls):
                break
            take(int(weight), int(batch_size))
        rounds += 1

    rows = [dict(state[int(w)]) for w in selected_weights]
    try:
        final_fit = fit_ansatz3(int(n), int(k_logicals), rows, forced_w0)
        final_estimate = estimate_from_fit(int(n), float(target_p), final_fit)
    except Exception:
        final_fit = None
        final_estimate = None
    final_quality = assess_spectrum_fit_quality(
        int(n),
        float(target_p),
        rows,
        k_logicals=int(k_logicals),
        fit=final_fit,
        forced_w0=forced_w0,
        min_shots_per_weight=int(min_shots_per_weight),
        min_failures_per_positive_weight=int(min_failures_per_positive_weight),
        min_positive_weights=int(min_positive_weights),
        zero_contribution_rtol=float(zero_contribution_rtol),
        zero_contribution_atol=float(zero_contribution_atol),
        relative_ci_target=float(relative_ci_target),
        tail_mass_tolerance=float(tail_mass_tolerance),
    )
    if calls >= int(max_calls) and not bool(final_quality["safe_to_report"]):
        stop_reason = "max_calls"

    ci_low: float | None = None
    ci_high: float | None = None
    if final_fit is not None and int(bootstrap) > 0:
        ci_low, ci_high = bootstrap_spectrum_ci(
            int(n),
            int(k_logicals),
            float(target_p),
            rows,
            forced_w0=forced_w0,
            bootstrap=int(bootstrap),
            rng=local_rng,
        )
    if final_fit is not None:
        for row in final_fit["spectrum_fit"]:
            row["binomial_mass_at_target"] = binom_pmf(int(n), int(row["weight"]), float(target_p))

    safe_to_report = bool(final_quality["safe_to_report"])
    reportable_estimate = float(final_estimate) if safe_to_report and final_estimate is not None else None
    diagnostic_estimate = None if final_estimate is None else float(final_estimate)

    return {
        "method": "standard_failure_spectrum",
        "n": int(n),
        "k_logicals": int(k_logicals),
        "target_p": float(target_p),
        "logical_error_rate": reportable_estimate,
        "diagnostic_logical_error_rate": diagnostic_estimate,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "decoder_calls": int(calls),
        "initial_weight_calls": int(initial_weight_calls),
        "shots": int(sum(int(row["shots"]) for row in rows)),
        "failures": int(sum(int(row["failures"]) for row in rows)),
        "weights": [int(w) for w in selected_weights],
        "weight_rows": _normalize_weight_rows(rows),
        "fit": final_fit,
        "quality": final_quality,
        "safe_to_report": safe_to_report,
        "stop_reason": stop_reason,
        "spectrum_rounds": int(rounds),
        "settings": {
            "initial_shots_per_weight": int(initial_shots_per_weight),
            "batch_size": int(batch_size),
            "min_shots_per_weight": int(min_shots_per_weight),
            "min_failures_per_positive_weight": int(min_failures_per_positive_weight),
            "min_positive_weights": int(min_positive_weights),
            "zero_contribution_rtol": float(zero_contribution_rtol),
            "zero_contribution_atol": float(zero_contribution_atol),
            "relative_ci_target": float(relative_ci_target),
            "tail_mass_tolerance": float(tail_mass_tolerance),
            "max_calls": int(max_calls),
            "max_shots_per_weight": int(max_shots_per_weight),
            "max_active_weights_per_round": int(max_active_weights_per_round),
            "forced_w0": None if forced_w0 is None else int(forced_w0),
        },
    }


def _finite_ler_value(record: Mapping[str, Any]) -> float | None:
    value = record.get("diagnostic_logical_error_rate")
    if value is None:
        value = record.get("logical_error_rate")
    if value is None:
        return None
    try:
        parsed = float(value)
    except Exception:
        return None
    if not math.isfinite(parsed) or parsed <= 0.0:
        return None
    return parsed


def summarize_repeated_stability(
    records: Sequence[Mapping[str, Any]],
    *,
    group_keys: Sequence[str] = ("code", "noise_p", "decoder"),
    min_repeats: int = 10,
    log10_span_target: float = 1.0,
    cv_target: float | None = None,
    min_ler: float = 0.0,
) -> list[dict[str, Any]]:
    """Summarize whether repeated spectrum estimates are order-stable."""

    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for record in records:
        if record.get("status", "ok") != "ok":
            continue
        key = tuple(record.get(name) for name in group_keys)
        groups.setdefault(key, []).append(record)

    summaries: list[dict[str, Any]] = []
    for key, group in sorted(groups.items(), key=lambda item: tuple(str(part) for part in item[0])):
        diagnostic_values = [
            float(value)
            for value in (_finite_ler_value(record) for record in group)
            if value is not None
        ]
        reportable_values = [
            float(record["logical_error_rate"])
            for record in group
            if record.get("logical_error_rate") is not None
        ]
        issues: list[str] = []
        if len(group) < int(min_repeats):
            issues.append(f"only {len(group)} records; need at least {int(min_repeats)}")
        if len(diagnostic_values) < int(min_repeats):
            issues.append(f"only {len(diagnostic_values)} positive diagnostic LER values")

        diagnostic_mean = float(np.mean(diagnostic_values)) if diagnostic_values else None
        diagnostic_stdev = float(np.std(diagnostic_values, ddof=1)) if len(diagnostic_values) > 1 else 0.0
        diagnostic_min = min(diagnostic_values) if diagnostic_values else None
        diagnostic_max = max(diagnostic_values) if diagnostic_values else None
        diagnostic_cv = (
            float(diagnostic_stdev / diagnostic_mean)
            if diagnostic_mean is not None and diagnostic_mean > 0.0 and len(diagnostic_values) > 1
            else None
        )
        if diagnostic_values:
            logs = [math.log10(value) for value in diagnostic_values]
            log10_span = float(max(logs) - min(logs))
        else:
            log10_span = None

        if log10_span is None or log10_span > float(log10_span_target):
            issues.append(f"log10 span {log10_span} exceeds target {float(log10_span_target):g}")
        if cv_target is not None and diagnostic_cv is not None and diagnostic_cv > float(cv_target):
            issues.append(f"CV {diagnostic_cv:.3g} exceeds target {float(cv_target):g}")
        if diagnostic_min is not None and diagnostic_min < float(min_ler):
            issues.append(f"minimum diagnostic LER {diagnostic_min:.3g} below floor {float(min_ler):g}")

        row = {str(name): key[idx] for idx, name in enumerate(group_keys)}
        row.update({
            "records": int(len(group)),
            "diagnostic_count": int(len(diagnostic_values)),
            "safe_count": int(len(reportable_values)),
            "stability_pass": bool(not issues),
            "stability_status": "stable" if not issues else "unstable",
            "stability_issues": issues,
            "stability_min_repeats": int(min_repeats),
            "stability_log10_span_target": float(log10_span_target),
            "stability_cv_target": cv_target,
            "stability_min_ler": float(min_ler),
            "diagnostic_ler_mean": diagnostic_mean,
            "diagnostic_ler_stdev": diagnostic_stdev,
            "diagnostic_ler_min": diagnostic_min,
            "diagnostic_ler_max": diagnostic_max,
            "diagnostic_ler_cv": diagnostic_cv,
            "diagnostic_ler_log10_span": log10_span,
            "diagnostic_below_1e-9": int(sum(value < 1.0e-9 for value in diagnostic_values)),
            "reportable_ler_mean": float(np.mean(reportable_values)) if reportable_values else None,
            "reportable_ler_min": min(reportable_values) if reportable_values else None,
            "reportable_ler_max": max(reportable_values) if reportable_values else None,
        })
        summaries.append(row)
    return summaries


def run_repeated_stability_sampling(
    n: int,
    distance: float,
    target_p: float,
    k_logicals: int,
    failure_oracle: Callable[[np.ndarray], bool] | FailureOracle,
    *,
    repeats: int = 10,
    seed: int | None = None,
    code: str | None = None,
    decoder: str | None = None,
    exact_weight_end: int = 0,
    exact_weight_rows: Iterable[WeightSample | Mapping[str, Any]] | None = None,
    exact_cache_dir: str | Path | None = None,
    exact_cache_key: str | None = None,
    stability_min_repeats: int = 10,
    stability_log10_span_target: float = 1.0,
    stability_cv_target: float | None = None,
    stability_min_ler: float = 0.0,
    **sampler_kwargs: Any,
) -> dict[str, Any]:
    """Run repeated IBM spectrum sampling and apply the stability gate."""

    if repeats <= 0:
        raise ValueError("repeats must be positive")
    selected_weights = default_weight_range(
        int(n),
        float(distance),
        float(target_p),
        weights=sampler_kwargs.get("weights"),
        weight_start=sampler_kwargs.get("weight_start"),
        weight_end=sampler_kwargs.get("weight_end"),
    )
    if exact_weight_rows is not None:
        exact_rows = _normalize_weight_rows(exact_weight_rows)
    else:
        exact_weights = [weight for weight in selected_weights if weight <= int(exact_weight_end)]
        exact_rows = enumerate_fixed_weight_failures(
            int(n),
            exact_weights,
            failure_oracle,
            cache_dir=exact_cache_dir,
            cache_key=exact_cache_key or f"{code or 'code'}:{decoder or 'decoder'}:{target_p:g}",
        )

    records: list[dict[str, Any]] = []
    for repeat in range(int(repeats)):
        repeat_seed = stable_seed(seed if seed is not None else 0, repeat, code or "", decoder or "", target_p)
        sampled = sample_standard_failure_spectrum(
            int(n),
            float(distance),
            float(target_p),
            int(k_logicals),
            failure_oracle,
            initial_weight_rows=exact_rows,
            seed=repeat_seed,
            **sampler_kwargs,
        )
        record = {
            "status": "ok",
            "code": code,
            "noise_p": float(target_p),
            "decoder": decoder,
            "repeat": int(repeat),
            "seed": int(repeat_seed),
            "logical_error_rate": sampled.get("logical_error_rate"),
            "diagnostic_logical_error_rate": sampled.get("diagnostic_logical_error_rate"),
            "spectrum_safe_to_report": bool(sampled.get("safe_to_report")),
            "spectrum_quality_status": (sampled.get("quality") or {}).get("status"),
            "spectrum_quality_issues": (sampled.get("quality") or {}).get("issues", []),
            "stop_reason": sampled.get("stop_reason"),
            "shots": int(sampled.get("shots", 0)),
            "fixed_weight_failures": int(sampled.get("failures", 0)),
            "weights": sampled.get("weights"),
            "weight_rows": sampled.get("weight_rows"),
            "fit": sampled.get("fit"),
            "quality": sampled.get("quality"),
        }
        records.append(record)

    stability_summary = summarize_repeated_stability(
        records,
        min_repeats=int(stability_min_repeats),
        log10_span_target=float(stability_log10_span_target),
        cv_target=stability_cv_target,
        min_ler=float(stability_min_ler),
    )
    return {
        "method": "repeated_stability_sampling",
        "records": records,
        "stability_summary": stability_summary,
        "exact_weight_rows": exact_rows,
        "settings": {
            "n": int(n),
            "distance": float(distance),
            "target_p": float(target_p),
            "k_logicals": int(k_logicals),
            "repeats": int(repeats),
            "exact_weight_end": int(exact_weight_end),
            "stability_min_repeats": int(stability_min_repeats),
            "stability_log10_span_target": float(stability_log10_span_target),
            "stability_cv_target": stability_cv_target,
            "stability_min_ler": float(stability_min_ler),
        },
    }


def estimate_ler_from_weight_samples(
    n: int,
    k_logicals: int,
    target_p: float,
    weight_rows: Iterable[WeightSample | Mapping[str, Any]],
    *,
    forced_w0: int | None = None,
    bootstrap: int = 0,
    seed: int | None = None,
) -> dict[str, Any]:
    """Fit the spectrum ansatz and estimate LER from fixed-weight samples."""

    rows = _normalize_weight_rows(weight_rows)
    fit = fit_ansatz3(n, k_logicals, rows, forced_w0)
    estimate = estimate_from_fit(n, target_p, fit)
    ci_low, ci_high = bootstrap_spectrum_ci(
        n,
        k_logicals,
        target_p,
        rows,
        forced_w0=forced_w0,
        bootstrap=bootstrap,
        seed=seed,
    )
    for row in fit["spectrum_fit"]:
        row["binomial_mass_at_target"] = binom_pmf(int(n), int(row["weight"]), float(target_p))
    return {
        "method": "spectrum",
        "n": int(n),
        "k_logicals": int(k_logicals),
        "target_p": float(target_p),
        "logical_error_rate": float(estimate),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "decoder_calls": int(sum(int(row["shots"]) for row in rows)),
        "failures": int(sum(int(row["failures"]) for row in rows)),
        "shots": int(sum(int(row["shots"]) for row in rows)),
        "weight_rows": rows,
        "fit": fit,
    }


def mc_shots_for_failures(ler: float, target_failures: int = 100) -> int:
    """Direct-MC shots needed in expectation to see ``target_failures``."""

    if ler <= 0.0:
        return math.inf  # type: ignore[return-value]
    return int(math.ceil(int(target_failures) / float(ler)))


def mc_shots_for_relative_ci(
    ler: float,
    *,
    relative_half_width: float = 0.2,
    z: float = 1.959963984540054,
) -> int:
    """Approximate MC shots for a target relative normal-approx CI half-width."""

    if ler <= 0.0:
        return math.inf  # type: ignore[return-value]
    if relative_half_width <= 0.0:
        raise ValueError("relative_half_width must be positive")
    failures = (float(z) / float(relative_half_width)) ** 2
    return int(math.ceil(failures * (1.0 - float(ler)) / float(ler)))


def estimate_mc_speedup(
    ler: float,
    spectrum_calls: int,
    *,
    target_failures: int = 100,
    relative_half_width: float | None = None,
) -> dict[str, Any]:
    """Estimate direct-MC-vs-spectrum speedup from a target LER."""

    if relative_half_width is None:
        mc_shots = mc_shots_for_failures(ler, target_failures=target_failures)
        basis = f"mc_expected_{target_failures}_failures"
    else:
        mc_shots = mc_shots_for_relative_ci(ler, relative_half_width=relative_half_width)
        basis = f"mc_relative_ci_half_width_{relative_half_width:g}"
    speedup = math.inf if spectrum_calls <= 0 else float(mc_shots) / float(spectrum_calls)
    return {
        "basis": basis,
        "logical_error_rate": float(ler),
        "spectrum_calls": int(spectrum_calls),
        "mc_shots": int(mc_shots) if math.isfinite(mc_shots) else math.inf,
        "speedup": float(speedup),
    }
