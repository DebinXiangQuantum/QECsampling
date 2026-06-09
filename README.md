# Fast fixed-weight sampling for estimating quantum logical error rates

Decoder-agnostic fixed-weight sampling for estimating quantum
logical error rates, reproduced from IBM https://doi.org/10.48550/arXiv.2511.15177

This repository does not own a decoder.  You provide a decoder failure oracle, and
the library handles fixed-weight sampling, optional low-weight exhaustive
calibration, ansatz fitting, repeated-seed stability checks, and conservative
fit audits.

## Quick Start

Use `run_repeated_stability_sampling` when you want the practical BB-code style
criterion: run multiple seeds and check whether the fitted LERs stay in the
same order of magnitude.

```python
import numpy as np
from ibmsample import run_repeated_stability_sampling

def failure_fn(error_bits: np.ndarray) -> bool:
    # Compute syndrome, run your decoder, and compare decoded logical with
    # the true logical induced by error_bits.
    return bool(...)

result = run_repeated_stability_sampling(
    n=288,
    distance=18,
    target_p=0.001,
    k_logicals=12,
    failure_oracle=failure_fn,
    repeats=10,
    exact_weight_end=3,
    exact_cache_dir="ibmsample/results/exact_cache",
    max_calls=100_000,
    max_shots_per_weight=100_000,
    batch_size=64,
    stability_min_repeats=10,
    stability_log10_span_target=1.0,
)

print(result["stability_summary"][0])
```

The default stability gate is:

```text
stable if log10(max diagnostic LER / min diagnostic LER) <= 1.0
```

That means 10 repeated estimates must stay within one order of magnitude.  This
is a practical stability criterion, not a replacement for the stricter
per-weight uncertainty audit.

## Decoder Interface

You can pass either a function:

```python
def failure_fn(error_bits: np.ndarray) -> bool:
    return bool(...)
```

or an object with `is_failure(error_bits)`:

```python
class MyDecoderOracle:
    def __init__(self, decoder, H, L):
        self.decoder = decoder
        self.H = H
        self.L = L

    def is_failure(self, error_bits: np.ndarray) -> bool:
        syndrome = (error_bits @ self.H.T) % 2
        true_logical = (error_bits @ self.L.T) % 2
        correction = self.decoder.decode(syndrome)
        predicted_logical = (correction @ self.L.T) % 2
        return bool(np.any(predicted_logical != true_logical))
```

All high-level APIs accept either form.

## What The Sampler Does

The IBM fixed-weight method samples or measures

```text
f(w) = Pr[decoder fails | physical error has Hamming weight w]
```

then fits the three-parameter IBM ansatz

```text
f(w) = a * [1 - exp(-(f0/a) * (w/w0)^gamma)]
```

and estimates

```text
LER(p) = sum_w Binomial(n, p, w) * f(w)
```

The important practical detail is sample allocation.  Random fixed-weight
sampling can miss rare low-weight failures, causing an artificially small
onset weight and unstable extrapolated LERs.  For this reason the recommended
workflow uses:

- exhaustive low-weight calibration for small `w`, usually `w <= 3`;
- adaptive random sampling around uncertain/onset weights;
- repeated-seed stability checks;
- strict audit metadata for deciding whether a single fit is reportable.

## Main APIs

### `run_repeated_stability_sampling`

Recommended high-level interface.

```python
from ibmsample import run_repeated_stability_sampling

result = run_repeated_stability_sampling(
    n=N,
    distance=D,
    target_p=p,
    k_logicals=K,
    failure_oracle=failure_fn,
    repeats=10,
    exact_weight_end=3,
    exact_cache_dir="cache/exact",
    max_calls=100_000,
    max_shots_per_weight=100_000,
)
```

Returns:

- `records`: one spectrum fit per repeat;
- `stability_summary`: grouped stability metrics;
- `exact_weight_rows`: low-weight exhaustive rows used by every repeat.

Key fields in `stability_summary`:

- `stability_pass`: whether the repeated fits passed the configured gate;
- `diagnostic_ler_mean/min/max/cv`;
- `diagnostic_ler_log10_span`;
- `diagnostic_below_1e-9`;
- `safe_count`: how many repeats also passed the stricter audit.

### `sample_standard_failure_spectrum`

Single-run adaptive sampler with conservative audit.

```python
from ibmsample import sample_standard_failure_spectrum

result = sample_standard_failure_spectrum(
    n=N,
    distance=D,
    target_p=p,
    k_logicals=K,
    failure_fn=failure_fn,
    initial_weight_rows=exact_rows,
    max_calls=250_000,
)
```

If `safe_to_report=False`, `logical_error_rate` is `None`.  The fitted value is
kept only as `diagnostic_logical_error_rate`.

### `enumerate_fixed_weight_failures`

Exhaustively evaluates low fixed weights and optionally caches the result.

```python
from ibmsample import enumerate_fixed_weight_failures

exact_rows = enumerate_fixed_weight_failures(
    n=N,
    weights=[1, 2, 3],
    failure_oracle=failure_fn,
    cache_dir="cache/exact",
    cache_key="my-code:my-decoder:p=0.001",
)
```

Rows include `exact_exhaustive=True`, so audit code treats zero failures as an
exact observation instead of a random-sampling upper bound.

### `summarize_repeated_stability`

Use this when you already have records from another runner.

```python
from ibmsample import summarize_repeated_stability

summary = summarize_repeated_stability(
    records,
    min_repeats=10,
    log10_span_target=1.0,
)
```

## Strict Audit Versus Stability Gate

There are two different notions of quality:

| Field | Meaning |
| --- | --- |
| `safe_to_report` | A single fixed-weight fit passed conservative per-weight uncertainty checks. |
| `stability_pass` | Repeated seeds stay within the configured order-of-magnitude range. |

For paper-quality numbers, prefer `safe_to_report=True`.  For fast regression
tests and decoder comparisons, `stability_pass=True` is often enough to detect
and reject unstable extrapolations.

## CLI

Fit precomputed rows:

```bash
python -m ibmsample fit \
  --samples weight_rows.csv \
  --n 288 \
  --k-logicals 12 \
  --target-p 0.001 \
  --output spectrum_fit.json
```

Audit precomputed rows:

```bash
python -m ibmsample audit \
  --samples weight_rows.csv \
  --n 288 \
  --k-logicals 12 \
  --target-p 0.001 \
  --output spectrum_audit.json
```

Estimate direct-MC speedup:

```bash
python -m ibmsample speedup \
  --ler 3.5e-6 \
  --spectrum-calls 100000 \
  --mc-target-failures 100
```

## Notes

- The library is intentionally decoder-agnostic and has no dependency on a
  specific QEC code family.
- Low-weight exhaustive calibration is optional but strongly recommended when
  low-weight failures are rare and important.
- Exhaustive calibration can be expensive for large `n`; use `exact_cache_dir`
  to avoid recomputing it.
- The current ansatz implementation is IBM's three-parameter `f3` form.
