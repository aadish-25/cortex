"""Statistical helpers for Wilson 95% intervals, zero-event upper bounds, and bootstrap CIs."""

import math
import random
from typing import Dict, List, Optional, Sequence

Z_95 = 1.959963984540054


def wilson_ci(k: int, n: int, raw_run_path: str) -> Dict[str, object]:
    """Computes exact Wilson 95% confidence interval (and zero-event upper bound when k == 0)."""
    if n <= 0:
        raise ValueError(f"n must be >= 1, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k={k} out of bounds for n={n}")

    p = k / n
    z2 = Z_95 * Z_95
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (Z_95 * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))) / denom
    low = max(0.0, round(center - half, 6))
    high = min(1.0, round(center + half, 6))
    zero_upper: Optional[float] = round(z2 / (n + z2), 6) if k == 0 else None

    return {
        "k": k,
        "n": n,
        "rate": round(p, 6),
        "ci_95_low": low,
        "ci_95_high": high,
        "zero_event_upper_bound_95": zero_upper,
        "raw_run_path": raw_run_path,
    }


def bootstrap_mean_ci(
    values: Sequence[float],
    raw_run_path: str,
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """Computes bootstrap 95% percentile CI around the sample mean."""
    n = len(values)
    if n == 0:
        raise ValueError("Cannot compute bootstrap CI on empty values")
    mean_val = sum(values) / n
    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(n_resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    low = means[int(0.025 * (n_resamples - 1))]
    high = means[int(0.975 * (n_resamples - 1))]
    return {
        "n": n,
        "mean": round(mean_val, 6),
        "ci_95_low": round(low, 6),
        "ci_95_high": round(high, 6),
        "raw_run_path": raw_run_path,
    }


def latency_summary(
    latencies_ms: Sequence[float],
    repeats: int,
    raw_run_path: str,
    n_queries: Optional[int] = None,
) -> Dict[str, object]:
    """Computes p50, p95, and mean latency metrics cleanly."""
    if not latencies_ms:
        raise ValueError("latencies_ms cannot be empty")
    s = sorted(float(x) for x in latencies_ms)
    n_obs = len(s)
    p50 = s[int(0.50 * (n_obs - 1))]
    p95 = s[int(0.95 * (n_obs - 1))]
    mean_ms = sum(s) / n_obs
    return {
        "n": n_queries if n_queries is not None else n_obs,
        "repeats": repeats,
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "mean_ms": round(mean_ms, 3),
        "raw_run_path": raw_run_path,
    }
