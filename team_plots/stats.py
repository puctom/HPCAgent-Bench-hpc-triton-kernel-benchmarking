"""Statistics for the plots, following Hoefler & Belli, "Scientific Benchmarking of Parallel Computing Systems"
(SC'15): timings are not normally distributed, so summarize them with the median and a NONPARAMETRIC confidence
interval of the median (Le Boudec's rank method, their Section 3.1.3), and compare by confidence intervals."""

import math

Z95 = 1.96  # standard normal quantile for a 95% interval


def median(reps: list[float]) -> float:
    """Median of the repetitions."""
    r = sorted(reps)
    n = len(r)
    return r[n // 2] if n % 2 else (r[n // 2 - 1] + r[n // 2]) / 2


def median_ci(reps: list[float], z: float = Z95) -> tuple[float, float]:
    """95% confidence interval of the median: the measurements at ranks floor((n - z sqrt n) / 2) and
    ceil(1 + (n + z sqrt n) / 2) (1-based) of the sorted repetitions. Needs more than 5 repetitions."""
    n = len(reps)
    if n <= 5:
        raise ValueError(f"a nonparametric CI needs more than 5 repetitions, got {n}")
    r = sorted(reps)
    lo = max(math.floor((n - z * math.sqrt(n)) / 2), 1)
    hi = min(math.ceil(1 + (n + z * math.sqrt(n)) / 2), n)
    return r[lo - 1], r[hi - 1]


def ratio_ci(base: tuple[float, float], ms: tuple[float, float]) -> tuple[float, float]:
    """Conservative interval of the speedup baseline/ms from the two medians' CIs: (base_lo / ms_hi,
    base_hi / ms_lo). Wider than an exact interval; if it excludes 1, the difference is significant."""
    return base[0] / ms[1], base[1] / ms[0]
