"""Small-sample statistics for the scorer. Pure Python, no scipy.

With a few dozen falls and minutes of riding, point estimates mislead; every
recall gets a Wilson interval and every false-alarm rate two intervals: an exact
Poisson one (valid at zero events) and a bootstrap over whole videos (frames and
shots within one video are not independent). The bootstrap collapses to [0, 0]
when no video has an event, so it is flagged as degenerate then.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95% Wilson score interval for k successes out of n (the prototype's exact formula)."""
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(c - h, 0.0), 3), round(min(c + h, 1.0), 3)]


def bootstrap_rate_per_hour(
    units: Sequence[tuple[int, float]], n_boot: int = 2000, seed: int = 0
) -> dict:
    """Events per riding hour with a percentile interval that resamples whole units.

    `units` is one (event_count, riding_seconds) pair per video. Returns the
    point rate, the 95% interval, the share of resamples with zero events
    (a direct read of "could this footage have had no false alarm at all"),
    and `degenerate`: True when fewer than two videos have events or there
    are fewer than five videos. Resamples then show at most one video's count
    (at zero events every resample is zero), so the interval says nothing about
    rates the footage never showed. Use the exact Poisson interval then.
    """
    total_k = sum(k for k, _ in units)
    total_s = sum(s for _, s in units)
    with_events = sum(1 for k, _ in units if k > 0)
    if not units or total_s <= 0:
        return {"rate": None, "ci95": None, "zero_share": None, "n_units": len(units),
                "degenerate": True}
    rng = random.Random(seed)
    rates: list[float] = []
    zero = 0
    for _ in range(n_boot):
        k = s = 0.0
        for _ in range(len(units)):
            uk, us = units[rng.randrange(len(units))]
            k += uk
            s += us
        if s <= 0:
            continue
        rates.append(k / (s / 3600.0))
        zero += k == 0
    rates.sort()
    if not rates:
        return {"rate": None, "ci95": None, "zero_share": None, "n_units": len(units),
                "degenerate": True}

    def pct(q: float) -> float:
        i = min(max(int(round(q * (len(rates) - 1))), 0), len(rates) - 1)
        return round(rates[i], 1)

    return {
        "rate": round(total_k / (total_s / 3600.0), 1),
        "ci95": [pct(0.025), pct(0.975)],
        "zero_share": round(zero / len(rates), 3),
        "n_units": len(units),
        "degenerate": with_events < 2 or len(units) < 5,
    }


def _poisson_cdf(k: int, mu: float) -> float:
    """P(X <= k) for X ~ Poisson(mu), summed in log space so large mu cannot overflow."""
    if mu <= 0:
        return 1.0
    log_mu = math.log(mu)
    return min(1.0, sum(math.exp(i * log_mu - mu - math.lgamma(i + 1)) for i in range(k + 1)))


def _solve_mu(target: float, k: int) -> float:
    """The mu with P(X <= k; mu) = target (the CDF falls as mu grows), by bisection."""
    lo, hi = 0.0, max(10.0, 4.0 * (k + 1))
    while _poisson_cdf(k, hi) > target:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _poisson_cdf(k, mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def poisson_rate_ci(k: int, exposure: float, alpha: float = 0.05) -> list[float] | None:
    """Exact (Garwood) 95% interval for a rate of k events over `exposure` units.

    Same interval as the prototype held-out scorer's chi-square form
    [chi2(a/2, 2k)/2, chi2(1-a/2, 2k+2)/2], solved through the Poisson CDF so
    no scipy is needed. Unlike a bootstrap it stays honest at k = 0: the upper
    bound is -ln(0.025) / exposure (about 3.69 events), never zero.
    """
    if exposure <= 0:
        return None
    lo = 0.0 if k == 0 else _solve_mu(1.0 - alpha / 2.0, k - 1)
    hi = _solve_mu(alpha / 2.0, k)
    return [round(lo / exposure, 1), round(hi / exposure, 1)]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b and c discordant pairs (binomial, p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n
    return min(1.0, 2.0 * tail)
