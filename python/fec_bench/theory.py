"""Closed-form error rates, to check simulations and draw reference curves."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

_erfc = np.vectorize(math.erfc, otypes=[float])


def q_function(x: ArrayLike) -> NDArray[np.float64]:
    """Tail probability of the standard normal distribution."""
    return 0.5 * _erfc(np.asarray(x, dtype=float) / math.sqrt(2))


def uncoded_ber(es_n0_db: ArrayLike, bits_per_symbol: int) -> NDArray[np.float64]:
    """Exact hard-decision BER of Gray-mapped QPSK (2 bits) or 16-QAM (4 bits)."""
    es_n0 = 10 ** (np.asarray(es_n0_db, dtype=float) / 10)
    if bits_per_symbol == 2:
        return q_function(np.sqrt(es_n0))
    if bits_per_symbol == 4:
        arg = np.sqrt(es_n0 / 5)
        return (3 * q_function(arg) + 2 * q_function(3 * arg) - q_function(5 * arg)) / 4
    raise ValueError("closed form available for 2 (QPSK) and 4 (16-QAM) bits per symbol")


def bounded_distance_fer(p: float, n: int, t: int) -> float:
    """Probability of more than t errors in n symbols with symbol error rate p.

    This is the frame error rate of a decoder that corrects exactly the patterns
    of up to t errors, when symbol errors are independent.
    """
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    log_p, log_q = math.log(p), math.log1p(-p)
    total = 0.0
    for errors in range(t + 1, n + 1):
        log_binomial = math.lgamma(n + 1) - math.lgamma(errors + 1) - math.lgamma(n - errors + 1)
        total += math.exp(log_binomial + errors * log_p + (n - errors) * log_q)
    return min(total, 1.0)


def symbol_error_rate(bit_error_rate: float, bits_per_symbol: int) -> float:
    """Error rate of a code symbol made of independent bits."""
    return -math.expm1(bits_per_symbol * math.log1p(-bit_error_rate))
