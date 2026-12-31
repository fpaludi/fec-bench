"""Closed-form error rates, to check simulations and draw reference curves."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

_erfc = np.vectorize(math.erfc, otypes=[float])


def q_function(value: ArrayLike) -> NDArray[np.float64]:
    """Tail probability of the standard normal distribution.

    Args:
        value: Points at which to evaluate it.

    Returns:
        The probability of exceeding each value.
    """
    return 0.5 * _erfc(np.asarray(value, dtype=float) / math.sqrt(2))


def uncoded_ber(es_n0_db: ArrayLike, bits_per_symbol: int) -> NDArray[np.float64]:
    """Exact hard-decision BER of Gray-mapped QPSK or 16-QAM.

    Args:
        es_n0_db: Es/N0 in dB.
        bits_per_symbol: 2 for QPSK or 4 for 16-QAM.

    Returns:
        The bit error rate at each Es/N0.

    Raises:
        ValueError: If the modulation has no closed form here.
    """
    es_n0 = 10 ** (np.asarray(es_n0_db, dtype=float) / 10)
    if bits_per_symbol == 2:
        return q_function(np.sqrt(es_n0))
    if bits_per_symbol == 4:
        arg = np.sqrt(es_n0 / 5)
        return (3 * q_function(arg) + 2 * q_function(3 * arg) - q_function(5 * arg)) / 4
    raise ValueError("closed form available for 2 (QPSK) and 4 (16-QAM) bits per symbol")


def bounded_distance_fer(
    symbol_error_probability: float, codeword_length: int, correctable_errors: int
) -> float:
    """Probability of more symbol errors in a codeword than the code can correct.

    This is the frame error rate of a decoder that corrects exactly the patterns
    of up to `correctable_errors` errors, when symbol errors are independent.

    Args:
        symbol_error_probability: Error rate of a code symbol before decoding.
        codeword_length: Symbols per codeword.
        correctable_errors: Symbol errors that the decoder corrects.

    Returns:
        The frame error rate.
    """
    if symbol_error_probability <= 0:
        return 0.0
    if symbol_error_probability >= 1:
        return 1.0
    log_error = math.log(symbol_error_probability)
    log_correct = math.log1p(-symbol_error_probability)
    total = 0.0
    for errors in range(correctable_errors + 1, codeword_length + 1):
        log_binomial = (
            math.lgamma(codeword_length + 1)
            - math.lgamma(errors + 1)
            - math.lgamma(codeword_length - errors + 1)
        )
        total += math.exp(
            log_binomial + errors * log_error + (codeword_length - errors) * log_correct
        )
    return min(total, 1.0)


def symbol_error_rate(bit_error_rate: float, bits_per_symbol: int) -> float:
    """Error rate of a code symbol made of independent bits.

    Args:
        bit_error_rate: Error rate of each bit.
        bits_per_symbol: Bits per code symbol.

    Returns:
        The probability that at least one bit is wrong.
    """
    if bit_error_rate == 1:
        return 1.0  # log1p(-1) is not finite
    return -math.expm1(bits_per_symbol * math.log1p(-bit_error_rate))
