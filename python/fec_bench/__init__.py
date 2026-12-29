"""Forward error correction codes in C++, with BER vs SNR benchmarking."""

from ._core import (
    QAM16,
    QPSK,
    AwgnChannel,
    BCHCode,
    BlockCode,
    CyclicCode,
    DecodeResult,
    Demapper,
    ExtendedCode,
    GaloisField,
    GFElement,
    GFMatrix,
    GFPoly,
    HammingCode,
    LinearBlockCode,
    LlrMethod,
    Modulation,
    ReedSolomonCode,
    ShortenedCode,
    SimulationResult,
    SquareQam,
    bits_to_symbols,
    ebn0_to_esn0_db,
    esn0_to_ebn0_db,
    simulate,
    symbols_to_bits,
)
from .plotting import plot_ber
from .sweep import SweepPoint, SweepResult, sweep

__all__ = [
    "QAM16", "QPSK", "AwgnChannel", "BCHCode", "BlockCode", "CyclicCode", "DecodeResult",
    "Demapper", "ExtendedCode", "GFElement", "GFMatrix", "GFPoly", "GaloisField", "HammingCode",
    "LinearBlockCode", "LlrMethod", "Modulation", "ReedSolomonCode", "ShortenedCode",
    "SimulationResult", "SquareQam", "SweepPoint", "SweepResult", "bits_to_symbols",
    "ebn0_to_esn0_db", "esn0_to_ebn0_db", "plot_ber", "simulate", "sweep", "symbols_to_bits",
]
