"""SNR sweeps: one Monte Carlo run per point, with confidence intervals."""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields
from itertools import pairwise
from pathlib import Path
from typing import Literal

import numpy as np

from . import _core
from .theory import uncoded_ber

Interval = tuple[float, float]

_DEMAPPERS = {
    "hard": _core.Demapper.HARD,
    "llr": _core.Demapper.LLR_EXACT,
    "llr-maxlog": _core.Demapper.LLR_MAX_LOG,
}
_Z95 = 1.959963984540054


def _wilson(errors: int, trials: int) -> Interval:
    """95% Wilson score interval of a proportion.

    Args:
        errors: Number of errors.
        trials: Number of trials.

    Returns:
        The lower and upper limits.
    """
    if trials == 0:
        return 0.0, 1.0
    rate, z_sq = errors / trials, _Z95**2
    center = (rate + z_sq / (2 * trials)) / (1 + z_sq / trials)
    spread = math.sqrt(rate * (1 - rate) / trials + z_sq / (4 * trials**2))
    half = _Z95 / (1 + z_sq / trials) * spread
    # The limits at 0 and 1 are exact, but rounding can put them on the wrong side of the rate.
    low = 0.0 if errors == 0 else max(center - half, 0.0)
    high = 1.0 if errors == trials else min(center + half, 1.0)
    return low, high


@dataclass(frozen=True)
class SweepPoint:
    """Error counts at one SNR, and the rates derived from them.

    Attributes:
        eb_n0_db: Eb/N0 per information bit, in dB.
        es_n0_db: Es/N0 per modulation symbol, in dB.
        frames: Codewords sent.
        frame_errors: Frames with a wrong message.
        undetected_errors: Wrong frames that the decoder reported as good.
        info_bits: Message bits sent.
        info_bit_errors: Wrong message bits after decoding.
        info_bit_errors_sq: Sum over the frames of their message bit errors squared.
        channel_bits: Codeword bits sent.
        channel_bit_errors: Wrong codeword bits before decoding.
    """

    eb_n0_db: float
    es_n0_db: float
    frames: int
    frame_errors: int
    undetected_errors: int
    info_bits: int
    info_bit_errors: int
    info_bit_errors_sq: int
    channel_bits: int
    channel_bit_errors: int

    @property
    def pre_fec_ber(self) -> float:
        """Channel BER, before decoding."""
        return self.channel_bit_errors / self.channel_bits

    @property
    def post_fec_ber(self) -> float:
        """BER of the information bits after decoding."""
        return self.info_bit_errors / self.info_bits

    @property
    def fer(self) -> float:
        """Frame error rate."""
        return self.frame_errors / self.frames

    @property
    def fer_ci(self) -> Interval:
        """95% interval of the FER."""
        return _wilson(self.frame_errors, self.frames)

    @property
    def post_fec_ber_ci(self) -> Interval:
        """95% interval of the post-FEC BER.

        Bit errors after decoding come in bursts, one per failed frame, so the
        spread is estimated between frames. Treating bits as independent would
        give intervals that are too narrow. With no errors, the upper limit is
        that of the FER, which bounds the BER.
        """
        if self.frame_errors == 0:
            return 0.0, self.fer_ci[1]
        mean = self.info_bit_errors / self.frames
        variance = max(self.info_bit_errors_sq / self.frames - mean**2, 0.0)
        half = _Z95 * math.sqrt(variance / self.frames)
        bits_per_frame = self.info_bits / self.frames
        return max(mean - half, 0.0) / bits_per_frame, (mean + half) / bits_per_frame


@dataclass
class SweepResult:
    """The points of a sweep, and what produced them.

    Attributes:
        code: Name of the code.
        modulation: Name of the modulation.
        codeword_length: Code symbols per codeword.
        message_length: Code symbols per message.
        bits_per_modulation_symbol: Bits per modulation symbol.
        demapper: Demapper used, as given to `sweep`.
        min_frame_errors: Frame errors after which a point stops.
        max_info_bits: Message bits after which a point stops.
        seed: Seed of the sweep.
        points: One entry per SNR.
    """

    code: str
    modulation: str
    codeword_length: int
    message_length: int
    bits_per_modulation_symbol: int
    demapper: str
    min_frame_errors: int
    max_info_bits: int
    seed: int
    points: list[SweepPoint] = field(default_factory=list)

    @property
    def label(self) -> str:
        """Name used in plots and messages."""
        return f"{self.code}, {self.modulation}"

    def snr_at(self, ber: float) -> float:
        """Find the Eb/N0 where the post-FEC BER crosses a target.

        Interpolates log10(BER) linearly between points and never extrapolates.

        Args:
            ber: Target BER, between 0 and 1.

        Returns:
            The Eb/N0 in dB.

        Raises:
            ValueError: If the target is out of range or the sweep does not cross it.
        """
        if not 0 < ber < 1:
            raise ValueError("ber must be between 0 and 1")
        measured = sorted(
            (point.eb_n0_db, point.post_fec_ber) for point in self.points if point.info_bit_errors
        )
        for (low_snr, high_ber), (high_snr, low_ber) in pairwise(measured):
            if high_ber >= ber >= low_ber and high_ber > low_ber:
                fraction = math.log(high_ber / ber) / math.log(high_ber / low_ber)
                return low_snr + fraction * (high_snr - low_snr)
        raise ValueError(f"the sweep does not cross a BER of {ber:g}")

    def net_coding_gain(self, ber: float) -> float:
        """Compute the Eb/N0 saved against the uncoded modulation.

        Args:
            ber: Target BER, between 0 and 1.

        Returns:
            The gain in dB. The rate loss of the code is already discounted.

        Raises:
            ValueError: If `snr_at` fails, or the modulation is not QPSK or 16-QAM.
        """
        coded = self.snr_at(ber)
        bits = self.bits_per_modulation_symbol
        low, high = -20.0, 40.0
        for _ in range(100):  # the uncoded curve is decreasing: bisect
            middle = (low + high) / 2
            above = uncoded_ber(middle + 10 * math.log10(bits), bits) > ber
            low, high = (middle, high) if above else (low, middle)
        return low - coded

    def to_csv(self, path: str | Path) -> None:
        """Write one row per point.

        The derived rates are written too, for other tools.

        Args:
            path: File to write. Missing folders are created.

        Raises:
            ValueError: If the sweep has no points.
        """
        setup = {
            item.name: getattr(self, item.name) for item in fields(self) if item.name != "points"
        }
        rows = [
            {
                **setup,
                **asdict(point),
                "pre_fec_ber": point.pre_fec_ber,
                "post_fec_ber": point.post_fec_ber,
                "post_fec_ber_low": point.post_fec_ber_ci[0],
                "post_fec_ber_high": point.post_fec_ber_ci[1],
                "fer": point.fer,
            }
            for point in self.points
        ]
        if not rows:
            raise ValueError("the sweep has no points")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    @classmethod
    def from_csv(cls, path: str | Path) -> SweepResult:
        """Read a file written by `to_csv`.

        Args:
            path: File to read.

        Returns:
            The sweep, equal to the one that was written.

        Raises:
            ValueError: If the file has no points.
        """
        with Path(path).open(newline="") as file:
            rows = list(csv.DictReader(file))
        if not rows:
            raise ValueError(f"{path} has no points")
        text = {"code", "modulation", "demapper"}
        names = [item.name for item in fields(cls) if item.name != "points"]
        setup = {name: rows[0][name] if name in text else int(rows[0][name]) for name in names}
        types = {
            item.name: float if item.name.endswith("_db") else int for item in fields(SweepPoint)
        }
        points = [
            SweepPoint(**{name: convert(row[name]) for name, convert in types.items()})
            for row in rows
        ]
        return cls(**setup, points=points)


def sweep(
    code: _core.BlockCode,
    modulation: _core.Modulation,
    snr_db: Iterable[float],
    *,
    snr: Literal["ebn0", "esn0"] = "ebn0",
    min_frame_errors: int = 100,
    max_info_bits: int = 100_000_000,
    seed: int = 0,
    threads: int = 0,
    demapper: Literal["hard", "llr", "llr-maxlog"] = "hard",
    verbose: bool = False,
) -> SweepResult:
    """Measure pre- and post-FEC error rates over a range of SNRs.

    Each point runs until `min_frame_errors` frames are wrong or `max_info_bits`
    information bits were sent, whichever comes first.

    Every point has its own noise, derived from `seed` and its index. The same
    arguments give the same counts, whatever the number of threads.

    Args:
        code: Code to test.
        modulation: Modulation to use.
        snr_db: SNR of each point, in dB.
        snr: Meaning of `snr_db`: Eb/N0 per information bit, or Es/N0.
        min_frame_errors: Frame errors after which a point stops.
        max_info_bits: Information bits after which a point stops.
        seed: Seed of the messages and the noise.
        threads: Number of threads. Zero uses every hardware thread.
        demapper: What the decoder receives: hard decisions, exact LLRs or max-log LLRs.
        verbose: Whether to print each point when it is done.

    Returns:
        The error counts of every point.

    Raises:
        ValueError: If an option is not valid.
    """
    if snr not in ("ebn0", "esn0"):
        raise ValueError("snr must be 'ebn0' or 'esn0'")
    if demapper not in _DEMAPPERS:
        raise ValueError(f"demapper must be one of {', '.join(_DEMAPPERS)}")
    result = SweepResult(
        code=code.name,
        modulation=modulation.name,
        codeword_length=code.codeword_length,
        message_length=code.message_length,
        bits_per_modulation_symbol=modulation.bits_per_symbol,
        demapper=demapper,
        min_frame_errors=int(min_frame_errors),
        max_info_bits=int(max_info_bits),
        seed=int(seed),
    )
    link = (code.rate, modulation.bits_per_symbol)
    for index, snr_value in enumerate(snr_db):
        value = float(snr_value)
        es_n0_db = value if snr == "esn0" else _core.ebn0_to_esn0_db(value, *link)
        eb_n0_db = value if snr == "ebn0" else _core.esn0_to_ebn0_db(value, *link)
        sequence = np.random.SeedSequence([result.seed, index])
        point_seed = int(sequence.generate_state(1, np.uint64)[0])
        counts = _core.simulate(
            code,
            modulation,
            es_n0_db,
            min_frame_errors=result.min_frame_errors,
            max_info_bits=result.max_info_bits,
            seed=point_seed,
            threads=threads,
            demapper=_DEMAPPERS[demapper],
        )
        names = [item.name for item in fields(SweepPoint) if not item.name.endswith("_db")]
        point = SweepPoint(eb_n0_db, es_n0_db, **{name: getattr(counts, name) for name in names})
        result.points.append(point)
        if verbose:
            print(  # noqa: T201 - what `verbose` asks for
                f"{result.label}  Eb/N0 {eb_n0_db:6.2f} dB  pre-FEC {point.pre_fec_ber:.2e}  "
                f"post-FEC {point.post_fec_ber:.2e}  "
                f"frame errors {point.frame_errors}/{point.frames}",
                flush=True,
            )
    return result
