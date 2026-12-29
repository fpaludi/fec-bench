import matplotlib

matplotlib.use("Agg")

import math
from pathlib import Path

import numpy as np
import pytest

import fec_bench as fb
from fec_bench import theory


@pytest.mark.parametrize(
    "modulation", [fb.QPSK(), fb.QAM16()], ids=lambda modulation: modulation.name
)
def test_channel_ber_matches_theory(modulation: fb.Modulation) -> None:
    code = fb.HammingCode(3)
    result = fb.sweep(
        code,
        modulation,
        [2.0, 6.0, 9.0],
        snr="esn0",
        max_info_bits=4_000_000,
        min_frame_errors=10**9,
        seed=3,
    )
    for point in result.points:
        expected = float(theory.uncoded_ber(point.es_n0_db, modulation.bits_per_symbol))
        sigma = math.sqrt(expected / point.channel_bits)
        # Two bits per axis are not quite independent, hence the slack.
        assert abs(point.pre_fec_ber - expected) < 6 * sigma


@pytest.mark.parametrize(
    ("code", "eb_n0_db"),
    [
        (fb.BCHCode(63, 3), 5.0),
        (fb.BCHCode(255, 2), 6.0),
        (fb.ReedSolomonCode(255, 239, first_root=0), 6.2),
        (fb.ShortenedCode(fb.ReedSolomonCode(1023, 993, first_root=0), 479), 5.8),
    ],
    ids=lambda value: getattr(value, "name", None),
)
def test_frame_error_rate_matches_theory(code: fb.BlockCode, eb_n0_db: float) -> None:
    """QPSK gives independent bit errors, so bounded-distance decoding has a closed form."""
    result = fb.sweep(code, fb.QPSK(), [eb_n0_db], min_frame_errors=2000, seed=5)
    point = result.points[0]
    ber = float(theory.uncoded_ber(point.es_n0_db, 2))
    symbol_error_rate = theory.symbol_error_rate(ber, code.bits_per_symbol)
    fer = theory.bounded_distance_fer(
        symbol_error_rate, code.codeword_length, code.correctable_errors
    )
    assert point.frame_errors >= 2000
    # Frames whose errors are all in the parity are not counted, but are rare at these rates.
    assert point.fer == pytest.approx(fer, rel=5 / math.sqrt(point.frame_errors))


def test_stopping_rule_and_seed_are_configurable() -> None:
    code, snrs = fb.BCHCode(63, 2), [4.0]
    few = fb.sweep(code, fb.QPSK(), snrs, min_frame_errors=10).points[0]
    many = fb.sweep(code, fb.QPSK(), snrs, min_frame_errors=5000).points[0]
    assert 10 <= few.frame_errors < many.frame_errors
    assert many.frame_errors >= 5000
    again = fb.sweep(code, fb.QPSK(), snrs, min_frame_errors=5000, threads=2).points[0]
    other = fb.sweep(code, fb.QPSK(), snrs, min_frame_errors=5000, seed=1).points[0]
    assert many == again
    assert many != other


def test_points_use_independent_noise() -> None:
    points = fb.sweep(fb.HammingCode(4), fb.QPSK(), [4.0, 4.0], min_frame_errors=1000).points
    assert points[0].channel_bit_errors != points[1].channel_bit_errors


def test_confidence_interval_covers_the_true_value() -> None:
    code = fb.BCHCode(63, 3)
    reference = fb.sweep(code, fb.QPSK(), [4.0], min_frame_errors=200_000, seed=99).points[0]
    hits = 0
    for seed in range(200):
        result = fb.sweep(code, fb.QPSK(), [4.0], min_frame_errors=100, seed=seed)
        low, high = result.points[0].post_fec_ber_ci
        hits += low <= reference.post_fec_ber <= high
    assert 178 <= hits <= 199  # 95% of 200, within about four sigma


def test_csv_round_trip_plot_and_gain(tmp_path: Path) -> None:
    result = fb.sweep(fb.BCHCode(63, 3), fb.QPSK(), np.arange(2, 13, 2.0), max_info_bits=300_000)
    result.to_csv(tmp_path / "out" / "sweep.csv")
    assert fb.SweepResult.from_csv(tmp_path / "out" / "sweep.csv") == result

    clean = result.points[-1]
    assert clean.frame_errors == 0
    assert clean.post_fec_ber_ci[0] == 0 < clean.post_fec_ber_ci[1] < 1e-2
    axes = fb.plot_ber(result, pre_fec=True)
    assert len(axes.get_legend().get_texts()) == 3
    axes.figure.savefig(tmp_path / "ber.png")
    fb.plot_ber(result, metric="fer").figure.savefig(tmp_path / "fer.png")
    all_clean = fb.sweep(fb.BCHCode(63, 3), fb.QPSK(), [13.0], max_info_bits=10_000)
    fb.plot_ber(all_clean).figure.savefig(tmp_path / "clean.png")

    coded_snr = result.snr_at(1e-3)
    assert 2 < coded_snr < 8
    # Uncoded QPSK needs 6.79 dB for 1e-3.
    assert result.net_coding_gain(1e-3) == pytest.approx(6.79 - coded_snr, abs=0.01)
    with pytest.raises(ValueError, match="does not cross"):
        result.snr_at(1e-12)
    with pytest.raises(ValueError, match="demapper must be one of"):
        fb.sweep(fb.HammingCode(3), fb.QPSK(), [1], demapper="soft")
