import matplotlib

matplotlib.use("Agg")

import math
from pathlib import Path

import numpy as np
import pytest
from matplotlib.axes import Axes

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


def test_undetected_errors_match_theory() -> None:
    # A Hamming code is perfect: every word decodes, so no wrong frame is ever detected.
    perfect = fb.sweep(fb.HammingCode(3), fb.QPSK(), [3.0], min_frame_errors=1000).points[0]
    assert perfect.frame_errors >= 1000
    assert perfect.undetected_errors == perfect.frame_errors

    # The extended (8,4) code decodes every word of odd weight, wrongly from three errors on.
    # A word of even weight passes only if its errors are a codeword: 14 of weight 4, one of 8.
    code = fb.ExtendedCode(fb.HammingCode(3))
    point = fb.sweep(code, fb.QPSK(), [3.0], min_frame_errors=20_000, seed=2).points[0]
    ber = float(theory.uncoded_ber(point.es_n0_db, 2))
    patterns = {3: 56, 4: 14, 5: 56, 7: 8, 8: 1}
    expected = sum(
        count * ber**weight * (1 - ber) ** (8 - weight) for weight, count in patterns.items()
    )
    assert 1000 < point.undetected_errors < point.frame_errors
    assert point.undetected_errors / point.frames == pytest.approx(
        expected, rel=5 / math.sqrt(point.undetected_errors)
    )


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


def sweep_with_a_clean_point() -> fb.SweepResult:
    """Two points with errors and one without, written by hand."""
    counts = [(2.0, 400, 2000, 6000), (4.0, 50, 150, 2500), (6.0, 0, 0, 700)]
    points = [
        fb.SweepPoint(
            eb_n0_db=snr,
            es_n0_db=snr,
            frames=1000,
            frame_errors=frame_errors,
            undetected_errors=0,
            info_bits=50_000,
            info_bit_errors=bit_errors,
            info_bit_errors_sq=bit_errors * 5,
            channel_bits=100_000,
            channel_bit_errors=channel_errors,
        )
        for snr, frame_errors, bit_errors, channel_errors in counts
    ]
    return fb.SweepResult(
        code="Code",
        modulation="QPSK",
        codeword_length=100,
        message_length=50,
        bits_per_modulation_symbol=2,
        demapper="hard",
        min_frame_errors=50,
        max_info_bits=50_000,
        seed=0,
        points=points,
    )


def drawn_points(axes: Axes) -> tuple[list[list[float]], list[list[float]]]:
    """The (x, y) points of the curve with whiskers, and those of every other line."""
    (curve,) = axes.containers
    data_line, caps, _ = curve.lines
    others = [line for line in axes.lines if line is not data_line and line not in caps]
    return (
        data_line.get_xydata().tolist(),
        [point for line in others for point in line.get_xydata().tolist()],
    )


def test_ber_plot_leaves_out_points_without_errors() -> None:
    axes = fb.plot_ber(sweep_with_a_clean_point(), uncoded=False)
    curve, others = drawn_points(axes)
    assert curve == [[2.0, 2000 / 50_000], [4.0, 150 / 50_000]]
    assert others == []


def test_pre_fec_curve_keeps_every_point() -> None:
    axes = fb.plot_ber(sweep_with_a_clean_point(), pre_fec=True, uncoded=False)
    curve, others = drawn_points(axes)
    assert curve == [[2.0, 2000 / 50_000], [4.0, 150 / 50_000]]
    assert others == [[2.0, 0.06], [4.0, 0.025], [6.0, 0.007]]


def test_fer_plot_shows_the_limit_of_points_without_errors() -> None:
    curve, others = drawn_points(fb.plot_ber(sweep_with_a_clean_point(), metric="fer"))
    assert curve == [[2.0, 0.4], [4.0, 0.05]]
    # Wilson limit with no errors in n trials: z^2 / (n + z^2), where z^2 = 3.841459.
    assert others == [[6.0, pytest.approx(3.841459 / 1003.841459, rel=1e-6)]]


def test_csv_round_trip_plot_and_gain(tmp_path: Path) -> None:
    result = fb.sweep(fb.BCHCode(63, 3), fb.QPSK(), np.arange(2, 13, 2.0), max_info_bits=300_000)
    result.to_csv(tmp_path / "out" / "sweep.csv")
    assert fb.SweepResult.from_csv(tmp_path / "out" / "sweep.csv") == result

    clean = result.points[-1]
    assert clean.frame_errors == 0
    assert clean.post_fec_ber_ci[0] == 0 < clean.post_fec_ber_ci[1] < 1e-2
    axes = fb.plot_ber(result, pre_fec=True)
    assert sorted(text.get_text() for text in axes.get_legend().get_texts()) == [
        "BCH(63,45,t=3), QPSK",
        "BCH(63,45,t=3), QPSK, pre-FEC",
        "Uncoded QPSK, theory",
    ]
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
