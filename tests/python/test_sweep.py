import matplotlib

matplotlib.use("Agg")

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
from matplotlib.axes import Axes

import fec_bench as fb
from fec_bench import theory

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize(
    "modulation", [fb.QPSK(), fb.QAM16()], ids=lambda modulation: modulation.name
)
def test_channel_ber_matches_theory(modulation: fb.Modulation) -> None:
    # Act
    result = fb.sweep(
        fb.HammingCode(3),
        modulation,
        [2.0, 6.0, 9.0],
        snr="esn0",
        max_info_bits=4_000_000,
        min_frame_errors=10**9,
        seed=3,
    )

    # Assert
    assert len(result.points) == 3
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
    # Arrange
    es_n0_db = eb_n0_db + 10 * math.log10(2 * code.message_length / code.codeword_length)
    ber = float(theory.uncoded_ber(es_n0_db, 2))
    symbol_error_rate = theory.symbol_error_rate(ber, code.bits_per_symbol)
    fer = theory.bounded_distance_fer(
        symbol_error_rate, code.codeword_length, code.correctable_errors
    )

    # Act
    result = fb.sweep(code, fb.QPSK(), [eb_n0_db], min_frame_errors=2000, seed=5)

    # Assert
    point = result.points[0]
    assert point.frame_errors >= 2000
    # Frames whose errors are all in the parity are not counted, but are rare at these rates.
    assert point.fer == pytest.approx(fer, rel=5 / math.sqrt(point.frame_errors))


def test_every_wrong_frame_of_a_perfect_code_is_undetected() -> None:
    """Every word decodes in a Hamming code, so no wrong frame is ever detected."""
    # Act
    point = fb.sweep(fb.HammingCode(3), fb.QPSK(), [3.0], min_frame_errors=1000).points[0]

    # Assert
    assert point.frame_errors >= 1000
    assert point.undetected_errors == point.frame_errors


def test_undetected_errors_match_theory() -> None:
    # Arrange
    # The extended (8,4) code decodes every word of odd weight, wrongly from three errors on.
    # A word of even weight passes only if its errors are a codeword: 14 of weight 4, one of 8.
    code = fb.ExtendedCode(fb.HammingCode(3))
    ber = float(theory.uncoded_ber(3.0, 2))  # at rate 1/2, QPSK has Es/N0 = Eb/N0
    patterns = {3: 56, 4: 14, 5: 56, 7: 8, 8: 1}
    expected = sum(
        count * ber**weight * (1 - ber) ** (8 - weight) for weight, count in patterns.items()
    )

    # Act
    point = fb.sweep(code, fb.QPSK(), [3.0], min_frame_errors=20_000, seed=2).points[0]

    # Assert
    assert 1000 < point.undetected_errors < point.frame_errors
    assert point.undetected_errors / point.frames == pytest.approx(
        expected, rel=5 / math.sqrt(point.undetected_errors)
    )


def test_stopping_rule_is_configurable() -> None:
    # Arrange
    code = fb.BCHCode(63, 2)

    # Act
    few = fb.sweep(code, fb.QPSK(), [4.0], min_frame_errors=10).points[0]
    many = fb.sweep(code, fb.QPSK(), [4.0], min_frame_errors=5000).points[0]

    # Assert
    assert 10 <= few.frame_errors < many.frame_errors
    assert many.frame_errors >= 5000


def test_the_seed_and_not_the_threads_decides_the_result() -> None:
    # Arrange
    code = fb.BCHCode(63, 2)

    # Act
    point = fb.sweep(code, fb.QPSK(), [4.0], min_frame_errors=5000).points[0]
    again = fb.sweep(code, fb.QPSK(), [4.0], min_frame_errors=5000, threads=2).points[0]
    other = fb.sweep(code, fb.QPSK(), [4.0], min_frame_errors=5000, seed=1).points[0]

    # Assert
    assert point == again
    assert point != other


def test_points_use_independent_noise() -> None:
    # Act
    points = fb.sweep(fb.HammingCode(4), fb.QPSK(), [4.0, 4.0], min_frame_errors=1000).points

    # Assert
    assert points[0].channel_bit_errors != points[1].channel_bit_errors


def test_confidence_interval_covers_the_true_value() -> None:
    # Arrange
    code = fb.BCHCode(63, 3)
    reference = fb.sweep(code, fb.QPSK(), [4.0], min_frame_errors=200_000, seed=99).points[0]

    # Act
    intervals = [
        fb.sweep(code, fb.QPSK(), [4.0], min_frame_errors=100, seed=seed).points[0].post_fec_ber_ci
        for seed in range(200)
    ]

    # Assert
    hits = sum(low <= reference.post_fec_ber <= high for low, high in intervals)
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
    # Arrange
    result = sweep_with_a_clean_point()

    # Act
    axes = fb.plot_ber(result, uncoded=False)

    # Assert
    curve, others = drawn_points(axes)
    assert curve == [[2.0, 2000 / 50_000], [4.0, 150 / 50_000]]
    assert others == []


def test_pre_fec_curve_keeps_every_point() -> None:
    # Arrange
    result = sweep_with_a_clean_point()

    # Act
    axes = fb.plot_ber(result, pre_fec=True, uncoded=False)

    # Assert
    curve, others = drawn_points(axes)
    assert curve == [[2.0, 2000 / 50_000], [4.0, 150 / 50_000]]
    assert others == [[2.0, 0.06], [4.0, 0.025], [6.0, 0.007]]


def test_fer_plot_shows_the_limit_of_points_without_errors() -> None:
    # Arrange
    result = sweep_with_a_clean_point()

    # Act
    axes = fb.plot_ber(result, metric="fer")

    # Assert
    curve, others = drawn_points(axes)
    assert curve == [[2.0, 0.4], [4.0, 0.05]]
    # Wilson limit with no errors in n trials: z^2 / (n + z^2), where z^2 = 3.841459.
    assert others == [[6.0, pytest.approx(3.841459 / 1003.841459, rel=1e-6)]]


def test_fer_interval_reaches_one_when_every_frame_is_wrong() -> None:
    point = sweep_with_a_clean_point().points[0]
    for frames in range(1, 201):
        # Arrange
        all_wrong = dataclasses.replace(point, frames=frames, frame_errors=frames)

        # Act
        low, high = all_wrong.fer_ci

        # Assert
        # Wilson limits with n errors in n trials: n / (n + z^2) and 1, where z^2 = 3.841459.
        assert low == pytest.approx(frames / (frames + 3.841459), rel=1e-6)
        assert high == 1.0


def test_fer_plot_shows_points_where_every_frame_is_wrong() -> None:
    # Arrange
    result = sweep_with_a_clean_point()
    # With 104 frames, the upper Wilson limit rounds to just below 1.
    all_wrong = dataclasses.replace(result.points[0], frames=104, frame_errors=104)
    result = dataclasses.replace(result, points=[all_wrong, result.points[1]])

    # Act
    axes = fb.plot_ber(result, metric="fer")

    # Assert
    curve, others = drawn_points(axes)
    assert curve == [[2.0, 1.0], [4.0, 0.05]]
    assert others == []


def test_symbol_error_rate() -> None:
    # Act and assert
    assert theory.symbol_error_rate(0.0, 8) == 0.0
    assert theory.symbol_error_rate(0.5, 3) == pytest.approx(7 / 8, rel=1e-12)
    assert theory.symbol_error_rate(1.0, 8) == 1.0


@pytest.fixture(scope="module")
def waterfall() -> fb.SweepResult:
    """A sweep from many errors to none."""
    return fb.sweep(fb.BCHCode(63, 3), fb.QPSK(), np.arange(2, 13, 2.0), max_info_bits=300_000)


def test_csv_round_trip(waterfall: fb.SweepResult, tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "out" / "sweep.csv"

    # Act
    waterfall.to_csv(path)
    loaded = fb.SweepResult.from_csv(path)

    # Assert
    assert loaded == waterfall


def test_confidence_interval_of_a_point_without_errors(waterfall: fb.SweepResult) -> None:
    # Arrange
    clean = waterfall.points[-1]
    assert clean.frame_errors == 0

    # Act
    low, high = clean.post_fec_ber_ci

    # Assert
    assert low == 0 < high < 1e-2


def test_legend_names_every_curve(waterfall: fb.SweepResult) -> None:
    # Act
    axes = fb.plot_ber(waterfall, pre_fec=True)

    # Assert
    assert sorted(text.get_text() for text in axes.get_legend().get_texts()) == [
        "BCH(63,45,t=3), QPSK",
        "BCH(63,45,t=3), QPSK, pre-FEC",
        "Uncoded QPSK, theory",
    ]


@pytest.mark.parametrize("options", [{"pre_fec": True}, {"metric": "fer"}], ids=["ber", "fer"])
def test_plots_can_be_saved(
    waterfall: fb.SweepResult, options: dict[str, object], tmp_path: Path
) -> None:
    # Arrange
    path = tmp_path / "plot.png"

    # Act
    fb.plot_ber(waterfall, **options).figure.savefig(path)

    # Assert
    assert path.read_bytes().startswith(PNG_SIGNATURE)


def test_a_plot_without_any_error_can_be_saved(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "clean.png"
    all_clean = fb.sweep(fb.BCHCode(63, 3), fb.QPSK(), [13.0], max_info_bits=10_000)

    # Act
    fb.plot_ber(all_clean).figure.savefig(path)

    # Assert
    assert path.read_bytes().startswith(PNG_SIGNATURE)


def test_net_coding_gain(waterfall: fb.SweepResult) -> None:
    # Act
    coded_snr = waterfall.snr_at(1e-3)
    gain = waterfall.net_coding_gain(1e-3)

    # Assert
    assert 2 < coded_snr < 8
    # Uncoded QPSK needs 6.79 dB for 1e-3.
    assert gain == pytest.approx(6.79 - coded_snr, abs=0.01)


def test_rejects_a_ber_that_the_curve_does_not_cross(waterfall: fb.SweepResult) -> None:
    # Act and assert
    with pytest.raises(ValueError, match="does not cross"):
        waterfall.snr_at(1e-12)


def test_rejects_an_unknown_demapper() -> None:
    # Act and assert
    with pytest.raises(ValueError, match="demapper must be one of"):
        fb.sweep(fb.HammingCode(3), fb.QPSK(), [1], demapper="soft")
