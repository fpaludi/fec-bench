"""Compare hard-decision codes over QPSK and 16-QAM.

uv run examples/ber_sweep.py --min-frame-errors 200 --seed 1
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import fec_bench as fb

parser = argparse.ArgumentParser()
parser.add_argument("--min-frame-errors", type=int, default=100)
parser.add_argument("--max-info-bits", type=int, default=100_000_000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", type=Path, default=Path("results"))
args = parser.parse_args()

codes = [
    fb.HammingCode(7),
    fb.BCHCode(255, correctable_errors=2),
    # ITU-T G.709: 8-bit symbols, x^8+x^4+x^3+x^2+1, first root alpha^0
    fb.ReedSolomonCode(255, 239, field=fb.GaloisField(8, 0x11D), first_root=0),
    # IEEE 802.3 "KP4" RS(544,514): 10-bit symbols, x^10+x^3+1, first root alpha^0
    fb.ShortenedCode(
        fb.ReedSolomonCode(1023, 993, field=fb.GaloisField(10, 0x409), first_root=0), 479
    ),
]
ranges = {"QPSK": np.arange(4, 9.1, 0.25), "QAM16": np.arange(8, 13.1, 0.25)}

args.out.mkdir(parents=True, exist_ok=True)
figure, panels = plt.subplots(1, 2, figsize=(14, 6), sharey=True, layout="constrained")
for axes, modulation in zip(panels, [fb.QPSK(), fb.QAM16()], strict=True):
    results = []
    for code in codes:
        result = fb.sweep(
            code,
            modulation,
            ranges[modulation.name],
            seed=args.seed,
            min_frame_errors=args.min_frame_errors,
            max_info_bits=args.max_info_bits,
            verbose=True,
        )
        # The full name, as different codes can share the same lengths.
        name = re.sub(r"\W+", "_", f"{modulation.name} {code.name}").strip("_")
        result.to_csv(args.out / f"{name}.csv")
        try:
            print(f"  net coding gain at BER 1e-5: {result.net_coding_gain(1e-5):.2f} dB")
        except ValueError as reason:  # use more bits or finer SNR steps
            print(f"  no coding gain: {reason}")
        results.append(result)
    fb.plot_ber(results, axes=axes, title=modulation.name)
panels[1].set_ylabel("")  # shared with the left plot
figure.savefig(args.out / "ber.png", dpi=130)
print(f"wrote {args.out / 'ber.png'}")
