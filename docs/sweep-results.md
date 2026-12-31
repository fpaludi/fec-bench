# Sweep results

[Back to the README](../README.md) · Previous: [BER sweeps](ber-sweeps.md)

Four hard-decision codes over QPSK and 16-QAM, simulated with this library. All of them have almost the same rate, so they differ mainly in how they use their parity.

![Post-FEC BER against Eb/N0 of the four codes, over QPSK on the left and 16-QAM on the right](sweeps/ber.png)

## At a BER of 1e-5

| Code | Rate | Corrects | QPSK: Eb/N0 | QPSK: gain | 16-QAM: Eb/N0 | 16-QAM: gain |
|---|---|---|---|---|---|---|
| Uncoded, theory | 1 | - | 9.59 dB | - | 13.43 dB | - |
| Hamming(127,120) | 0.945 | 1 bit | 8.11 dB | 1.48 dB | 11.94 dB | 1.49 dB |
| BCH(255,239) | 0.937 | 2 bits | 7.42 dB | 2.16 dB | 11.17 dB | 2.26 dB |
| RS(255,239), G.709 | 0.937 | 8 symbols of 8 bits | 6.80 dB | 2.79 dB | 10.54 dB | 2.89 dB |
| RS(544,514), KP4 | 0.945 | 15 symbols of 10 bits | 6.79 dB | 2.80 dB | 10.49 dB | 2.94 dB |

The gain is the [net coding gain](ber-sweeps.md#coding-gain), with the rate loss discounted.

## What they show

- **Longer codes fall faster.** The two Reed-Solomon codes have the steepest curves. Their gain over the others grows as the target BER gets lower.
- **At low SNR, coding does not help.** Below about 5 dB for QPSK and 9 dB for 16-QAM, the codes are close to the uncoded link or worse: many frames have more errors than they can correct, and the parity still costs energy.
- **The two Reed-Solomon codes are level at 1e-5**, but KP4 has the steeper curve: it is behind at 1e-3 and catches up here.
- **Failures are not always visible.** The decoder reported as good every wrong frame of the Hamming code, about half of those of the BCH code, and none of those of the Reed-Solomon codes.

## How far to trust them

Each point stops at 200 wrong frames or 100 million information bits. The second limit comes first below a BER of about 1e-5 for the Reed-Solomon codes and 5e-6 for the others, and the lowest points rest on a handful of errors: see their wide whiskers, and do not read the small bumps in the tails as an error floor. The channel is ideal Gaussian noise, without interference, phase noise or bursts.

## Reproduce or replace them

This command writes the plot and the CSV files in [`sweeps`](sweeps), and prints the gains. It takes about half a minute with 16 threads.

```bash
uv run examples/ber_sweep.py --min-frame-errors 200 --seed 1 --out docs/sweeps
```

To show other results, edit the codes and the SNR ranges in [`examples/ber_sweep.py`](../examples/ber_sweep.py), run it again, and update the table above.
