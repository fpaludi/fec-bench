# BER sweeps

[Back to the README](../README.md) · Previous: [Polynomials and matrices](polynomials-and-matrices.md) · Next: [Sweep results](sweep-results.md)

A sweep answers the practical question about a code: how many errors are left after decoding, for a given amount of noise? It simulates the whole link at several signal-to-noise ratios (SNR) and counts errors:

```
random message -> encode -> modulate -> add noise -> demodulate -> decode -> compare
```

- [Run a sweep](#run-a-sweep)
- [Choose the SNR](#choose-the-snr)
- [Choose when to stop](#choose-when-to-stop)
- [Coding gain](#coding-gain)
- [Save and load](#save-and-load)
- [Plot](#plot)
- [Read the results](#read-the-results)
- [Run the link by hand](#run-the-link-by-hand)

## Run a sweep

Give it a code, a modulation and a list of SNRs:

```python
import numpy as np
import fec_bench as fb

bch = fb.BCHCode(255, correctable_errors=2)
sweep = fb.sweep(bch, fb.QPSK(), np.arange(3, 9, 0.5), min_frame_errors=200, seed=1)

for point in sweep.points[::2]:
    print(
        f"{point.eb_n0_db:.1f} dB",
        f"pre-FEC {point.pre_fec_ber:.1e}",
        f"post-FEC {point.post_fec_ber:.1e}",
        f"frame errors {point.frame_errors}/{point.frames}",
        sep="   ",
    )
```

```text
3.0 dB   pre-FEC 2.7e-02   post-FEC 3.0e-02   frame errors 251/256
4.0 dB   pre-FEC 1.5e-02   post-FEC 1.7e-02   frame errors 243/320
5.0 dB   pre-FEC 7.8e-03   post-FEC 6.1e-03   frame errors 217/640
6.0 dB   pre-FEC 3.2e-03   post-FEC 8.2e-04   frame errors 206/4224
7.0 dB   pre-FEC 1.1e-03   post-FEC 4.4e-05   frame errors 200/71488
8.0 dB   pre-FEC 2.9e-04   post-FEC 1.1e-06   frame errors 28/418432
```

- **Pre-FEC BER** is the bit error rate of the channel, before decoding.
- **Post-FEC BER** is the bit error rate of the message after decoding.
- **FER**, in `point.fer`, is the fraction of frames with a wrong message.

At low SNR there are too many errors and the code does not help. Once it can correct most frames, the post-FEC BER falls much faster than the pre-FEC BER.

The modulations are `fb.QPSK()`, `fb.QAM16()` and `fb.SquareQam(bits_per_axis)` for larger ones. With `verbose=True`, each point is printed when it finishes. A sweep uses every hardware thread unless you set `threads`.

## Choose the SNR

By default the values are Eb/N0 in dB, the energy per *information* bit over the noise density. Parity bits cost energy too, and Eb/N0 charges that cost to the code, so codes of different rates can be compared fairly.

Pass `snr="esn0"` to give Es/N0 instead, the energy per modulation symbol. Every point holds both, and there are functions to convert:

```python
print("Eb/N0 to Es/N0:", round(fb.ebn0_to_esn0_db(6.0, bch.rate, bits_per_symbol=2), 2))
print("Es/N0 to Eb/N0:", round(fb.esn0_to_ebn0_db(8.73, bch.rate, bits_per_symbol=2), 2))
```

```text
Eb/N0 to Es/N0: 8.73
Es/N0 to Eb/N0: 6.0
```

## Choose when to stop

A point stops at `min_frame_errors` wrong frames or at `max_info_bits` sent bits, whichever comes first.

- `min_frame_errors` sets the precision. The relative error is roughly 1/√(frame errors): about 10% with the default of 100, and 7% with 200.
- `max_info_bits`, 100 million by default, limits the time at high SNR, where errors are rare. Raise it to reach lower BERs.

The same arguments and `seed` always give the same counts, whatever the number of threads.

## Coding gain

The net coding gain is how much less Eb/N0 the coded link needs than the uncoded one for the same BER. The rate loss is already discounted.

```python
print(f"Eb/N0 for a BER of 1e-5: {sweep.snr_at(1e-5):.2f} dB")
print(f"net coding gain: {sweep.net_coding_gain(1e-5):.2f} dB")
```

```text
Eb/N0 for a BER of 1e-5: 7.43 dB
net coding gain: 2.15 dB
```

Both interpolate between the points and never extrapolate, so the sweep must cross the target BER. If it does not, they raise a `ValueError`. Smaller SNR steps give a more precise value. `net_coding_gain` needs QPSK or 16-QAM, which have a closed form for the uncoded BER.

## Save and load

The CSV has one row per point, with the setup, the raw counts and the rates. Missing folders are created.

```python
sweep.to_csv("results/bch.csv")
print("same after loading:", fb.SweepResult.from_csv("results/bch.csv") == sweep)
```

```text
same after loading: True
```

## Plot

```python
axes = fb.plot_ber(sweep, pre_fec=True, title="BCH(255,239) over QPSK")
axes.figure.savefig("results/bch.png")
```

![Post-FEC BER of BCH(255,239) over QPSK, with the pre-FEC BER and the uncoded theory curve](sweeps/bch.png)

The thin dotted line is the pre-FEC BER. It sits above the uncoded curve because parity takes a share of the energy. The distance between the solid and the dashed lines at a given BER is the net coding gain.

- Pass a list of up to eight sweeps to compare them: `fb.plot_ber([first, second])`.
- `metric="fer"` plots the frame error rate.
- `axes=` draws on your own Matplotlib axes.

## Read the results

- Whiskers are 95% intervals. For the post-FEC BER they are computed between frames, as errors come in bursts after decoding. They are also in `point.post_fec_ber_ci` and `point.fer_ci`.
- Points without errors are not drawn in BER plots, but they stay in the CSV. FER plots show them as a hollow triangle at their 95% upper limit: a bound, not a measurement.
- `undetected_errors` counts wrong frames that the decoder reported as good, see [What happens beyond t errors](codes.md#what-happens-beyond-t-errors).
- The present codes decode hard decisions, so `demapper="llr"` gives the same BER as `"hard"`.

## Run the link by hand

`sweep` does all of this in C++. Use the separate pieces to inspect a step or to replace one with your own.

```python
rng = np.random.default_rng(4)
code, qam = fb.ReedSolomonCode(15, 11), fb.QAM16()

messages = rng.integers(0, 16, (200, code.message_length))
bits = fb.symbols_to_bits(code.encode(messages), code.bits_per_symbol)

channel = fb.AwgnChannel(es_n0_db=16.0, seed=1)
received = channel.transmit(qam.modulate(bits.ravel()))
decided = qam.demodulate_hard(received).reshape(bits.shape)

result = code.decode(fb.bits_to_symbols(decided, code.bits_per_symbol))
print("wrong bits before decoding:", np.sum(decided != bits), "of", bits.size)
print("wrong frames after decoding:", np.sum(np.any(result.message != messages, axis=1)), "of 200")
```

```text
wrong bits before decoding: 23 of 12000
wrong frames after decoding: 0 of 200
```

For soft values, `qam.demodulate_llr(received, channel.noise_variance)` gives one LLR per bit: positive means 0, and the magnitude is the confidence. `code.decode_llr` takes them.
