"""Lightweight moving-source reverb, every part taken from the wave simulation.
Per position (stored every 20 cm along the path, interpolated in between):
  below 180 Hz, first 100 ms  : short FIR (stored at 1.2 kHz)
  below 180 Hz, after 100 ms  : resonator bank with poles shared by the whole room; only the
                                mode amplitudes change with position
  180-700 Hz, first 200 ms    : short FIR (stored at 3 kHz)
  (all fitted from the reciprocity FDTD runs of walk.py)
From the geometry at run time:
  above 700 Hz, first 45 ms   : low-order image sources
Shared by all positions:
  above 700 Hz, 45-100 ms     : FIR cut from the response at the original source position
  late (180-700 Hz from 200 ms, above 700 Hz from 100 ms): the noise tail of lite.py
Blind test vs walk.py's full per-position responses -> walk_X.wav / walk_Y.wav, answer3.txt
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # keep linear algebra on one core
import numpy as np
from scipy.io import wavfile
import wave_reverb as W
import walk
import lite as Lt

FS = W.FS
XM = W.XO          # 700 Hz: wave simulation below, image sources above (as in walk.py)
TE, TX = 0.045, 0.007  # image sources until 45 ms (faded out over 38-45 ms)
TH = 0.100         # shared >700 Hz FIR until 100 ms (faded out over 80-100 ms, as in walk.py)
TM = 0.200         # 180-700 Hz FIR until 200 ms (faded out over 180-200 ms)
TF = 0.020         # fade length for TH and TM
DM = 16            # the 180-700 Hz FIR is stored at FS / 16 = 3 kHz
SP = 4             # per-position data every 4th path point (20 cm)


def interp_positions(A, P, step=SP):
    """Keep every `step`-th entry of A (and the last) and interpolate linearly in between,
    i.e. what a player does with data stored every 20 cm."""
    keys = np.arange(0, P, step)
    if keys[-1] != P - 1:
        keys = np.append(keys, P - 1)
    out = np.empty_like(A)
    for j in range(P):
        i = min(np.searchsorted(keys, j, side="right") - 1, len(keys) - 2)
        a, b = keys[i], keys[i + 1]
        w = (j - a) / (b - a)
        out[j] = (1 - w) * A[a] + w * A[b]
    return out, len(keys)


def main():
    dry = W.load_input(W.input_path())
    path = walk.make_path()
    P, n, IC = len(path), walk.N_IR, Lt.IC
    sims = walk.simulate(path)
    full = walk.full_irs(path, sims)
    t = np.arange(n) / FS
    w_ism = np.clip((TE - t) / TX, 0, 1)
    fh = np.clip((TH - t) / TF, 0, 1)
    fm = np.clip((TM - t) / TF, 0, 1)

    # shared parts, from the response at the original source position
    ir_fixed = np.array([W.lr4(low[-1], "lowpass") + g * W.lr4(hi, "highpass") for low, hi, g in sims])
    LPf = np.array([Lt.lr4(h, Lt.XL, "lowpass") for h in ir_fixed])
    HPf = np.array([Lt.lr4(h, Lt.XL, "highpass") for h in ir_fixed])
    s_poles = Lt.fit_poles(np.array([Lt.decimate(x[IC:]) for x in LPf]))
    print("shared modes:", int(np.sum(s_poles.imag >= 0)), "resonators", flush=True)
    p = Lt.fit_tail(HPf)
    noise = Lt.tail_from_params(p, n, 1.0)
    tail = (np.array([Lt.lr4(x, XM, "lowpass") for x in noise]) * np.sqrt(1 - fm ** 2)
            + np.array([Lt.lr4(x, XM, "highpass") for x in noise]) * np.sqrt(1 - fh ** 2))
    tail = Lt.loop_tail(tail, p)
    tail += np.array([Lt.lr4(h, XM, "highpass") for h in ir_fixed]) * (1 - w_ism) * fh

    n_taps, errs = [], []
    lite = np.zeros_like(full)
    for k in range(2):
        low, _, g = sims[k]
        LP = np.array([Lt.lr4(full[k, j], Lt.XL, "lowpass") for j in range(P)])
        dec = np.array([Lt.decimate(x[IC:]) for x in LP])
        amps, n_keys = interp_positions(Lt.fit_amps(dec, s_poles), P)
        LP0, _ = interp_positions(LP[:, :IC], P)
        # 180-700 Hz: the wave-simulation part of walk.py's response
        MID, _ = interp_positions(np.array([Lt.lr4(W.lr4(low[j], "lowpass"), Lt.XL, "highpass") * fm
                                            for j in range(P)]), P)
        modes_all = Lt.synth_modes(amps, s_poles, n - IC)
        for j in range(P):
            h = MID[j].copy()
            h[:IC] += LP0[j]
            h[IC:] += modes_all[j]
            errs.append(np.sum((modes_all[j] - LP[j, IC:]) ** 2) / np.sum(LP[j, IC:] ** 2))
            e = np.zeros(n); he = walk.ism_early(path[j], W.recs[k], TE); e[: len(he)] = he
            n_taps.append(np.count_nonzero(he) // 2)
            h += g * Lt.lr4(e * w_ism, XM, "highpass")
            lite[k, j] = h + tail[k]

    per_pos = IC // Lt.D + int(TM * FS) // DM + len(s_poles)  # two FIRs + mode amplitudes
    pos_mb = n_keys * per_pos * 2 * 4 / 1e6
    tail_mb = Lt.tail_memory(TE) / 1e6  # one convolution from 45 ms: shared FIR + noise tail
    print(f"mode fit error per position (incl. interpolation): median "
          f"{10*np.log10(np.median(errs)):.1f} dB, worst {10*np.log10(np.max(errs)):.1f} dB")
    print(f"image sources per output: ~{int(np.mean(n_taps))}")
    print(f"memory (float32): per-position data {per_pos} numbers x {n_keys} positions x 2 mics "
          f"= {pos_mb:.2f} MB; shared tail {tail_mb:.2f} MB; total {pos_mb + tail_mb:.2f} MB")

    def render(irs):
        w = walk.render_moving(dry, irs)
        return w / np.sqrt(np.mean(w ** 2))
    wf, wl = render(full), render(lite)
    pk = max(np.max(np.abs(wf)), np.max(np.abs(wl)))
    flip = os.urandom(1)[0] % 2 == 1
    X, Y = (wl, wf) if flip else (wf, wl)
    for name, y in (("walk_X.wav", X), ("walk_Y.wav", Y)):
        wavfile.write(os.path.join(W.OUT, name), FS, (y.T / pk * 0.89 * 32767).astype(np.int16))
    with open(os.path.join(W.OUT, "answer3.txt"), "w", encoding="utf-8") as f:
        f.write("walk_X = lite\nwalk_Y = full\n" if flip else "walk_X = full\nwalk_Y = lite\n")
    print("done")


if __name__ == "__main__":
    main()
