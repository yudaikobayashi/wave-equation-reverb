"""Blind A/B: wave-equation IR vs classic Schroeder (comb + allpass) tuned to match it."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # keep linear algebra on one core
import numpy as np
from scipy import signal
from scipy.io import wavfile
import wave_reverb as W

FS = W.FS
dry = W.load_input(W.input_path())
ir = np.load(os.path.join(W.OUT, "ir.npy"))
n = ir.shape[1]

def band_rt(h, lo, hi):
    sos = signal.butter(4, [lo, hi], "bandpass", fs=FS, output="sos")
    b = signal.sosfiltfilt(sos, h)
    e = np.cumsum(b[::-1] ** 2)[::-1]; e = 10 * np.log10(e / e[0] + 1e-30)
    i5, i25 = np.argmax(e < -5), np.argmax(e < -25)
    if i25 <= i5:  # never decayed 25 dB inside the IR
        raise ValueError(f"band {lo}-{hi} Hz: decay too short to measure")
    return 3 * (i25 - i5) / FS

def schroeder(rt, damp, spread):
    combs = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617]
    aps = [556, 441, 341, 225]
    x = np.zeros(n); x[0] = 1.0
    y = np.zeros(n)
    for d0 in combs:
        d = int((d0 + spread) * FS / 44100)
        fb = 10 ** (-3 * d / (rt * FS))
        # Freeverb comb: out[n]=buf[n-d]; lp=(1-damp)*out+damp*lp; buf[n]=x[n]+fb*lp
        buf = np.zeros(n + d)
        zi = np.zeros(1)
        for s in range(0, n, d):
            e = min(s + d, n)
            o = buf[s:e]
            lp, zi = signal.lfilter([1 - damp], [1, -damp], o, zi=zi)
            buf[s + d:e + d] = x[s:e] + fb * lp
            y[s:e] += o
    for d0 in aps:
        d = int((d0 + spread) * FS / 44100)
        g = 0.5
        z = np.zeros(n + d); xin = np.concatenate([np.zeros(d), y])
        for s in range(0, n, d):
            e = min(s + d, n)
            z[s + d:e + d] = -g * xin[s + d:e + d] + xin[s:e] + g * z[s:e]
        y = z[d:]
    return y

# split wave IR into direct and rest
t_dir = [np.argmax(np.abs(ir[k])) for k in range(2)]
edges = [(30, 88), (88, 177), (177, 355), (355, 710), (710, 1420), (1420, 2840), (2840, 5680), (5680, 11360), (11360, 22000)]
# tune damping so HF RT ratio matches
target_mid = band_rt(ir[0], 1000, 2000)
target_hi = band_rt(ir[0], 4000, 8000)
best = None
for damp in np.linspace(0.0, 0.6, 13):
    for rt in np.linspace(1.2, 2.2, 11):
        h = schroeder(rt, damp, 0)
        err = (band_rt(h, 1000, 2000) - target_mid) ** 2 + (band_rt(h, 4000, 8000) - target_hi) ** 2
        if best is None or err < best[0]:
            best = (err, rt, damp)
_, rt, damp = best
print("schroeder rt", rt, "damp", damp)

out = []
for k in range(2):
    td = t_dir[k]
    direct = ir[k].copy(); direct[td + 96:] = 0  # first 2 ms
    rest = ir[k] - direct
    s = schroeder(rt, damp, 0 if k == 0 else 23)
    pre = int(0.006 * FS)  # first reflections ~6 ms after direct
    s = np.concatenate([np.zeros(td + pre), s])[:n]
    # match octave-band energy of reverb part
    sm = np.zeros(n)
    for lo, hi in edges:
        sos = signal.butter(3, [lo, hi], "bandpass", fs=FS, output="sos")
        bs = signal.sosfiltfilt(sos, s); br = signal.sosfiltfilt(sos, rest)
        rt_w, rt_s = band_rt(br, lo, hi), band_rt(bs, lo, hi)
        t = np.maximum(np.arange(n) - td, 0) / FS
        bs = bs * np.exp(-6.91 * t * (1 / rt_w - 1 / rt_s))
        sm += bs * np.sqrt(np.sum(br ** 2) / np.sum(bs ** 2))
    out.append(direct + sm)
ir_s = np.array(out)
for name, h in (("wave", ir), ("schroeder", ir_s)):
    print(name, [round(band_rt(h[0], lo, hi), 2) for lo, hi in [(60, 120), (250, 500), (1000, 2000), (4000, 8000)]])

def render(h):
    w = np.array([signal.fftconvolve(dry, h[k]) for k in range(2)])
    return w / np.sqrt(np.mean(w ** 2))
wa, wb = render(ir), render(ir_s)
pk = max(np.max(np.abs(wa)), np.max(np.abs(wb)))
flip = os.urandom(1)[0] % 2 == 1
A, B = (wb, wa) if flip else (wa, wb)
for name, y in (("A.wav", A), ("B.wav", B)):
    wavfile.write(os.path.join(W.OUT, name), FS, (y.T / pk * 0.89 * 32767).astype(np.int16))
with open(os.path.join(W.OUT, "answer.txt"), "w", encoding="utf-8") as f:
    f.write(("A = comb filter\nB = wave equation\n") if flip else ("A = wave equation\nB = comb filter\n"))
print("done")
