"""Lightweight reverb built from the wave-equation IR (ir.npy).
  early : first 100 ms of the IR (FIR)
  modes : low band (<180 Hz) after 100 ms as a damped-resonator bank (fitted by matrix pencil)
  tail  : >180 Hz from 70 ms: noise shaped by a small table taken from the IR (energy per
          1/3 octave and 50 ms, left/right coherence). It is convolved until 0.8 s; after
          that its last 0.3 s is recirculated through a per-band decay filter.
Everything is LTI; here we just build the equivalent IR.
Blind test vs the full IR -> X.wav / Y.wav, answer2.txt
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # keep linear algebra on one core
import numpy as np
from scipy import signal
from scipy.io import wavfile
import wave_reverb as W

FS = W.FS
TC = 0.100          # end of the early part
IC = int(TC * FS)
XL = 180.0          # modes below, noise tail above
D = 40              # decimation for the mode fit (FS / D = 1200 Hz)
FSD = FS / D
TCONV = 0.80        # the tail is convolved until here ...
LOOP = 0.30         # ... and its last LOOP seconds are recirculated after that


def lr4(x, f, kind):
    sos = signal.butter(2, f, kind, fs=FS, output="sos")
    return signal.sosfilt(sos, signal.sosfilt(sos, x))


def decimate(x):
    return signal.resample_poly(x, 1, D)


def fit_poles(dec):
    """Matrix pencil on one or more decimated responses sharing the same modes."""
    N = dec.shape[1]
    Lp = N // 3
    Y = np.vstack([np.lib.stride_tricks.sliding_window_view(d, Lp + 1) for d in dec])
    _, S, Vt = np.linalg.svd(Y, full_matrices=False)
    M = min(int(np.sum(S > S[0] * 10 ** (-70 / 20))), 600)
    V = Vt[:M].T
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
    z = z[(np.abs(z) < 0.9999) & (np.abs(np.angle(z)) * FSD / (2 * np.pi) < 400)]
    return np.log(z) * FSD


def fit_amps(dec, s_poles):
    B = np.exp(np.outer(np.arange(dec.shape[-1]) / FSD, s_poles))
    a, *_ = np.linalg.lstsq(B, dec.T, rcond=None)
    return a.T  # one row of complex amplitudes per response


def synth_modes(a, s_poles, n, chunk=8192):
    """Sum of damped modes; `a` is one amplitude vector or a (count, modes) array."""
    a = np.asarray(a)
    out = np.empty((n,) + a.shape[:-1])
    for s in range(0, n, chunk):
        E = np.exp(np.outer(np.arange(s, min(s + chunk, n)) / FS, s_poles))
        out[s:s + chunk] = np.real(E @ a.T)
    return out.T


TT0, TSEG = 0.070, 0.050   # parametric tail: start, time step of the parameters


def tail_params(HP, t0=TT0, seg=TSEG, nper=1024, hop=256):
    """The late high band as a small table: energy per 1/3-octave band and 50 ms step
    for each channel, and the left/right coherence (3 x steps x bands numbers)."""
    n = HP.shape[1]
    t = np.arange(n) / FS
    edges = 90 * 2 ** (np.arange(0, 40) / 3)  # from 90 Hz: the 180 Hz split skirt included
    edges = np.append(edges[edges < 18000], 20000)
    f, tt, R = signal.stft(HP * (t >= t0 - 0.01), fs=FS, nperseg=nper, noverlap=nper - hop)
    fb = np.searchsorted(edges, f, side="right") - 1
    K = int(np.ceil((n / FS - t0) / seg))
    tk = np.floor((tt - t0) / seg).astype(int)
    B = len(edges) - 1
    def grid(P):
        E = np.zeros((K, B))
        for b in range(B):
            for k in range(K):
                sel = P[np.ix_(fb == b, tk == k)]
                E[k, b] = sel.mean() if sel.size else 0
        return E
    EL, ER = grid(np.abs(R[0]) ** 2), grid(np.abs(R[1]) ** 2)
    gam = np.clip(grid((R[0] * np.conj(R[1])).real) / np.sqrt(EL * ER + 1e-300), -1, 1)
    return dict(edges=edges, t0=t0, seg=seg, EL=EL, ER=ER, gam=gam)


def fit_tail(HP, iters=2):
    """tail_params, then corrected so that the noise made from the table measures the
    same table (removes the bias of interpolating in dB)."""
    ref = tail_params(HP)
    p = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ref.items()}
    for _ in range(iters):
        q = tail_params(tail_from_params(p, HP.shape[1], 1.0))
        for c in ("EL", "ER"):
            p[c] *= (ref[c] + 1e-300) / (q[c] + 1e-300)
    return p


def tail_from_params(p, n, weight, seed=1, nper=1024, hop=256):
    """Gaussian noise shaped by the table (interpolated in dB over log-frequency and
    time), computed once at start-up; at run time it is a block FFT convolution, and
    since it starts at 70 ms the block can be long without adding latency."""
    kw = dict(fs=FS, nperseg=nper, noverlap=nper - hop)
    rng = np.random.default_rng(seed)
    f, tt, N = signal.stft(rng.standard_normal((2, n)), **kw)
    N /= np.sqrt(np.mean(np.abs(N[:, 5:-5, 2:-2]) ** 2))
    e = p["edges"]
    fc = np.log(np.sqrt(e[:-1] * e[1:]))
    tc = p["t0"] + (np.arange(p["EL"].shape[0]) + 0.5) * p["seg"]
    def expand(G):  # (K, B) -> (bins, frames), linear interpolation
        g1 = np.array([np.interp(np.log(np.maximum(f, 1)), fc, row) for row in G])  # (K, bins)
        return np.array([np.interp(tt, tc, col) for col in g1.T])               # (bins, frames)
    db = lambda E: 10 * np.log10(E + 1e-300)
    PL, PR = 10 ** (expand(db(p["EL"])) / 10), 10 ** (expand(db(p["ER"])) / 10)
    band = (f >= e[0]) & (f <= e[-1])
    PL[~band] = 0; PR[~band] = 0
    g = expand(p["gam"]).clip(-1, 1)
    YL = np.sqrt(PL) * N[0]
    YR = np.sqrt(PR) * (g * N[0] + np.sqrt(1 - g ** 2) * N[1])
    out = signal.istft(np.array([YL, YR]), **kw)[1][:, :n]
    return out * weight


def loop_tail(tail, p, tconv=TCONV, loop=LOOP, nt=129):
    """Replace the tail after tconv by its last `loop` seconds recirculated through a
    linear-phase FIR that applies one loop's worth of the per-band decay of table p.
    At run time: convolution with the tail until tconv, plus a feedback delay of `loop`
    fed by the convolution's last `loop` seconds."""
    n = tail.shape[-1]
    e = p["edges"]
    fcb = np.sqrt(e[:-1] * e[1:])
    tcs = p["t0"] + (np.arange(p["EL"].shape[0]) + 0.5) * p["seg"]
    sel = (tcs > 0.3) & (tcs < 1.2)
    E = 10 * np.log10(p["EL"] + p["ER"] + 1e-300)
    slope = np.array([np.polyfit(tcs[sel], E[sel, b], 1)[0] for b in range(len(fcb))])  # dB/s
    gdb = slope * loop  # dB per pass (the same for energy and amplitude)
    D = signal.firwin2(nt, np.concatenate([[0], fcb, [FS / 2]]),
                       10 ** (np.concatenate([[gdb[0]], gdb, [gdb[-1]]]) / 20), fs=FS)
    i1, iL = int(tconv * FS), int(loop * FS)
    out = tail.copy()
    out[..., i1:] = 0
    for c in range(tail.shape[0]):
        cur = tail[c, i1 - iL:i1].copy()
        for pos in range(i1, n, iL):
            cur = np.convolve(cur, D)[nt // 2: nt // 2 + iL]
            m = min(iL, n - pos)
            out[c, pos:pos + m] = cur[:m]
    return out


def tail_memory(t_start, tconv=TCONV, loop=LOOP, ch=2):
    """float32 bytes: FFT spectra of the convolved part (2x its taps) + the loop buffer."""
    return (2 * (tconv - t_start) + loop) * FS * ch * 4


def main():
    dry = W.load_input(W.input_path())
    ir = np.load(os.path.join(W.OUT, "ir.npy"))
    n = ir.shape[1]
    t = np.arange(n) / FS
    LP = np.array([lr4(ir[k], XL, "lowpass") for k in range(2)])
    HP = np.array([lr4(ir[k], XL, "highpass") for k in range(2)])

    # early FIR, faded out over 70-100 ms above 180 Hz
    fo = np.clip((TC - t) / 0.030, 0, 1)
    early = LP * (t < TC) + HP * fo

    # modes after TC
    seg = LP[:, IC:]
    dec = np.array([decimate(s) for s in seg])
    s_poles = fit_poles(dec)
    print("modes (complex poles):", len(s_poles), " i.e. resonators ~", int(np.sum(s_poles.imag >= 0)))
    a = fit_amps(dec, s_poles)
    modes = np.zeros((2, n))
    for k in range(2):
        fit = synth_modes(a[k], s_poles, n - IC)
        modes[k, IC:] = fit
        err = np.sum((fit - seg[k]) ** 2) / np.sum(seg[k] ** 2)
        print(f"mode fit error ch{k}: {10*np.log10(err):.1f} dB")

    # tail: noise from the table, faded in over 70-100 ms, looped after TCONV
    p = fit_tail(HP)
    tail = loop_tail(tail_from_params(p, n, np.sqrt(1 - fo ** 2)), p)
    print(f"tail table: {3 * p['EL'].size} numbers; "
          f"memory {tail_memory(TT0) / 1e6:.2f} MB float32")
    lite = early + modes + tail
    np.save(os.path.join(W.OUT, "ir_lite.npy"), lite)

    def render(h):
        w = np.array([signal.fftconvolve(dry, h[k]) for k in range(2)])
        return w / np.sqrt(np.mean(w ** 2))
    wf, wl = render(ir), render(lite)
    pk = max(np.max(np.abs(wf)), np.max(np.abs(wl)))
    flip = os.urandom(1)[0] % 2 == 1
    X, Yw = (wl, wf) if flip else (wf, wl)
    for name, y in (("X.wav", X), ("Y.wav", Yw)):
        wavfile.write(os.path.join(W.OUT, name), FS, (y.T / pk * 0.89 * 32767).astype(np.int16))
    with open(os.path.join(W.OUT, "answer2.txt"), "w", encoding="utf-8") as f:
        f.write("X = lite\nY = full\n" if flip else "X = full\nY = lite\n")
    print("done")


if __name__ == "__main__":
    main()
