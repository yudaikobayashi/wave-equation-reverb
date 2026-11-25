"""Moving source: the band walks around the listener.
Low band: FDTD with reciprocity (source at each mic, record along the walking path).
High band: per-position image-source early reflections (0-100 ms) + fixed late tail.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # keep linear algebra on one core
import numpy as np
from scipy import signal
import wave_reverb as W

FS = W.FS
N_IR = int(W.T * FS)


def make_path():
    """Walking path around the listener (z = 1.6 m), resampled every 5 cm."""
    corners = np.array([[1.0, 0.8], [4.5, 0.9], [7.2, 2.5], [4.5, 5.2], [1.0, 5.0]])
    seg = np.diff(corners, axis=0)
    L = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0], np.cumsum(L)])
    path = []
    for s in np.arange(0, L.sum(), 0.05):
        i = min(np.searchsorted(cum, s, side="right") - 1, len(seg) - 1)
        q = corners[i] + seg[i] * (s - cum[i]) / L[i]
        path.append(np.array([q[0], q[1], 1.6]))
    return path


def ism_early(s, r, tmax=0.1):
    """Image sources of a shoebox up to tmax, as a sampled impulse response."""
    dmax = W.c * tmax
    h = np.zeros(int(tmax * FS) + 2)
    rng = lambda Lw: np.arange(-int(dmax / (2 * Lw)) - 1, int(dmax / (2 * Lw)) + 2)
    MX, QX, MY, QY, MZ, QZ = [a.ravel() for a in np.meshgrid(rng(W.Lx), [0, 1], rng(W.Ly), [0, 1], rng(W.Lz), [0, 1], indexing="ij")]
    X = (1 - 2 * QX) * s[0] + 2 * MX * W.Lx - r[0]
    Y = (1 - 2 * QY) * s[1] + 2 * MY * W.Ly - r[1]
    Z = (1 - 2 * QZ) * s[2] + 2 * MZ * W.Lz - r[2]
    d = np.sqrt(X * X + Y * Y + Z * Z)
    ok = d < dmax
    d, X, Y, Z = d[ok], X[ok], Y[ok], Z[ok]
    a = (W.refl(np.abs(X) / d) ** np.abs(2 * MX - QX)[ok] * W.refl(np.abs(Y) / d) ** np.abs(2 * MY - QY)[ok]
         * W.refl(np.abs(Z) / d) ** np.abs(2 * MZ - QZ)[ok]) / d
    ts = d / W.c * FS
    i0 = np.floor(ts).astype(int); fr = ts - i0
    h += np.bincount(i0, a * (1 - fr), minlength=len(h))[: len(h)]
    h += np.bincount(i0 + 1, a * fr, minlength=len(h))[: len(h)]
    return h


def simulate(path):
    """Per mic: low-band FDTD IRs along the path (+ the original source position as the
    last entry), the fixed-position image-source response, and the high/low level factor."""
    sims = []
    for k in range(2):
        low = W.fdtd(src_pos=W.recs[k], rec_list=path + [W.src])  # reciprocity
        h_raw, hi_fixed = W.ism(W.recs[k])
        g = np.sqrt(W.band_energy(low[-1], 300, 650) / W.band_energy(h_raw, 300, 650))
        sims.append((low, hi_fixed, g))
    return sims


def full_irs(path, sims):
    t = np.arange(N_IR) / FS
    fade_in = np.clip((t - 0.08) / 0.02, 0, 1)
    irs = np.zeros((2, len(path), N_IR), np.float32)
    for k, (low, hi_fixed, g) in enumerate(sims):
        for j in range(len(path)):
            e = np.zeros(N_IR); he = ism_early(path[j], W.recs[k]); e[: len(he)] = he
            hi = e * (1 - fade_in) + hi_fixed * fade_in
            irs[k, j] = W.lr4(low[j], "lowpass") + g * W.lr4(hi, "highpass")
    return irs


def render_moving(dry, irs):
    """The source moves along the path over the recording; responses are crossfaded
    by emission time."""
    P, n = irs.shape[1], irs.shape[2]
    music_len = len(dry) / FS - 3.0  # walk over the whole recording, then stop
    tpos = np.linspace(0, music_len, P)
    out = np.zeros((2, len(dry) + n))
    idx = np.arange(len(dry)) / FS
    for j in range(P):
        if j == 0:
            w = np.where(idx <= tpos[1], np.clip((tpos[1] - idx) / (tpos[1] - tpos[0]), 0, 1), 0)
        elif j == P - 1:
            w = np.clip((idx - tpos[j - 1]) / (tpos[j] - tpos[j - 1]), 0, 1)
        else:
            w = np.interp(idx, [tpos[j - 1], tpos[j], tpos[j + 1]], [0, 1, 0], left=0, right=0)
        nz = np.nonzero(w)[0]
        if len(nz) == 0:
            continue
        a, b = nz[0], nz[-1] + 1
        segx = dry[a:b] * w[a:b]
        for k in range(2):
            out[k, a:b + n - 1] += signal.fftconvolve(segx, irs[k, j])
    return out[:, : len(dry) + int(0.5 * FS)]


def main():
    src_path = W.input_path()
    dry = W.load_input(src_path)
    path = make_path()
    print("positions", len(path), flush=True)
    irs = full_irs(path, simulate(path))
    W.write_wav(W.out_name(src_path, "_walk"), render_moving(dry, irs))
    print("done", flush=True)


if __name__ == "__main__":
    main()
