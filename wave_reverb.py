"""Wave-equation reverb test.
Low band (<700 Hz): 3D FDTD (staggered p-v) of an 8x6x4 m room with impedance walls.
High band (>700 Hz): image-source method for the same shoebox + per-band decay.
Outputs ir.npy and ir.wav (stereo, 48 kHz); with a wav argument also <name>_reverb.wav.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # keep linear algebra on one core
import ctypes, sys, time
import numpy as np
from scipy import signal
from scipy.io import wavfile

# run at low priority so the machine stays usable
if sys.platform == "win32":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
else:
    os.nice(10)

OUT = os.path.dirname(os.path.abspath(__file__))
FS = 48000
c, rho = 343.0, 1.2
Lx, Ly, Lz = 8.0, 6.0, 4.0
alpha = 0.10  # random-incidence absorption coefficient of the walls


def _xi_for(alpha_rand):
    """Normalized impedance of a locally reacting wall with the given random-incidence
    absorption (Paris formula: average of 1-|R(theta)|^2 over a diffuse field)."""
    from scipy.integrate import quad
    from scipy.optimize import brentq
    a_rand = lambda xi: quad(lambda m: 2 * m * 4 * xi * m / (xi * m + 1) ** 2, 0, 1)[0]
    return brentq(lambda xi: a_rand(xi) - alpha_rand, 1.01, 1e4)


XI = _xi_for(alpha)  # same wall for the FDTD and the image sources


def refl(cos_t):
    """Plane-wave reflection factor of the wall at incidence angle theta."""
    return (XI * cos_t - 1) / (XI * cos_t + 1)

T = 1.9
src = np.array([2.0, 2.9, 1.6])
recs = [np.array([5.6, 2.2, 1.5]), np.array([5.6, 2.8, 1.5])]
XO = 700.0

# ---------------- FDTD low band ----------------
# numba kernel: one fused pass over the grid, run on up to 4 threads.
try:
    import numba
except ImportError:
    sys.exit("numba is required: pip install -r requirements.txt")

numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))

@numba.njit(parallel=True, cache=True)
def _step(p, vx, vy, vz, kv, kp, iZ):
    Nx, Ny, Nz = p.shape
    for i in numba.prange(Nx + 1):
        for j in range(Ny):
            for k in range(Nz):
                if i == 0:
                    vx[i, j, k] = -p[0, j, k] * iZ
                elif i == Nx:
                    vx[i, j, k] = p[Nx - 1, j, k] * iZ
                else:
                    vx[i, j, k] = vx[i, j, k] - kv * (p[i, j, k] - p[i - 1, j, k])
    for i in numba.prange(Nx):
        for j in range(Ny + 1):
            for k in range(Nz):
                if j == 0:
                    vy[i, j, k] = -p[i, 0, k] * iZ
                elif j == Ny:
                    vy[i, j, k] = p[i, Ny - 1, k] * iZ
                else:
                    vy[i, j, k] = vy[i, j, k] - kv * (p[i, j, k] - p[i, j - 1, k])
    for i in numba.prange(Nx):
        for j in range(Ny):
            for k in range(Nz + 1):
                if k == 0:
                    vz[i, j, k] = -p[i, j, 0] * iZ
                elif k == Nz:
                    vz[i, j, k] = p[i, j, Nz - 1] * iZ
                else:
                    vz[i, j, k] = vz[i, j, k] - kv * (p[i, j, k] - p[i, j, k - 1])
    for i in numba.prange(Nx):
        for j in range(Ny):
            for k in range(Nz):
                d = ((vx[i + 1, j, k] - vx[i, j, k]) + (vy[i, j + 1, k] - vy[i, j, k])) + (vz[i, j, k + 1] - vz[i, j, k])
                p[i, j, k] = p[i, j, k] - kp * d

def fdtd(src_pos=None, rec_list=None):
    src_pos = src if src_pos is None else src_pos
    rec_list = recs if rec_list is None else rec_list
    fs_sim = 12000
    dt = 1 / fs_sim
    dx = 0.05
    Nx, Ny, Nz = round(Lx / dx), round(Ly / dx), round(Lz / dx)
    Z = XI * rho * c
    kv = np.float32(dt / (rho * dx))
    kp = np.float32(rho * c * c * dt / dx)
    p = np.zeros((Nx, Ny, Nz), np.float32)
    vx = np.zeros((Nx + 1, Ny, Nz), np.float32)
    vy = np.zeros((Nx, Ny + 1, Nz), np.float32)
    vz = np.zeros((Nx, Ny, Nz + 1), np.float32)
    idx = lambda q: tuple(int(v / dx + 1e-9) for v in q)  # cell containing the point
    si = idx(src_pos)
    flat = np.array([np.ravel_multi_index(idx(r), p.shape) for r in rec_list])
    pf = p.reshape(-1)
    sigma = 1.5e-4
    t0 = 8 * sigma
    steps = int(T * fs_sim)
    out = np.zeros((len(rec_list), steps), np.float32)
    iZ = np.float32(1 / Z)
    t_start = time.time()
    for n in range(steps):
        _step(p, vx, vy, vz, kv, kp, iZ)
        t = n * dt
        p[si] += np.float32(np.exp(-0.5 * ((t - t0) / sigma) ** 2))
        out[:, n] = pf[flat]
        if n % 1000 == 0:
            el = time.time() - t_start
            print(f"fdtd {n}/{steps}  {el:.0f}s  eta {el / max(n,1) * (steps - n):.0f}s", flush=True)
    # deconvolve source: H = R / (j w G), band 25-1400 Hz (tapered 25-40 and 1000-1400 Hz)
    N = 1 << int(np.ceil(np.log2(steps * 2)))
    f = np.fft.rfftfreq(N, dt)
    G = np.exp(-0.5 * (2 * np.pi * f * sigma) ** 2) * np.exp(-2j * np.pi * f * t0)
    w = 2j * np.pi * f
    win = np.ones_like(f)
    win[f < 25] = 0
    m = (f >= 25) & (f < 40); win[m] = 0.5 - 0.5 * np.cos(np.pi * (f[m] - 25) / 15)
    m = (f > 1000) & (f < 1400); win[m] = 0.5 + 0.5 * np.cos(np.pi * (f[m] - 1000) / 400)
    win[f >= 1400] = 0
    H = []
    for k in range(len(rec_list)):
        Rk = np.fft.rfft(out[k], N)
        Hk = np.zeros_like(Rk)
        nz = win > 0
        Hk[nz] = Rk[nz] / (w[nz] * G[nz]) * win[nz]
        h = np.fft.irfft(Hk, N)[:steps]
        H.append(signal.resample_poly(h, 4, 1))
    return np.array(H)

# ---------------- Image source high band ----------------
def ism(rec):
    n = int(T * FS)
    h = np.zeros(n + 2)
    dmax = c * T
    mx_r = int(dmax / (2 * Lx)) + 1
    my = np.arange(-int(dmax / (2 * Ly)) - 1, int(dmax / (2 * Ly)) + 2)
    mz = np.arange(-int(dmax / (2 * Lz)) - 1, int(dmax / (2 * Lz)) + 2)
    MY, QY, MZ, QZ = np.meshgrid(my, [0, 1], mz, [0, 1], indexing="ij")
    MY, QY, MZ, QZ = MY.ravel(), QY.ravel(), MZ.ravel(), QZ.ravel()
    Y = (1 - 2 * QY) * src[1] + 2 * MY * Ly - rec[1]
    Zc = (1 - 2 * QZ) * src[2] + 2 * MZ * Lz - rec[2]
    ny = np.abs(2 * MY - QY)
    nz = np.abs(2 * MZ - QZ)
    for mx in range(-mx_r, mx_r + 1):
        for qx in (0, 1):
            X = (1 - 2 * qx) * src[0] + 2 * mx * Lx - rec[0]
            d = np.sqrt(X * X + Y * Y + Zc * Zc)
            ok = d < dmax
            dd = d[ok]
            # every reflection off the x (y, z) walls happens at the same angle
            a = (refl(abs(X) / dd) ** abs(2 * mx - qx) * refl(np.abs(Y[ok]) / dd) ** ny[ok]
                 * refl(np.abs(Zc[ok]) / dd) ** nz[ok]) / dd
            ts = dd / c * FS
            i0 = np.floor(ts).astype(int)
            fr = ts - i0
            h += np.bincount(i0, a * (1 - fr), minlength=n + 2)[: n + 2]
            h += np.bincount(i0 + 1, a * fr, minlength=n + 2)[: n + 2]
    h = h[:n]
    # per-band extra decay (wall absorption rising with frequency + air)
    V, S = Lx * Ly * Lz, 2 * (Lx * Ly + Ly * Lz + Lx * Lz)
    rt0 = 0.161 * V / (-S * np.log(1 - alpha))
    # target reverb time at octave centres; extra decay rate interpolated on log frequency,
    # applied smoothly per STFT bin so no band edges leak undecayed sound
    fc = np.array([1000, 2000, 4000, 8000, 16000])
    rts = np.array([rt0, 1.30, 1.15, 0.90, 0.60])
    nper = 1024
    f, tt, Hs = signal.stft(h, FS, nperseg=nper, noverlap=nper - 256, boundary="even", padded=True)
    extra = 6.91 * (1 / np.interp(np.log(np.maximum(f, 1)), np.log(fc), rts) - 1 / rt0)
    extra[f < fc[0]] = 0
    Hs *= np.exp(-np.outer(extra, tt))
    y = signal.istft(Hs, FS, nperseg=nper, noverlap=nper - 256, boundary=True)[1][:n]
    return h, y

def lr4(x, kind):
    sos = signal.butter(2, XO, kind, fs=FS, output="sos")
    return signal.sosfilt(sos, signal.sosfilt(sos, x))

def band_energy(x, lo, hi):
    sos = signal.butter(4, [lo, hi], "bandpass", fs=FS, output="sos")
    return np.sum(signal.sosfiltfilt(sos, x) ** 2)

# ---------------- Input / output ----------------
def load_input(path, tail=3.0):
    """Read a dry recording: any sample rate, mono or stereo (mixed to mono).
    Returns float mono at FS with `tail` seconds of silence appended."""
    sr, x = wavfile.read(path)
    if x.dtype == np.uint8:
        x = (x.astype(np.float64) - 128) / 128
    elif np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float64) / np.iinfo(x.dtype).max
    else:
        x = x.astype(np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != FS:
        g = np.gcd(int(sr), FS)
        x = signal.resample_poly(x, FS // g, int(sr) // g)
    return np.concatenate([x, np.zeros(int(tail * FS))])

def input_path():
    if len(sys.argv) < 2:
        sys.exit(f"usage: python {os.path.basename(sys.argv[0])} your_dry_recording.wav")
    return sys.argv[1]

def out_name(path, suffix):
    return os.path.join(OUT, os.path.splitext(os.path.basename(path))[0] + suffix + ".wav")

def write_wav(path, y, peak=0.89):
    y = np.atleast_2d(y)
    y = y / np.max(np.abs(y)) * peak
    wavfile.write(path, FS, (y.T * 32767).astype(np.int16))

if __name__ == "__main__":
    low = fdtd()
    n = low.shape[1]
    irs = []
    for k, r in enumerate(recs):
        h_raw, hi = ism(r)
        hi = hi[:n]
        g = np.sqrt(band_energy(low[k], 300, 650) / band_energy(h_raw[:n], 300, 650))
        irs.append(lr4(low[k], "lowpass") + g * lr4(hi, "highpass"))
    ir = np.array(irs)
    np.save(os.path.join(OUT, "ir.npy"), ir)
    write_wav(os.path.join(OUT, "ir.wav"), ir)
    if len(sys.argv) > 1:  # optionally apply it to a recording right away
        dry = load_input(sys.argv[1])
        wet = np.array([signal.fftconvolve(dry, ir[k]) for k in range(2)])
        write_wav(out_name(sys.argv[1], "_reverb"), wet)
    print("done")
