# WaveReverb — a wave-equation reverb

A reverb built by solving the air in a room directly with the equations of fluid dynamics (the linearized Euler equations, i.e. the acoustic wave equation).
Nothing about the decay, density or resonances is hand-tuned: give it the room shape and the wall and air absorption, and the pattern of reflections and room modes comes out of the physics.
That also means it holds for any position of the source and the listener in the room.

The solved result can be turned into lightweight signal processing, so it can be made small enough to run on embedded hardware.

## Contributions

1. **A lightweight reverb derived entirely from one wave simulation.** The early response, the low-frequency room modes and the time–frequency envelope of the late field are all extracted from a single 3D wave-equation solution; nothing is measured or hand-tuned. It runs as a 100 ms convolution, a bank of about 200 resonators and a late tail generated from a table of 2,553 numbers.
2. **A lightweight moving-source version.** The room modes are shared by the whole room, so a source position is described by its mode amplitudes and two short low-rate FIRs — 1,116 numbers per position and microphone, stored every 20 cm. All of them come from just two FDTD runs by using reciprocity. Early high-frequency reflections come from about 70 image sources computed from the geometry at run time; the late field is shared by all positions. Everything fits in about 1.3 MB of float32 data.

## Listen

No audio is bundled — bring your own dry (reverb-free) recording. Any sample rate, mono or stereo (stereo is mixed to mono, since the source is a single point in the room).

```
python wave_reverb.py my_take.wav   # -> my_take_reverb.wav
python walk.py my_take.wav          # -> my_take_walk.wav: the source walks around the listener over the length of the recording
```

Room: 8 × 6 × 4 m, reverb time about 1.5 s at 500 Hz (2.1 s at 60 Hz, 0.8 s at 8 kHz). Listener: two microphones 60 cm apart (stereo).

## How it works

### `wave_reverb.py` — building the impulse response
- **Below 700 Hz**: 3D FDTD on a staggered pressure/velocity grid. 5 cm cells (about 1.5 million), 12 kHz time step, 1.9 s. Walls are a locally reacting, frequency-independent impedance chosen for a random-incidence absorption of 0.1.
- **Above 700 Hz**: image-source method for the same shoebox room. Each reflection uses the plane-wave reflection coefficient of that same impedance at its angle of incidence, so both methods see the same walls. Additional high-frequency absorption (air, wall surfaces) is given as reverb times per octave from 1 to 16 kHz and applied as an extra decay per STFT bin.
- The two are joined with a 700 Hz crossover; levels are matched by energy in 300–650 Hz.
- The grid update runs with numba on 4 threads, about 15 s.

### `compare.py` — comb-filter reference
8 combs + 4 allpasses with Freeverb's delay lengths. Per-band reverb time and energy are matched to the wave-equation version, and the direct sound is shared.

### `lite.py` — lightweight version
| Part | Method |
|---|---|
| First 100 ms | Convolution with the IR itself (FIR) |
| Below 180 Hz, after 100 ms | 198 room modes extracted from the IR with the matrix pencil method, played as damped resonators (fit error about −33 dB) |
| Above 180 Hz, from 70 ms | Gaussian noise shaped by a table taken from the IR: energy per 1/3 octave and 50 ms for each channel, and the left/right coherence (2,553 numbers). Convolved until 0.8 s; after that its last 0.3 s is recirculated through a filter that applies the per-band decay |

There is no short feedback loop, so no comb-filter coloration. The tail starts at 70 ms, so its convolution can use long FFT blocks without adding latency; with the loop it needs about 0.7 MB (float32, stereo).
Everything is linear and time-invariant. Here the equivalent response is built on a PC for listening.

### `walk.py` — moving source
- Uses reciprocity (swapping source and listener gives the same response): one FDTD run with the source at a microphone records the low-band IR at all 280 points along the path (every 5 cm). Two runs for two microphones.
- High band: the first 100 ms is computed per position with image sources; the late part is shared.
- The per-position responses are crossfaded by emission time.

### `lite_walk.py` — lightweight moving source
| Part | Per position | Method |
|---|---|---|
| Below 180 Hz, first 100 ms | 120-tap FIR at 1.2 kHz | Taken from the reciprocity FDTD run |
| Below 180 Hz, after 100 ms | 396 mode amplitudes | Poles shared by the room; amplitudes fitted per position |
| 180–700 Hz, first 200 ms | 600-tap FIR at 3 kHz | Taken from the reciprocity FDTD run |
| Above 700 Hz, first 45 ms | none (geometry only) | About 70 image sources computed at run time |
| Above 700 Hz, 45–100 ms | none | One FIR shared by all positions |
| Late part | none | The noise tail of `lite.py` |

Per-position data is stored every 20 cm (71 positions) and interpolated in between (median mode-fit error including interpolation −25 dB). Memory, float32: 0.63 MB of per-position data for two microphones and 0.70 MB for the shared parts.
Writes a blind pair against `walk.py`'s full per-position responses.

## Run

Python 3.12, numpy, scipy, numba.

```
pip install -r requirements.txt
python wave_reverb.py [in.wav]   # ~15 s. ir.npy, ir.wav (and in_reverb.wav if a recording is given)
python compare.py in.wav         # a few s. A.wav / B.wav (which one is the comb filter is hidden; answer in answer.txt)
python lite.py in.wav            # ~5 s. X.wav / Y.wav (which one is lightweight is hidden; answer in answer2.txt)
python walk.py in.wav            # ~30 s. in_walk.wav
python lite_walk.py in.wav       # ~40 s. walk_X.wav / walk_Y.wav (which one is lightweight is hidden; answer in answer3.txt)
```

`compare.py` and `lite.py` read `ir.npy`, so run `wave_reverb.py` first.
Output is written next to the scripts. Computation runs at low priority on at most 4 threads.

## License

MIT
