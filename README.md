# Gyroid still life

A small, self-contained rendering project. It ray-marches a signed distance
field of a gyroid lattice block and a brass sphere sitting on a checkered
floor, then writes the image with a hand-rolled PNG encoder. The companion
track and spectrogram are synthesised from scratch with numpy.

No renderer, image library, or audio library is involved — just numpy and the
standard library.

## Outputs

| file | what it is |
| --- | --- |
| `out/gyroid_poster.png` | 1920×1080 master, 2×2 supersampled (traced at 4K) |
| `out/gyroid.png` | 1280×720 still, 2×2 supersampled (traced at 2560×1440) |
| `out/gyroid.wav` | 37 s ambient loop, 48 kHz stereo |
| `out/gyroid_spectrogram.png` | log-frequency cover art for the track |
| `out/gyroid.mp4` | 37 s orbit video with the soundtrack muxed in |
| `out/gyroid.gif` | one 40-frame orbit loop, 480×270 |
| `out/gyroid_backlit.png` | 1280×720 alternate view, low sun behind the lattice |
| `out/passes.png` | beauty / normal / AO / shadow / material / depth contact sheet |
| `out/preview.png` | 640×360 quick look |
| `out/frames/` | the individual animation frames |

## Running

```sh
python3 -m venv .venv
.venv/bin/pip install numpy           # the only dependency

.venv/bin/python ray.py preview       # 640x360 quick look, ~3 s
.venv/bin/python ray.py still         # 1280x720 hero image, ~80 s
.venv/bin/python ray.py poster        # 1080p master traced at 4K, ~3 min
.venv/bin/python ray.py alt           # backlit alternate view, ~60 s
.venv/bin/python ray.py anim          # 40 orbit frames, ~5 min
.venv/bin/python ray.py ascii         # the scene in the terminal, ~0.5 s
.venv/bin/python music.py             # out/gyroid.wav, ~5 s
.venv/bin/python spectrogram.py       # out/gyroid_spectrogram.png
.venv/bin/python passes.py            # out/passes.png debug contact sheet
```

The renderer splits the frame into horizontal bands and traces them on
threads; numpy ufuncs release the GIL, so it scales roughly 7× on this
12-core machine (11.9 s single-threaded vs 1.6 s threaded before the sky noise
was added; the current preview takes about 2 s).

## How the geometry works

The gyroid is the zero set of

```
g(x) = sin x cos y + sin y cos z + sin z cos x
```

a triply periodic minimal surface. A sphere tracer needs a *lower bound* on the
distance to that surface, and `|g| / sup|grad g|` is exactly that: overestimating
the distance makes rays tunnel through thin geometry. `sup|grad g| = 2√3`, so
the step is `|g| / (2√3 · freq)`. The signed version (`g / ...`, clipped to a
cube) gives the solid-with-void-channels look of a real 3D-printed lattice.

## Details worth knowing

- **Soft shadows** use cone tracing: the penumbra estimate is
  `min(k·h/t)` along the ray. The step budget is deliberately large (200). With
  64 steps, grazing rays dry up mid-flight and leak thin strips of light into
  the middle of a shadow — a bug that only shows up at full resolution.
- **The floor is band-limited.** A checkerboard sampled per pixel aliases badly
  toward the horizon, so the tile pattern is widened by the ray's world-space
  footprint and dissolved to flat grey once a pixel covers half a tile.
- **Chrome is traced, not faked.** The sphere gets a real reflection ray, and
  the reflected hit is shaded cheaply — so it mirrors the block, the floor
  pattern, and the cloud deck.
- **Aerial perspective** blends each floor pixel toward the sky colour *for
  that ray direction*. A constant fog colour leaves a visible seam where the
  floor meets the sky.
- **Post**: ACES-style filmic tonemap, threshold bloom (three stacked box
  blurs), gentle vignette, a 1.14 S-curve, +18 % saturation, triangular dither.
- **Music**: additive detuned pads, an FM pluck arpeggio, a sine kick, filtered
  noise hats, ping-pong delay, and convolution reverb with a decaying-noise IR.
  The one-pole low pass is evaluated on the rFFT bins to avoid a 1.7 M-iteration
  Python loop.

## Layout

```
ray.py           SDF scene, tracer, shading, PNG writer, CLI
music.py         synthesiser and WAV writer
spectrogram.py    STFT cover art, reuses ray.write_png
passes.py         debug contact sheet: normal, AO, shadow, material, depth
test_ray.py       unittest suite for the SDF, tracer, sky, PNG and WAV
Makefile          every artefact as a target
out/              rendered artefacts
```

## Known limitations

- Shadows and AO are brute-force cone traces; there is no importance sampling,
  so a frame costs what it costs and the render is not progressive.
- The floor reflection is a Fresnel sky sheen, not a traced bounce. At these
  grazing angles that is visually indistinguishable and roughly 3x cheaper.
- No depth of field and no motion blur: the camera is fixed and everything is
  in focus.
- Animation frames are rendered sequentially inside one process; band-level
  parallelism is per frame, not across frames.
- The track has no EQ or bus compression beyond a tanh limiter; the mix is set
  by hand-tuned gains.
