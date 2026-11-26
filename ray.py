"""SDF ray marcher: a 3D-printed gyroid block, a chrome sphere, a checkered floor.

Pure numpy + the standard library. PNG encoding and tonemapping are done here,
so the output does not depend on any image library.

    .venv/bin/python ray.py still     # out/gyroid.png         (1280x720)
    .venv/bin/python ray.py alt       # out/gyroid_backlit.png (1280x720)
    .venv/bin/python ray.py anim      # out/frames/*.png       (40 frames, 480x270)
    .venv/bin/python ray.py preview   # out/preview.png        (640x360 quick look)
    .venv/bin/python ray.py ascii     # the scene, in the terminal
"""
from __future__ import annotations

import math
import os
import struct
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# ---------------------------------------------------------------- scene constants

SUN_DIR = np.array([-0.72, 0.28, 0.34])
SUN_DIR = SUN_DIR / np.linalg.norm(SUN_DIR)
SUN_COLOR = np.array([1.00, 0.60, 0.30])
SUN_POWER = 2.7

FILL_DIR = np.array([0.85, 0.30, 0.12])
FILL_DIR = FILL_DIR / np.linalg.norm(FILL_DIR)
FILL_COLOR = np.array([0.45, 0.58, 0.85])
FILL_POWER = 0.30

# Cool rim from behind the subject, just off-axis from the camera. It draws the
# silhouette of the lattice without needing another shadow pass.
RIM_DIR = np.array([-0.55, 0.32, -0.78])
RIM_DIR = RIM_DIR / np.linalg.norm(RIM_DIR)
RIM_COLOR = np.array([0.55, 0.72, 1.00])
RIM_POWER = 0.55

ZENITH = np.array([0.05, 0.12, 0.32])
HORIZON = np.array([0.22, 0.34, 0.56])
GROUND_HAZE = np.array([0.08, 0.08, 0.09])

BLOCK_CENTER = np.array([0.28, 0.845, -0.10])
BLOCK_HALF = 0.84
BLOCK_YAW = math.radians(22.0)
GYROID_FREQ = 8.5
GYROID_LIPSCHITZ = 3.47          # sup |grad g| in gyroid space
SPHERE_CENTER = np.array([-1.42, 0.40, 0.66])
SPHERE_RADIUS = 0.40

TILE = 0.5

MAT_FLOOR, MAT_CERAMIC, MAT_CHROME = 1, 2, 3

ALBEDO = {
    MAT_FLOOR: np.array([0.30, 0.30, 0.32]),
    MAT_CERAMIC: np.array([0.82, 0.78, 0.70]),
    MAT_CHROME: np.array([1.00, 0.80, 0.48]),
}


# ---------------------------------------------------------------- SDF

def _rot_y(p: np.ndarray, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    x = c * p[..., 0] + s * p[..., 2]
    z = -s * p[..., 0] + c * p[..., 2]
    return np.stack([x, p[..., 1], z], axis=-1)


def sdf_gyroid_block(p: np.ndarray) -> np.ndarray:
    """A solid gyroid clipped to a rotated cube: the 3D-printed lattice look.

    g(x) = sin x cos y + sin y cos z + sin z cos x vanishes on a triply
    periodic minimal surface. |g| / sup|grad g| never overestimates the
    distance to that surface, which is exactly the guarantee a sphere tracer
    needs (overestimates cause rays to tunnel through geometry).
    """
    q = _rot_y(p - BLOCK_CENTER, -BLOCK_YAW) * GYROID_FREQ
    g = (np.sin(q[..., 0]) * np.cos(q[..., 1])
         + np.sin(q[..., 1]) * np.cos(q[..., 2])
         + np.sin(q[..., 2]) * np.cos(q[..., 0]))
    # Signed distance to the gyroid: g < 0 is solid, g > 0 is the void
    # channel network. The divider is a conservative |grad g| bound.
    d_gyroid = g / (GYROID_LIPSCHITZ * GYROID_FREQ)
    d_cube = np.abs(_rot_y(p - BLOCK_CENTER, -BLOCK_YAW)).max(axis=-1) - BLOCK_HALF
    return np.maximum(d_gyroid, d_cube)


def sdf_sphere(p: np.ndarray) -> np.ndarray:
    return np.linalg.norm(p - SPHERE_CENTER, axis=-1) - SPHERE_RADIUS


def sdf_scene(p: np.ndarray) -> np.ndarray:
    return np.minimum(np.minimum(p[..., 1], sdf_gyroid_block(p)), sdf_sphere(p))


def material_at(p: np.ndarray) -> np.ndarray:
    on_sphere = sdf_sphere(p) < np.minimum(p[..., 1], sdf_gyroid_block(p))
    on_floor = (p[..., 1] <= sdf_gyroid_block(p)) & ~on_sphere
    return np.where(on_sphere, MAT_CHROME, np.where(on_floor, MAT_FLOOR, MAT_CERAMIC))


# ---------------------------------------------------------------- tracing

def march(ro: np.ndarray, rd: np.ndarray, tmax: float = 60.0,
          steps: int = 240, eps: float = 6e-4):
    """Sphere-trace rays shaped (..., 3). Returns (t, hit)."""
    t = np.zeros(rd.shape[:-1], dtype=np.float32)
    alive = np.ones(rd.shape[:-1], dtype=bool)
    for _ in range(steps):
        p = ro + rd * t[..., None]
        d = sdf_scene(p).astype(np.float32)
        just_hit = alive & (d < eps)
        alive &= ~just_hit & (t < tmax)
        if not alive.any():
            break
        t = t + np.where(alive, d, 0.0)
    p = ro + rd * t[..., None]
    return t, sdf_scene(p) < 2.5 * eps


def normal_at(p: np.ndarray, h: float = 1.8e-3) -> np.ndarray:
    e = np.array([[h, 0, 0], [0, h, 0], [0, 0, h]], dtype=p.dtype)
    n = np.stack([sdf_scene(p + e[i]) - sdf_scene(p - e[i]) for i in range(3)], -1)
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)


def soft_shadow(p: np.ndarray, light: np.ndarray, steps: int = 200,
                k: float = 18.0) -> np.ndarray:
    """Cone-traced penumbra. The step budget has to cover grazing rays that
    crawl along the floor: with fewer steps those rays dry up mid-flight and
    leak thin strips of light into the middle of a shadow."""
    res = np.ones(p.shape[:-1], dtype=np.float32)
    t = np.full(p.shape[:-1], 0.02, dtype=np.float32)
    for _ in range(steps):
        h = sdf_scene(p + light * t[..., None]).astype(np.float32)
        res = np.minimum(res, np.clip(k * h / t, 0.0, 1.0))
        t = t + np.clip(h, 0.006, 0.24)
        if not (res > 0.002).any():
            break
    return np.clip(res, 0.0, 1.0)


def ambient_occlusion(p: np.ndarray, n: np.ndarray, taps: int = 6) -> np.ndarray:
    occ = np.zeros(p.shape[:-1], dtype=np.float32)
    scale = 1.0
    for i in range(taps):
        h = 0.012 + 0.10 * i
        d = sdf_scene(p + n * h).astype(np.float32)
        occ += np.maximum(h - d, 0.0) * scale
        scale *= 0.72
    return np.clip(1.0 - 2.6 * occ, 0.0, 1.0) ** 0.70



# ---------------------------------------------------------------- sky noise

def _vnoise(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Integer-hash value noise, bilinear with a smoothstep fade."""
    xf, yf = np.floor(x), np.floor(y)
    fx, fy = x - xf, y - yf
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)

    def h(ix, iy):
        n = ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263
        n = (n ^ (n >> 13)) * 1274126177
        n = n ^ (n >> 16)
        return (n & 0xFFFFFFFF).astype(np.float32) / 4294967296.0

    a, b = h(xf, yf), h(xf + 1.0, yf)
    c, d = h(xf, yf + 1.0), h(xf + 1.0, yf + 1.0)
    return (a * (1 - ux) + b * ux) * (1 - uy) + (c * (1 - ux) + d * ux) * uy


def _fbm(x: np.ndarray, y: np.ndarray, octaves: int = 5) -> np.ndarray:
    acc = np.zeros(x.shape, dtype=np.float32)
    amp, fx, fy = 0.5, x, y
    for _ in range(octaves):
        acc += amp * _vnoise(fx, fy)
        fx = fx * 2.03 + 17.3
        fy = fy * 2.01 + 9.1
        amp *= 0.5
    return acc


# ---------------------------------------------------------------- environment

def sky(rd: np.ndarray, clouds: bool = False) -> np.ndarray:
    y = rd[..., 1]
    up = np.clip(y, 0.0, 1.0)[..., None]
    col = HORIZON + (ZENITH - HORIZON) * (up ** 0.25)
    # Warm glow hugging the horizon on the sun side.
    hz = rd[..., [0, 2]]
    hz = hz / (np.linalg.norm(hz, axis=-1, keepdims=True) + 1e-9)
    sd = SUN_DIR[[0, 2]] / np.linalg.norm(SUN_DIR[[0, 2]])
    glow = np.clip(np.sum(hz * sd, axis=-1), 0.0, 1.0) ** 3.0
    col = col + SUN_COLOR * (glow * np.exp(-np.clip(y, 0, 3) * 3.2) * 1.30)[..., None]
    down = np.clip(-y, 0.0, 1.0)[..., None]
    col = col * (1.0 - down) + GROUND_HAZE * down
    c = np.sum(rd * SUN_DIR, axis=-1)
    col = col + SUN_COLOR * (np.clip(c, 0, 1) ** 500.0)[..., None] * 26.0
    col = col + SUN_COLOR * (np.clip(c, 0, 1) ** 14.0)[..., None] * 0.26

    if clouds:
        # Project the view ray onto a horizontal cloud deck and sample fbm.
        # The deck is only sampled for primary rays; using it for ambient
        # occlusion would just add noise to the lighting integral.
        denom = np.maximum(y, 0.12)
        u = rd[..., 0] / denom * 0.55 + 3.1
        v = rd[..., 2] / denom * 0.55 + 1.7
        n = _fbm(u, v)
        cover = np.clip((n - 0.47) / 0.19, 0.0, 1.0)
        cover = cover * cover * (3.0 - 2.0 * cover)
        fade = np.clip(y * 18.0 - 0.05, 0.0, 1.0)
        # Cloud tops catch the low sun; the underside stays cool.
        lit = 0.30 + 0.70 * np.clip(np.sum(rd * SUN_DIR, axis=-1) * 2.0 + 0.55, 0.0, 1.0)
        cloud_col = (np.array([0.95, 0.85, 0.78])[None, :] * lit[..., None]
                     + SUN_COLOR * (np.clip(c, 0, 1) ** 6.0)[..., None] * 0.9)
        a = (cover * fade * 0.88)[..., None]
        col = col * (1.0 - a) + cloud_col * a
    return col


def tile_value(p: np.ndarray, footprint: np.ndarray) -> np.ndarray:
    """Checker pattern, band-limited by the ray's world-space pixel footprint.

    Without this the 1px tiles at the horizon turn into noise; the footprint
    widens the anti-aliased border until the pattern dissolves to mid grey.
    """
    x, z = p[..., 0] / TILE, p[..., 2] / TILE
    fx = np.abs((x % 1.0) - 0.5)
    fz = np.abs((z % 1.0) - 0.5)
    border = np.minimum(0.5 - fx, 0.5 - fz)
    aa = np.maximum(footprint / TILE * 0.7, 1e-4)
    w = np.clip(border / aa, 0.0, 1.0)
    parity = (np.floor(x) + np.floor(z)) % 2.0
    value = parity * w + 0.5 * (1.0 - w)
    # Beyond half a tile per pixel the pattern is unresolvable: flat grey.
    resolve = np.clip(1.0 - (footprint / TILE) * 2.0, 0.0, 1.0)
    return 0.5 + (value - 0.5) * resolve


# ---------------------------------------------------------------- shading

def cheap_shade(p: np.ndarray, rd: np.ndarray) -> np.ndarray:
    """One-bounce shading for reflected rays: albedo * simple lighting."""
    t, hit = march(p, rd, tmax=40.0, steps=240)
    ph = p + rd * t[..., None]
    n = normal_at(ph)
    mat = material_at(ph)
    ndl = np.clip(np.sum(n * SUN_DIR, axis=-1), 0.0, 1.0)
    alb = np.zeros(ph.shape, dtype=np.float32)
    for m, a in ALBEDO.items():
        alb = np.where((mat == m)[..., None], a, alb)
    foot = 0.0016 * t / np.maximum(np.abs(rd[..., 1]), 0.025)
    tv = tile_value(ph, foot)
    alb = np.where((mat == MAT_FLOOR)[..., None], alb * (0.25 + 0.75 * tv)[..., None], alb)
    return np.where(hit[..., None], alb * (0.20 + 1.20 * ndl[..., None]) * 0.55, sky(rd, clouds=True))


def shade(p: np.ndarray, rd: np.ndarray, hit: np.ndarray,
          t: np.ndarray) -> np.ndarray:
    n = normal_at(p)
    mat = material_at(p)
    miss = ~hit
    if miss.any():
        p[miss] = 0.0
        rd[miss] = 0.0
        n[miss] = (0.0, 1.0, 0.0)
        t[miss] = 1e3

    shadow = soft_shadow(p + n * 1.5e-3, SUN_DIR)
    ao = ambient_occlusion(p, n)

    ndl = np.clip(np.sum(n * SUN_DIR, axis=-1), 0.0, 1.0)
    sun = (SUN_COLOR * (SUN_POWER * ndl * shadow)[..., None]).astype(np.float32)
    fill = FILL_COLOR * (FILL_POWER * np.clip(np.sum(n * FILL_DIR, axis=-1), 0, 1)[..., None]) * ao[..., None]
    rim = RIM_COLOR * (RIM_POWER * np.clip(np.sum(n * RIM_DIR, axis=-1), 0, 1)[..., None] ** 2.0) * (0.25 + 0.75 * ao[..., None])

    # A cheap two-lobe sky ambient: brighter looking up, dimmer looking down.
    amb_sky = sky(np.stack([n[..., 0], np.abs(n[..., 1]) * 0.7 + 0.2, n[..., 2]], -1))
    warm_fill = np.array([0.16, 0.15, 0.14])
    ambient = (amb_sky * 0.60 + warm_fill) * (0.40 * (0.30 + 0.70 * ao[..., None]))

    cos_i = np.clip(np.sum(n * -rd, axis=-1), 0.0, 1.0)
    fresnel = 0.04 + 0.96 * (1.0 - cos_i) ** 5.0
    refl_dir = rd - 2.0 * np.sum(rd * n, axis=-1)[..., None] * n

    albedo = np.zeros(p.shape, dtype=np.float32)
    for m, a in ALBEDO.items():
        albedo = np.where((mat == m)[..., None], a, albedo)

    footprint = 0.0016 * t / np.maximum(np.abs(rd[..., 1]), 0.025)
    tv = tile_value(p, footprint)
    floor_alb = ALBEDO[MAT_FLOOR] * (0.10 + 0.90 * tv)[..., None]

    # Glazed-ceramic highlight: Blinn-Phong, only where the sun reaches.
    half_v = SUN_DIR[None, :] - rd
    half_v /= np.linalg.norm(half_v, axis=-1, keepdims=True) + 1e-9
    spec = (np.clip(np.sum(n * half_v, axis=-1), 0.0, 1.0) ** 90.0) * 1.6 * shadow
    light_total = sun + fill + rim + ambient
    diffuse = albedo * light_total + spec[..., None] * np.array([1.0, 0.88, 0.72])
    floor = floor_alb * light_total
    floor = floor + sky(refl_dir) * (0.012 + 0.07 * fresnel[..., None])

    out = np.where((mat == MAT_FLOOR)[..., None], floor, diffuse)
    # Aerial perspective: blend toward the sky *for that ray direction*, not a
    # constant fog colour. A constant leaves a visible seam at the horizon.
    fog = np.clip((1.0 - np.exp(-np.maximum(t - 3.0, 0.0) * 0.018)) * 1.10, 0.0, 1.0)
    out = out * (1.0 - fog[..., None]) + sky(rd)[..., :] * fog[..., None]

    # Chrome: trace one honest bounce so the sphere mirrors the lattice.
    chrome = (mat == MAT_CHROME) & hit
    idx = np.nonzero(chrome)
    if idx[0].size:
        origin = p[idx] + n[idx] * 1.5e-3
        rc = cheap_shade(origin, refl_dir[idx])
        tint = ALBEDO[MAT_CHROME]
        out[idx] = tint * (rc * 0.90 + sky(refl_dir[idx]) * 0.08)

    if miss.any():
        out[miss] = sky(rd[miss], clouds=True)
    return out


# ---------------------------------------------------------------- camera / film

def camera_rays(width: int, height: int, eye, target, fov_deg: float):
    fwd = np.asarray(target, np.float64) - np.asarray(eye, np.float64)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    tanf = math.tan(math.radians(fov_deg) * 0.5)
    aspect = width / height
    xs = (np.arange(width, dtype=np.float32) + 0.5) / width * 2.0 - 1.0
    ys = 1.0 - (np.arange(height, dtype=np.float32) + 0.5) / height * 2.0
    X, Y = np.meshgrid(xs, ys)
    dirs = (fwd[None, None, :]
            + right[None, None, :] * (X * tanf * aspect)[..., None]
            + up[None, None, :] * (Y * tanf)[..., None])
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    ro = np.broadcast_to(np.asarray(eye, np.float32), dirs.shape).copy()
    return ro, dirs.astype(np.float32)


def tonemap(x: np.ndarray, exposure: float) -> np.ndarray:
    """ACES-style filmic curve, then sRGB gamma."""
    x = np.maximum(x * exposure, 0.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    y = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    return y ** (1.0 / 2.2)



def _box_blur(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    """Separable box blur via an exclusive prefix sum; O(n) per axis."""
    if r < 1:
        return a
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r, r)
    ap = np.pad(a, pad, mode="edge")
    cs = np.concatenate([np.zeros_like(np.take(ap, [0], axis=axis)),
                         np.cumsum(ap, axis=axis, dtype=np.float32)], axis=axis)
    n = a.shape[axis]
    hi = np.take(cs, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(cs, np.arange(0, n), axis=axis)
    return (hi - lo) / (2 * r + 1)


def bloom(img: np.ndarray, threshold: float = 0.78, strength: float = 0.6,
          radius: int = 8) -> np.ndarray:
    """Three stacked box blurs of the highlights, added back on top."""
    bright = np.maximum(img - threshold, 0.0)
    if not bright.any():
        return img
    glow = bright
    for _ in range(3):
        glow = _box_blur(_box_blur(glow, radius, 0), radius, 1)
    return np.clip(img + glow * strength, 0.0, 1.0)

def _dither(shape) -> np.ndarray:
    """Fixed triangular dither, tames banding in the sky gradient."""
    rng = np.random.default_rng(0x5EED)
    return rng.random(shape, dtype=np.float32) - rng.random(shape, dtype=np.float32)


def render(width: int, height: int, eye, target, fov_deg: float,
           ssaa: int = 2, exposure: float = 1.0,
           threads: int | None = None) -> np.ndarray:
    W, H = width * ssaa, height * ssaa
    ro, rd = camera_rays(W, H, eye, target, fov_deg)
    nthreads = max(1, threads or min(os.cpu_count() or 1, 16))

    # Split into horizontal bands, each a multiple of ssaa so the final
    # reshape can average whole pixel blocks. numpy's ufuncs release the GIL,
    # so plain threads scale this well and share the ray buffers.
    edges = [0]
    for i in range(nthreads - 1):
        edges.append(int(round((i + 1) * H / nthreads / ssaa)) * ssaa)
    edges.append(H)
    edges = sorted(set(edges))

    def band(y0: int, y1: int) -> np.ndarray:
        t, hit = march(ro[y0:y1], rd[y0:y1])
        p = ro[y0:y1] + rd[y0:y1] * t[..., None]
        col = shade(p, rd[y0:y1].copy(), hit, t.copy())
        return tonemap(col, exposure)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=nthreads) as pool:
        parts = list(pool.map(band, edges[:-1], edges[1:]))
    print(f"  traced {W}x{H} on {nthreads} threads in {time.time() - t0:.1f}s",
          file=sys.stderr, flush=True)
    lin = np.concatenate(parts, 0).reshape(height, ssaa, width, ssaa, 3).mean((1, 3))

    # Gentle vignette keeps the eye on the subject.
    yy = (np.arange(height, dtype=np.float32) + 0.5) / height * 2 - 1
    xx = (np.arange(width, dtype=np.float32) + 0.5) / width * 2 - 1
    r2 = (xx[None, :] ** 2 + yy[:, None] ** 2) * 0.5
    lin = lin * (1.0 - 0.42 * r2)[..., None]
    lin = bloom(lin)
    # Slight S-curve contrast and saturation: the filmic curve alone is flat.
    lin = np.clip((lin - 0.5) * 1.14 + 0.5, 0.0, 1.0)
    grey = lin.mean(axis=-1, keepdims=True)
    lin = np.clip(grey + (lin - grey) * 1.18, 0.0, 1.0)

    lin = lin + _dither(lin.shape) / 255.0
    return np.clip(lin * 255.0 + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- PNG

def write_png(path: str, img: np.ndarray) -> None:
    h, w, _ = img.shape
    raw = np.empty((h, 1 + w * 3), np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = img.reshape(h, w * 3)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    blob = (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw.tobytes(), 9))
            + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(blob)


# ---------------------------------------------------------------- commands

EYE = (3.25, 2.65, 4.05)
TARGET = (0.05, 1.00, 0.05)
FOV = 34.0


def still() -> None:
    os.makedirs("out", exist_ok=True)
    img = render(1280, 720, EYE, TARGET, FOV, ssaa=2, exposure=0.92)
    write_png("out/gyroid.png", img)
    print("wrote out/gyroid.png")


def poster() -> None:
    """1080p master, still traced at 4K and box-filtered down."""
    img = render(1920, 1080, EYE, TARGET, FOV, ssaa=2, exposure=0.92)
    write_png("out/gyroid_poster.png", img)
    print("wrote out/gyroid_poster.png")


def alt() -> None:
    """Backlit view: the low sun shines through the lattice walls."""
    img = render(1280, 720, (-2.40, 1.55, -4.20), (0.00, 1.00, 0.10), 40.0,
                 ssaa=2, exposure=0.92)
    write_png("out/gyroid_backlit.png", img)
    print("wrote out/gyroid_backlit.png")


def preview() -> None:
    os.makedirs("out", exist_ok=True)
    img = render(640, 360, EYE, TARGET, FOV, ssaa=1, exposure=0.92)
    write_png("out/preview.png", img)
    print("wrote out/preview.png")


def anim(frames: int = 40) -> None:
    os.makedirs("out/frames", exist_ok=True)
    for i in range(frames):
        a = 2.0 * math.pi * i / frames
        r = 4.75
        eye = (r * math.cos(a + 0.55), 1.95 + 0.28 * math.sin(a), r * math.sin(a + 0.55))
        img = render(480, 270, eye, (0.05, 1.15, 0.05), 38.0, ssaa=2, exposure=0.92)
        write_png(f"out/frames/{i:03d}.png", img)
        print(f"frame {i + 1}/{frames}", flush=True)


def ascii_art(cols: int = 120) -> None:
    """Render the scene into the terminal with true-colour half blocks.

    A character cell is about twice as tall as it is wide, so each cell shows
    two pixels stacked vertically and the geometry keeps its aspect ratio.
    """
    rows = max(2, round(cols * 9 / 32))
    img = render(cols, rows * 2, EYE, TARGET, FOV, ssaa=1, exposure=0.92)
    out = []
    for y in range(rows):
        top, bot = img[2 * y], img[2 * y + 1]
        out.append("".join(
            f"\x1b[38;2;{a[0]};{a[1]};{a[2]}m\x1b[48;2;{b[0]};{b[1]};{b[2]}m\u2580"
            for a, b in zip(top, bot)) + "\x1b[0m")
    print("\n".join(out))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "preview"
    if cmd == "still":
        still()
    elif cmd == "anim":
        anim(int(sys.argv[2]) if len(sys.argv) > 2 else 40)
    elif cmd == "preview":
        preview()
    elif cmd == "alt":
        alt()
    elif cmd == "poster":
        poster()
    elif cmd == "ascii":
        ascii_art(int(sys.argv[2]) if len(sys.argv) > 2 else 120)
    else:
        raise SystemExit(f"unknown command {cmd!r}")
