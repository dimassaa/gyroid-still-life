"""Technical contact sheet: the same frame as beauty, normal, AO and depth.

Useful when tuning the tracer — each pass isolates one term that the final
shading multiplies together.

    .venv/bin/python passes.py      # -> out/passes.png
"""
from __future__ import annotations

import numpy as np

import ray

W, H = 640, 360
GAP = 8


def ramp(x: np.ndarray) -> np.ndarray:
    """Dark blue -> cyan -> warm white, for depth and AO."""
    stops = np.array([0.0, 0.35, 0.7, 1.0])
    cols = np.array([[0.03, 0.05, 0.12], [0.10, 0.40, 0.62],
                     [0.45, 0.78, 0.80], [1.00, 0.96, 0.88]])
    x = np.clip(x, 0.0, 1.0)[..., None]
    return np.stack([np.interp(x[..., 0], stops, cols[:, c]) for c in range(3)], -1)


def main() -> None:
    ro, rd = ray.camera_rays(W, H, ray.EYE, ray.TARGET, ray.FOV)
    t, hit = ray.march(ro, rd)
    p = ro + rd * t[..., None]
    n = ray.normal_at(p)
    mat = ray.material_at(p)
    ao = ray.ambient_occlusion(p, n)
    shadow = ray.soft_shadow(p + n * 1.5e-3, ray.SUN_DIR)

    beauty = ray.tonemap(ray.shade(p.copy(), rd.copy(), hit, t.copy()), 0.92)

    normal = np.where(hit[..., None], n * 0.5 + 0.5, 0.06)
    normal = np.clip(normal, 0, 1)

    ao_img = ramp(ao ** 1.6) * hit[..., None]

    depth = np.clip(1.0 - np.exp(-np.maximum(t - 3.0, 0.0) * 0.10), 0.0, 1.0)
    depth_img = ramp(depth) * hit[..., None]

    shadow_img = (shadow[..., None] * np.array([0.95, 0.90, 0.80])) * hit[..., None]

    mat_col = np.zeros(p.shape, dtype=np.float32)
    mat_col[mat == ray.MAT_FLOOR] = (0.09, 0.16, 0.28)
    mat_col[mat == ray.MAT_CERAMIC] = (0.90, 0.86, 0.76)
    mat_col[mat == ray.MAT_CHROME] = (0.95, 0.65, 0.25)
    mat_img = np.where(hit[..., None], mat_col, 0.05)

    panels = (beauty, normal, ao_img, shadow_img, mat_img, depth_img)
    sheet = np.full((3 * H + 4 * GAP, 2 * W + 3 * GAP, 3), 0.02, dtype=np.float32)
    for i, panel in enumerate(panels):
        y = GAP + (i // 2) * (H + GAP)
        x = GAP + (i % 2) * (W + GAP)
        sheet[y:y + H, x:x + W] = panel

    # Read left-to-right, top-to-bottom: beauty, normal, AO, shadow, material,
    # depth. No text: a font would be the only dependency left in the project.
    img = (np.clip(sheet, 0, 1) * 255 + 0.5).astype(np.uint8)
    ray.write_png("out/passes.png", img)
    print("wrote out/passes.png")


if __name__ == "__main__":
    main()
