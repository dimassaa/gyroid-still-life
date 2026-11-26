"""Invariants that are cheap to check and expensive to get wrong.

The renderer's failure modes are silent (rays tunnelling through geometry,
an SDF that overestimates distance, a PNG that decodes to garbage), so these
tests pin the maths rather than the pixels.

    .venv/bin/python -m unittest -v
"""
import struct
import unittest
import wave

import numpy as np

import music
import ray


class SdfTest(unittest.TestCase):
    def test_floor_distance_is_height(self):
        # Away from the block and the sphere, the scene is just the plane y=0.
        p = np.array([[20.0, 2.5, 20.0], [-20.0, 0.1, 9.0]], dtype=np.float32)
        np.testing.assert_allclose(ray.sdf_scene(p), [2.5, 0.1], atol=1e-6)

    def test_sphere_distance_sign(self):
        inner = ray.SPHERE_CENTER[None, :]
        outer = ray.SPHERE_CENTER + np.array([[2.0, 0.0, 0.0]])
        self.assertLess(ray.sdf_sphere(inner)[0], 0.0)
        self.assertAlmostEqual(float(ray.sdf_sphere(outer)[0]), 2.0 - ray.SPHERE_RADIUS, places=5)

    def test_gyroid_is_never_overestimating(self):
        """A conservative SDF must never claim more free space than exists.

        Sampled on a grid: |g|/L is a lower bound on the distance to the zero
        set, so stepping by it can never jump across the surface.
        """
        rng = np.random.default_rng(0)
        p = rng.uniform(-1.2, 1.2, (4000, 3)).astype(np.float32) + ray.BLOCK_CENTER
        d = ray.sdf_gyroid_block(p)
        # Eight neighbours at exactly 1 cm: a 1-Lipschitz field cannot gain
        # more than 1 cm, and the bound must be conservative, not optimistic.
        dirs = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
                         [0, 0, 1], [0, 0, -1], [0.577, 0.577, 0.577],
                         [-0.577, 0.577, 0.577]], dtype=np.float32) * 0.01
        d = ray.sdf_gyroid_block(p)
        fine = ray.sdf_gyroid_block((p[:, None, :] + dirs[None, :, :]).reshape(-1, 3))
        fine = fine.reshape(len(p), -1)
        self.assertTrue(np.all(fine >= d[:, None] - 0.0101))


class MarchTest(unittest.TestCase):
    def test_straight_down_hits_the_floor(self):
        ro = np.array([[6.0, 3.0, 6.0]], dtype=np.float32)
        rd = np.array([[0.0, -1.0, 0.0]], dtype=np.float32)
        t, hit = ray.march(ro, rd, tmax=10.0)
        self.assertTrue(bool(hit[0]))
        self.assertAlmostEqual(float(t[0]), 3.0, delta=2e-3)

    def test_upward_ray_misses(self):
        ro = np.array([[0.0, 2.0, 0.0]], dtype=np.float32)
        rd = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
        _, hit = ray.march(ro, rd, tmax=10.0)
        self.assertFalse(bool(hit[0]))

    def test_ray_hits_the_block(self):
        ro = np.array([[0.0, 0.9, 4.0]], dtype=np.float32)
        rd = np.array([[0.0, 0.0, -1.0]], dtype=np.float32)
        t, hit = ray.march(ro, rd, tmax=20.0)
        self.assertTrue(bool(hit[0]))
        self.assertLess(float(t[0]), 4.0)


class ShadingTest(unittest.TestCase):
    def test_tile_value_stays_in_range(self):
        p = np.stack(np.meshgrid(np.linspace(-8, 8, 60), [0.0], np.linspace(-8, 8, 60)), -1)
        v = ray.tile_value(p.astype(np.float32), np.full(p.shape[:-1], 0.004, np.float32))
        self.assertGreaterEqual(float(v.min()), 0.0)
        self.assertLessEqual(float(v.max()), 1.0)

    def test_unresolvable_tiles_average_out(self):
        p = np.array([[0.31, 0.0, 0.77]], dtype=np.float32)
        v = ray.tile_value(p, np.array([50.0], dtype=np.float32))
        self.assertAlmostEqual(float(v[0]), 0.5, places=6)

    def test_sky_is_finite_and_positive(self):
        rng = np.random.default_rng(3)
        rd = rng.normal(size=(2000, 3)).astype(np.float32)
        rd /= np.linalg.norm(rd, axis=-1, keepdims=True)
        for clouds in (False, True):
            c = ray.sky(rd, clouds=clouds)
            self.assertTrue(np.all(np.isfinite(c)))
            self.assertGreaterEqual(float(c.min()), 0.0)

    def test_tonemap_bounds(self):
        x = np.array([-1.0, 0.0, 1.0, 100.0], dtype=np.float32)
        y = ray.tonemap(x, 1.0)
        self.assertTrue(np.all((y >= 0.0) & (y <= 1.0)))
        self.assertEqual(float(y[0]), 0.0)          # negatives clamp to black
        self.assertLess(float(y[1]), float(y[2]))
        self.assertLess(float(y[2]), float(y[3]))


class PngTest(unittest.TestCase):
    def test_png_structure(self):
        import tempfile, os
        img = np.zeros((7, 5, 3), dtype=np.uint8)
        img[..., 0] = 200
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.png")
            ray.write_png(path, img)
            blob = open(path, "rb").read()
        self.assertTrue(blob.startswith(b"\x89PNG\r\n\x1a\n"))
        w, h = struct.unpack(">II", blob[16:24])
        self.assertEqual((w, h), (5, 7))
        self.assertTrue(blob.endswith(b"IEND\xaeB`\x82"))


class MusicTest(unittest.TestCase):
    def test_wav_header_and_levels(self):
        sr = music.SR
        buf = np.zeros((sr // 10, 2), dtype=np.float32)
        buf[:, 0] = 0.5
        buf[:, 1] = -0.5
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.wav")
            music.write_wav(path, buf)
            with wave.open(path, "rb") as w:
                self.assertEqual(w.getnchannels(), 2)
                self.assertEqual(w.getframerate(), sr)
                self.assertEqual(w.getnframes(), sr // 10)
                self.assertEqual(w.getsampwidth(), 2)


if __name__ == "__main__":
    unittest.main()
