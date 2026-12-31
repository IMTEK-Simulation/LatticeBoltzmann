"""Standalone tests for the NumPy-only serial example."""
import unittest
import numpy as np
import shear_wave_opt1 as opt1
from shear_wave_exact_reuse import ExactCollisionReuse


class ExactReuseTest(unittest.TestCase):
    def compare(self, f, reuse, omega):
        expected = f.copy()
        expected_macros = opt1.collide(expected, omega)
        actual_macros = reuse.collide(f, omega)
        self.assertEqual(expected.tobytes(), f.tobytes())
        for a, b in zip(expected_macros, actual_macros):
            self.assertEqual(a.tobytes(), b.tobytes())

    def test_identical_and_changed_inputs(self):
        for dtype in (np.float32, np.float64):
            rng = np.random.RandomState(21)
            original = np.ascontiguousarray(
                rng.uniform(0.01, 0.2, size=(9, 13, 17)).astype(dtype))
            reuse = ExactCollisionReuse(tile_size=1)
            self.compare(original.copy(), reuse, 0.3)
            self.compare(original.copy(), reuse, 0.3)
            self.assertEqual(reuse.reused_cells, 13*17)
            changed = original.copy()
            changed[3, 1, 2] += dtype(0.001)
            self.compare(changed.copy(), reuse, 0.3)
            self.assertEqual(reuse.evaluated_cells, 13*17+1)
            self.compare(changed.copy(), reuse, 0.7)
            self.assertEqual(reuse.evaluated_cells, 2*13*17+1)

    def test_streaming_loop_and_macros(self):
        rng = np.random.RandomState(12)
        for dtype in (np.float32, np.float64):
            x, y = np.mgrid[:31, :35]
            rho = np.ones((31, 35), dtype=dtype)
            vx = np.zeros_like(rho)
            vy = np.zeros_like(rho)
            vx[15:18, 16:19] = rng.uniform(-0.02, 0.02, (3, 3))
            initial = np.ascontiguousarray(opt1.equilibrium(rho, vx, vy))
            expected = initial.copy()
            actual = initial.copy()
            reuse = ExactCollisionReuse()
            for _ in range(20):
                opt1.stream(expected)
                opt1.stream(actual)
                macros = opt1.collide(expected, 0.3)
                actual_macros = reuse.collide(actual, 0.3)
                self.assertEqual(expected.tobytes(), actual.tobytes())
                for a, b in zip(macros, actual_macros):
                    self.assertEqual(a.tobytes(), b.tobytes())
            self.assertEqual(reuse.evaluated_cells + reuse.reused_cells,
                             20*31*35)

    def test_partial_edge_tiles(self):
        original = np.ones((9, 17, 19), dtype=np.float32)
        reuse = ExactCollisionReuse(tile_size=16)
        self.compare(original.copy(), reuse, 0.3)
        changed = original.copy()
        changed[3, 16, 18] += 0.01
        self.compare(changed.copy(), reuse, 0.3)
        # The 1x3 edge tile is evaluated; all other tiles are safely skipped.
        self.assertEqual(reuse.evaluated_cells, 17*19+3)
        self.assertEqual(reuse.reused_cells, 17*19-3)

    def test_caller_cannot_mutate_cached_macro(self):
        f = np.ones((9, 3, 3), dtype=np.float32)
        reuse = ExactCollisionReuse()
        a = reuse.collide(f.copy(), 0.3)
        a[0][:] = 0
        self.compare(f.copy(), reuse, 0.3)


if __name__ == "__main__":
    unittest.main()
