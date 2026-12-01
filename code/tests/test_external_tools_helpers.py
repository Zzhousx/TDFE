"""Unit tests for external-tool audit helpers (no external repository required)."""
import sys
import unittest
from pathlib import Path
import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from audits.external_tools import wilson_ci, _eval_order_metrics, _install_prioritization_shims


class ExternalToolsHelperTests(unittest.TestCase):
    def test_wilson_ci_bounds(self):
        lo, hi = wilson_ci(0, 100)
        self.assertAlmostEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.03699, places=4)
        lo2, hi2 = wilson_ci(100, 100)
        self.assertAlmostEqual(hi2, 1.0)
        self.assertGreater(lo2, 0.96)

    def test_eval_order_metrics_exact(self):
        order = [str(i) for i in range(10)]
        m = _eval_order_metrics(order, {"0", "1"})
        self.assertAlmostEqual(m["apfd"], 0.90, places=6)
        self.assertAlmostEqual(m["recall_10pct"], 0.50, places=6)
        self.assertAlmostEqual(m["nrecall_10pct"], 1.00, places=6)
        self.assertEqual(m["top10"], 2)

    def test_geometry_and_dtw_shims(self):
        _install_prioritization_shims()
        from utils.road_utils import calculate_curvature, calculate_road_length
        from fastdtw import fastdtw

        line = [(float(x), 0.0) for x in range(11)]
        self.assertAlmostEqual(calculate_road_length(line), 10.0, places=6)
        np.testing.assert_allclose(calculate_curvature(line), 0.0, atol=1e-9)

        angles = np.linspace(0.0, np.pi / 2.0, 20)
        arc = [(10.0 * np.cos(a), 10.0 * np.sin(a)) for a in angles]
        np.testing.assert_allclose(calculate_curvature(arc), 0.1, atol=1e-3)

        dist, _ = fastdtw(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
        self.assertAlmostEqual(dist, 0.0, places=9)


if __name__ == "__main__":
    unittest.main()
