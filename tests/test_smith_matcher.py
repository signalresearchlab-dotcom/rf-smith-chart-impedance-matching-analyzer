import unittest
from scripts.smith_chart_matcher import run_smith_impedance_matching

class TestSmithChartMatcher(unittest.TestCase):
    def test_conjugate_match_vswr_unity(self):
        rep = run_smith_impedance_matching()
        self.assertEqual(rep["matched_vswr"], 1.0)
        self.assertAlmostEqual(rep["series_inductor_nh"], 3.257, places=3)
        self.assertAlmostEqual(rep["shunt_capacitor_pf"], 1.695, places=3)
        self.assertGreaterEqual(rep["bandwidth_10db_mhz"], 1000.0)

if __name__ == "__main__":
    unittest.main()
