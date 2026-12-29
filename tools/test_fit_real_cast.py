#!/usr/bin/env python3
"""Regression tests for window-compensated local-peak F0 estimation in fit_real_cast.py."""
from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fit_real_cast as frc  # noqa: E402


class TestFitRealCastF0(unittest.TestCase):
    def test_clean_sinusoids_at_24khz(self) -> None:
        sr = 24_000
        t = np.arange(sr * 2, dtype=np.float64) / sr
        for freq in (70.0, 75.0, 110.0, 220.0, 400.0):
            x = 0.5 * np.sin(2.0 * np.pi * freq * t)
            f0_med, iqr_st, hnr = frc.estimate_f0_and_hnr(sr, x)
            self.assertAlmostEqual(f0_med, freq, delta=1.5, msg=f"freq={freq} got={f0_med}")
            self.assertLess(iqr_st, 0.25, msg=f"freq={freq} iqr_st={iqr_st}")
            self.assertGreater(hnr, 0.95, msg=f"freq={freq} hnr={hnr}")

    def test_bass_sinusoids_map_to_bass_register(self) -> None:
        sr = 24_000
        t = np.arange(sr * 2, dtype=np.float64) / sr
        for freq in (70.0, 75.0):
            x = 0.5 * np.sin(2.0 * np.pi * freq * t)
            f0_med, iqr_st, hnr = frc.estimate_f0_and_hnr(sr, x)
            centroid, tilt, hf_ratio = frc.estimate_spectrum(sr, x)
            morph = frc.acoustics_to_morph(f0_med, iqr_st, centroid, tilt, hnr, hf_ratio)
            self.assertLess(morph["register"], 0.15, msg=f"freq={freq} morph={morph}")
            self.assertEqual(morph["gender"], "male")


if __name__ == "__main__":
    unittest.main()
