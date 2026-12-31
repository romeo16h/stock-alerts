"""اختبارات أساسية بدون شبكة وبدون أي مفاتيح — تشغيل: python3 -m unittest discover -s tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import history
import indicators
import research
import strategies


def candles(closes, day="2026-12-30"):
    return [{"t": f"{day} 09:{30 + i:02d}", "open": c, "high": c + 0.1,
             "low": c - 0.1, "close": c, "volume": 1000} for i, c in enumerate(closes)]


class IndicatorsTest(unittest.TestCase):
    def test_rsi_flat_is_neutral(self):
        self.assertEqual(indicators.rsi([10.0] * 30)[-1], 50)

    def test_rsi_all_gains_is_100(self):
        self.assertEqual(indicators.rsi([float(i) for i in range(30)])[-1], 100)

    def test_vwap_resets_each_day(self):
        bars = candles([10.0, 20.0]) + candles([30.0], day="2026-12-31")
        self.assertEqual(indicators.vwap(bars)[-1], 30.0)

    def test_compute_scalp_carries_timestamps(self):
        ind = indicators.compute_scalp(candles([10.0] * 25))
        self.assertEqual(len(ind["t"]), 25)


class StrategiesTest(unittest.TestCase):
    def setUp(self):
        self.ind = indicators.compute_scalp(candles([100.0 + (i % 3) for i in range(40)]))

    def test_no_wraparound_at_start(self):
        for i in (0, 1, 4):
            self.assertIsNone(strategies.scan(self.ind, i))
        self.assertIsNone(strategies.exit_hint(self.ind, -1))
        self.assertFalse(research.range_bounce(self.ind, 1))


class HistoryTest(unittest.TestCase):
    def test_outcome_stops_at_day_boundary(self):
        bars = candles([100.0] * 5) + candles([110.0] * 5, day="2026-12-31")
        ind = indicators.compute_scalp(bars)
        result, _, _ = history.outcome(ind, 4, tgt=1.0, stp=1.0, horizon=5)
        self.assertIsNone(result)  # هدف اليوم التالي ما ينحسب نجاحًا لإشارة اليوم

    def test_bucket_of(self):
        self.assertEqual(history.bucket_of("2026-12-30 09:45"), "open")
        self.assertIsNone(history.bucket_of("bad"))


class CryptoTest(unittest.TestCase):
    def test_roundtrip(self):
        try:
            import crypto_box
            box = crypto_box.encrypt({"x": "سرّي"}, "test-password")
        except ModuleNotFoundError:
            self.skipTest("cryptography غير مثبتة محليًا")
        self.assertTrue(crypto_box.is_enc(box))
        self.assertEqual(crypto_box.decrypt(box, "test-password"), {"x": "سرّي"})
        with self.assertRaises(Exception):
            crypto_box.decrypt(box, "wrong-password")


if __name__ == "__main__":
    unittest.main()
