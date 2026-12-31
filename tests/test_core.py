"""اختبارات أساسية بدون شبكة وبدون أي مفاتيح — تشغيل: python3 -m unittest discover -s tests"""
import json
import os
import re
import shutil
import subprocess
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


class CapitalGrowthTest(unittest.TestCase):
    """نمو رأس المال في index.html: الإيداعات والسحوبات ما تنحسب ربحًا."""

    def test_growth_excludes_net_flows(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node غير مثبت")
        with open(os.path.join(os.path.dirname(__file__), "..", "index.html"),
                  encoding="utf-8") as fh:
            html = fh.read()
        fns = []
        for name in ("netFlows", "capGrowth"):
            m = re.search(r"function %s\(.*?(?=\nfunction |\nconst |\nlet )" % name,
                          html, re.S)
            self.assertIsNotNone(m, name)
            fns.append(m.group(0))
        js = "\n".join(fns) + """
const cases = [
  capGrowth(110000, 100000, netFlows([])),
  capGrowth(120000, 100000, netFlows([{type:"in",amt_sar:10000}])),
  capGrowth(100000, 100000, netFlows([{type:"out",amt_sar:10000}])),
  capGrowth(50000, 0, 0),
];
console.log(JSON.stringify(cases));"""
        out = subprocess.run([node, "-e", js], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        plain, dep, wd, nobase = json.loads(out.stdout)
        self.assertEqual(plain["gr"], 10000)
        self.assertAlmostEqual(plain["gp"], 10)
        self.assertEqual(dep["gr"], 10000)          # الإيداع مو ربح
        self.assertAlmostEqual(dep["gp"], 10000 / 110000 * 100)
        self.assertEqual(wd["gr"], 10000)           # السحب مو خسارة
        self.assertAlmostEqual(wd["gp"], 10000 / 90000 * 100)
        self.assertIsNone(nobase["gr"])


if __name__ == "__main__":
    unittest.main()
