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


class ModelHonestyTest(unittest.TestCase):
    """v117: قياس نظيف، أهداف ATR، ثلاثي، EV بعد التكاليف، dedup، تقارير فرص صادقة."""

    def test_split_days_no_leakage(self):
        import datetime
        import ml
        days = [(datetime.date(2026, 1, 1) + datetime.timedelta(days=i)).isoformat()
                for i in range(200)]
        folds, hold = ml.split_days(days)
        self.assertEqual(hold, days[-ml.HOLDOUT_DAYS])
        self.assertEqual(len(folds), 3)
        for tune_from, val_from, val_to in folds:
            self.assertLess(tune_from, val_from)
            self.assertLess(val_from, val_to)
            self.assertLessEqual(val_to, hold)  # القياس ما يلمس المحجوب
        self.assertEqual([f[1] for f in folds], sorted(f[1] for f in folds))

    def test_tri_probabilities_sum_to_one(self):
        import learn
        import ml
        import numpy as np
        pt, ps, pn = learn.normalize_tri(0.9, 0.8)  # نموذجان قديمان متناقضان
        self.assertAlmostEqual(pt + ps + pn, 1.0)
        P = ml.apply_temperature(np.array([[0.1, 0.7, 0.2], [0.3, 0.3, 0.4]]), 2.0)
        self.assertTrue(np.allclose(P.sum(1), 1.0))

    def test_atr_targets_scale_with_volatility(self):
        import learn
        calm = learn.target_distances(100.0, 0.10)
        wild = learn.target_distances(100.0, 0.40)
        self.assertLess(calm[1]["c"], wild[1]["c"])
        cheap = learn.target_distances(20.0, 0.10)
        pricey = learn.target_distances(500.0, 0.10)
        self.assertLessEqual(pricey[2]["pct"], 0.8)   # مقيدة كنسبة من السعر
        self.assertGreaterEqual(cheap[0]["pct"], 0.08)

    def test_expected_value_after_costs(self):
        import learn
        ev = learn.expected_value(0.6, 0.2, 30, 70, 140.0)
        self.assertEqual(ev["ev"], 4.0)
        self.assertLess(ev["ev_net"], ev["ev"])
        self.assertAlmostEqual(ev["cost"], 5.6)  # 0.04% من 140$

    def test_team_dedup(self):
        import ml
        all_ix, is_team = ml.dedup_team([1, 2, 3], [2, 4, 4])
        self.assertEqual(all_ix, [1, 2, 3, 4])
        self.assertEqual(is_team.tolist(), [False, True, False, True])

    def _ind(self, bars):
        return {"open": [b[0] for b in bars], "high": [b[1] for b in bars],
                "low": [b[2] for b in bars], "close": [b[3] for b in bars],
                "t": [b[4] for b in bars]}

    def test_outcome_same_candle_stop_first_and_costs(self):
        import history
        bars = [(100, 100, 100, 100, "2026-12-30 09:30"),
                (100, 101, 99, 100, "2026-12-30 09:31")]  # هدف ووقف بنفس الشمعة
        r, _, ret = history.outcome(self._ind(bars), 0, tgt=0.5, stp=0.5)
        self.assertIs(r, False)                       # محافظ: الوقف أول
        self.assertAlmostEqual(ret, -0.5 - history.COST_PCT)

    def test_outcome_entry_next_open_and_day_boundary(self):
        import history
        bars = [(100, 100, 100, 100, "2026-12-30 15:59"),
                (110, 111, 109, 110, "2026-12-31 09:30")]  # قفزة اليوم التالي ما تنحسب
        r, _, _ = history.outcome(self._ind(bars), 0, tgt=0.5, stp=0.5)
        self.assertIsNone(r)
        bars2 = [(100, 100, 100, 100, "2026-12-30 09:30"),
                 (102, 102.6, 101.9, 102.5, "2026-12-30 09:31")]
        r2, _, ret2 = history.outcome(self._ind(bars2), 0, tgt=0.5, stp=0.5)
        self.assertIs(r2, True)                       # الدخول 102 لا إغلاق الإشارة 100
        self.assertAlmostEqual(ret2, 0.5 - history.COST_PCT)

    def test_occurrences_no_overlap(self):
        import history
        ind = indicators.compute_scalp(candles([100.0 + (i % 3) for i in range(200)]))
        for key in ("pullback", "lower_band", "breakout"):
            idx = history.occurrences(ind, key)
            gaps = [b - a for a, b in zip(idx, idx[1:])]
            self.assertTrue(all(g >= history.HORIZON for g in gaps), key)
