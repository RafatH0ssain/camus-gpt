import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import compare_runs  # noqa: E402
import tells  # noqa: E402


def T(x):
    return {"rates": {name: x for name in tells.TELL_NAMES}}


class CompareRunsTests(unittest.TestCase):
    def test_guard_catches_factuality_drop(self):
        base = {"judge": {"voice": 4.5, "factuality": 4.8, "engagement": 4.4, "composite": 4.57}, "tells": T(0.2), "fool": None}
        cand = {"judge": {"voice": 4.5, "factuality": 4.4, "engagement": 4.4, "composite": 4.43}, "tells": T(0.1), "fool": None}
        v = compare_runs.verdict(base, cand)
        self.assertFalse(v["guard_ok"]); self.assertTrue(v["humanlike_better"])

    def test_within_noise_passes(self):
        base = {"judge": {"voice": 4.5, "factuality": 4.8, "engagement": 4.4, "composite": 4.57}, "tells": T(0.2), "fool": 0.30}
        cand = {"judge": {"voice": 4.45, "factuality": 4.75, "engagement": 4.4, "composite": 4.53}, "tells": T(0.2), "fool": 0.36}
        v = compare_runs.verdict(base, cand)
        self.assertTrue(v["guard_ok"]); self.assertTrue(v["humanlike_better"])

    def test_memory_guard_catches_regression(self):
        base = {"judge": {"voice": 4.5, "factuality": 4.7, "engagement": 4.4, "composite": 4.53},
                "memory": {"voice": 3.8, "memory": 4.5, "naturalness": 4.5, "composite": 4.27},
                "tells": T(0.03), "fool": None}
        cand = {"judge": {"voice": 4.5, "factuality": 4.7, "engagement": 4.4, "composite": 4.53},
                "memory": {"voice": 3.5, "memory": 4.1, "naturalness": 3.9, "composite": 3.83},
                "tells": T(0.02), "fool": None}
        v = compare_runs.verdict(base, cand)
        self.assertFalse(v["guard_ok"])
        self.assertTrue(any("memory" in r for r in v["reasons"]))

    def test_memory_means_from_jsonl(self):
        import json, tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "memory_scores.jsonl")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"id": "a", "scores": {"voice": 4, "memory": 5, "naturalness": 3}}) + "\n")
                fh.write(json.dumps({"id": "b", "scores": {"voice": 2, "memory": 3, "naturalness": 5}}) + "\n")
            m = compare_runs.memory_means([p])
            self.assertAlmostEqual(m["voice"], 3.0)
            self.assertAlmostEqual(m["memory"], 4.0)
            self.assertAlmostEqual(m["naturalness"], 4.0)
            self.assertAlmostEqual(m["composite"], 11.0 / 3.0)

    def _write_rows(self, tmp, name, rows):
        path = os.path.join(tmp, name)
        with open(path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        return path

    def _main(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = compare_runs.main(argv)
        return rc, out.getvalue()

    def test_pairs_shared_ids_bootstrap_ci_and_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self._write_rows(tmp, "base.jsonl", [
                {"id": "a", "scores": {"voice": 1, "factuality": 1, "engagement": 1}},
                {"id": "b", "scores": {"voice": 4, "factuality": 5, "engagement": 3}},
                {"id": "c", "scores": {"voice": 3, "factuality": 3, "engagement": 3}},
            ])
            cand = self._write_rows(tmp, "cand.jsonl", [
                {"id": "b", "scores": {"voice": 5, "factuality": 4, "engagement": 4}},
                {"id": "c", "scores": {"voice": 4, "factuality": 4, "engagement": 4}},
                {"id": "d", "scores": {"voice": 1, "factuality": 1, "engagement": 1}},
            ])
            rc, out = self._main(["--base", base, "--cand", cand])
        self.assertEqual(rc, 0)
        self.assertIn("95% CI", out)
        self.assertRegex(out, r"voice\s+3\.500\s+4\.500\s+\+1\.000")
        self.assertIn("total rows 3", out)
        self.assertIn("unscored rows 0", out)
        self.assertIn("'a'", out)
        self.assertIn("'d'", out)
        lo, hi = compare_runs._bootstrap_ci([1.0, 1.0])
        self.assertAlmostEqual(lo, 1.0)
        self.assertAlmostEqual(hi, 1.0)
        lo, hi = compare_runs._bootstrap_ci([0.0, 2.0])
        self.assertLessEqual(lo, 1.0)
        self.assertGreaterEqual(hi, 1.0)

    def test_averages_repeats_within_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self._write_rows(tmp, "base.jsonl", [
                {"id": "a", "repeat": 1, "scores": {"voice": 4, "factuality": 4, "engagement": 4}},
                {"id": "a", "repeat": 2, "scores": {"voice": 2, "factuality": 2, "engagement": 2}},
            ])
            cand = self._write_rows(tmp, "cand.jsonl", [
                {"id": "a", "scores": {"voice": 4, "factuality": 4, "engagement": 4}},
            ])
            rc, out = self._main(["--base", base, "--cand", cand])
        self.assertEqual(rc, 0)
        self.assertRegex(out, r"voice\s+3\.000\s+4\.000\s+\+1\.000")

    def test_overlap_composite_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self._write_rows(tmp, "base.jsonl", [
                {"id": "b", "scores": {"voice": 4, "factuality": 4, "engagement": 4}},
                {"id": "c", "scores": {"voice": 3, "factuality": 3, "engagement": 3}},
            ])
            cand = self._write_rows(tmp, "cand.jsonl", [
                {"id": "b", "scores": {"voice": 5, "factuality": 4, "engagement": 4}},
                {"id": "c", "scores": {"voice": 4, "factuality": 4, "engagement": 4}},
            ])
            overlap = os.path.join(tmp, "overlap.json")
            with open(overlap, "w", encoding="utf-8") as fh:
                json.dump(["b"], fh)
            rc, out = self._main(["--base", base, "--cand", cand, "--overlap", overlap])
        self.assertEqual(rc, 0)
        self.assertIn("overlap composite: base 4.000 (n=1), cand 4.333 (n=1)", out)
        self.assertIn("clean composite: base 3.000 (n=1), cand 4.000 (n=1)", out)

    def test_invalid_no_shared_probes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self._write_rows(tmp, "base.jsonl", [
                {"id": "a", "scores": {"voice": 4, "factuality": 4, "engagement": 4}},
            ])
            cand = self._write_rows(tmp, "cand.jsonl", [
                {"id": "b", "scores": {"voice": 4, "factuality": 4, "engagement": 4}},
            ])
            rc, out = self._main(["--base", base, "--cand", cand])
        self.assertEqual(rc, 2)
        self.assertIn("guard_ok: INVALID (no scored shared probes)", out)

    def test_invalid_too_many_unscored_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_rows = [{"id": chr(ord("a") + i),
                          "scores": {"voice": 4, "factuality": 4, "engagement": 4}}
                         for i in range(8)]
            base_rows += [{"id": f"bad{i}", "judge_error": "x"} for i in range(2)]
            base = self._write_rows(tmp, "base.jsonl", base_rows)
            cand = self._write_rows(tmp, "cand.jsonl", base_rows[:8])
            rc, out = self._main(["--base", base, "--cand", cand])
        self.assertEqual(rc, 2)
        self.assertIn("guard_ok: INVALID", out)
        self.assertIn("unscored", out)

    def test_rows_without_id_do_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self._write_rows(tmp, "base.jsonl", [
                {"scores": {"voice": 4, "factuality": 4, "engagement": 4}},
            ])
            cand = self._write_rows(tmp, "cand.jsonl", [
                {"scores": {"voice": 4, "factuality": 4, "engagement": 4}},
            ])
            rc, out = self._main(["--base", base, "--cand", cand])
        self.assertEqual(rc, 0)
        self.assertRegex(out, r"voice\s+4\.000\s+4\.000")

    def test_memory_files_pair_on_shared_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self._write_rows(tmp, "base.jsonl", [
                {"id": "a", "scores": {"voice": 4, "factuality": 4, "engagement": 4}},
                {"id": "b", "scores": {"voice": 4, "factuality": 4, "engagement": 4}},
            ])
            cand = self._write_rows(tmp, "cand.jsonl", [
                {"id": "a", "scores": {"voice": 4, "factuality": 4, "engagement": 4}},
                {"id": "c", "scores": {"voice": 4, "factuality": 4, "engagement": 4}},
            ])
            bm = self._write_rows(tmp, "bm.jsonl", [
                {"id": "a", "scores": {"voice": 4, "memory": 5, "naturalness": 3}},
                {"id": "b", "scores": {"voice": 1, "memory": 1, "naturalness": 1}},
            ])
            cm = self._write_rows(tmp, "cm.jsonl", [
                {"id": "a", "scores": {"voice": 3, "memory": 4, "naturalness": 2}},
                {"id": "c", "scores": {"voice": 5, "memory": 5, "naturalness": 5}},
            ])
            rc, out = self._main(["--base", base, "--cand", cand,
                                  "--base-memory", bm, "--cand-memory", cm])
        self.assertEqual(rc, 0)
        self.assertRegex(out, r"mem_comp\s+4\.000\s+3\.000\s+-1\.000")


if __name__ == "__main__":
    unittest.main()
