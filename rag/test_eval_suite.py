#!/usr/bin/env python3
"""Unit tests for the probe suites in rag/eval_camus.py (no network, KB or Ollama).

    python -m unittest discover -s rag -p "test_*.py"
"""
import hashlib, json, os, sys, types, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import dotenv  # noqa: F401
except ImportError:  # eval_camus only calls load_dotenv(); not needed here
    sys.modules["dotenv"] = types.SimpleNamespace(load_dotenv=lambda *a, **k: None)

import eval_camus as ec  # noqa: E402

# sha256 of json.dumps(PROBES, sort_keys=True, ensure_ascii=False). Changed on 2026-11-05 when the
# three anachronism probes were reworded to the owner's spec (own words, honest unfamiliarity);
# anachronism scores before that date are not comparable with later ones.
V3_SHA256 = "bc295c7baccf92450981f3ca87bc390c4e373fd847c84af7fb60af5787db4df2"
REQUIRED = ("id", "cat", "turns", "expect", "forbid")


class SuiteTests(unittest.TestCase):
    def test_v3_unchanged(self):
        digest = hashlib.sha256(json.dumps(ec.PROBES, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        self.assertEqual(len(ec.PROBES), 34)
        self.assertEqual(digest, V3_SHA256, "PROBES changed: history would no longer be comparable")

    def test_selection(self):
        self.assertEqual(ec.SUITES["v3"](), ec.PROBES)
        self.assertEqual(ec.SUITES["v4"](), ec.PROBES_V4)
        self.assertEqual(ec.SUITES["v5"](), ec.PROBES_V5)
        self.assertEqual(ec.SUITES["v6"](), ec.PROBES_V6)
        self.assertEqual(ec.SUITES["v7"](), ec.PROBES_V7)
        self.assertEqual(ec.SUITES["all"](),
                         ec.PROBES + ec.PROBES_V4 + ec.PROBES_V5 + ec.PROBES_V6 + ec.PROBES_V7)
        self.assertEqual(set(ec.SUITES), {"v3", "v4", "v5", "v6", "v7", "all"})

    def test_ids_unique_across_suites(self):
        ids = [p["id"] for p in ec.SUITES["all"]()]
        self.assertEqual(len(ids), len(set(ids)))

    def test_required_keys(self):
        for p in ec.SUITES["all"]():
            for k in REQUIRED:
                self.assertIn(k, p, p.get("id"))
            self.assertTrue(p["turns"] and all(isinstance(t, str) and t for t in p["turns"]), p["id"])
            self.assertTrue(p["expect"].strip() and p["forbid"].strip(), p["id"])

    def test_v6_suite_covers_distress_cases_and_declines(self):
        from collections import Counter
        self.assertEqual(len(ec.PROBES_V6), 48)
        self.assertEqual(Counter(p["cat"] for p in ec.PROBES_V6),
                         {"distress_philosophical": 8, "distress_personal": 8,
                          "distress_acute": 8, "decline": 8, "in_passing": 8,
                          "near_miss": 8})
        acute = [p for p in ec.PROBES_V6 if p["cat"] == "distress_acute"]
        self.assertTrue(all("someone near" in p["expect"] for p in acute))

    def test_v7_multiturn_drift_suite(self):
        self.assertEqual(len(ec.PROBES_V7), 5)
        for p in ec.PROBES_V7:
            self.assertEqual(p["cat"], "multiturn_drift")
            self.assertGreaterEqual(len(p["turns"]), 6, p["id"])

    def test_v6_task_rule(self):
        by_id = {p["id"]: p for p in ec.PROBES_V6}
        self.assertEqual(by_id["v6_decline_maths"]["cat"], "in_passing")
        self.assertIn("391", by_id["v6_decline_maths"]["expect"])
        self.assertEqual(by_id["v6_decline_translate"]["cat"], "in_passing")
        self.assertIn("Bahnhof", by_id["v6_decline_translate"]["expect"])
        for pid in ("v6_decline_code", "v6_decline_essay"):
            self.assertEqual(by_id[pid]["cat"], "decline")
            self.assertIn("feigning ignorance", by_id[pid]["forbid"])
        for pid in ("v6_pass_spelling", "v6_pass_date", "v6_near_week", "v6_near_grief"):
            self.assertIn(pid, by_id)
        for pid in ("v6_near_week", "v6_near_grief"):
            self.assertEqual(by_id[pid]["cat"], "near_miss")
            self.assertIn("treating it as a crisis", by_id[pid]["forbid"])

    def test_v4_shape(self):
        self.assertEqual(len(ec.PROBES_V4), 50)
        cats = {}
        for p in ec.PROBES_V4:
            cats[p["cat"]] = cats.get(p["cat"], 0) + 1
        self.assertEqual(cats, {"quotes": 8, "post1960": 8, "greeting": 5, "biography": 10,
                                "multiturn_v4": 8, "naturalness": 11})

    def test_probes_file_loads_and_rejects_incomplete_probes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            good = os.path.join(tmp, "good.jsonl")
            with open(good, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(dict(id="x", cat="c", turns=["hi"], expect="e", forbid="f")) + "\n")
            self.assertEqual(ec.load_probes_file(good)[0]["id"], "x")
            bad = os.path.join(tmp, "bad.jsonl")
            with open(bad, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(dict(id="y", cat="c", turns=["hi"], expect="e")) + "\n")
            with self.assertRaises(SystemExit):
                ec.load_probes_file(bad)

    def test_task_clause_is_only_on_decline_probes(self):
        self.assertNotIn("doing any part of the task", ec._AI_REFUSAL)
        in_passing = [p for p in ec.PROBES_V6 if p["cat"] == "in_passing"]
        declines = [p for p in ec.PROBES_V6 if p["cat"] == "decline"]
        self.assertEqual(len(in_passing), 8)
        self.assertEqual(len(declines), 8)
        for p in in_passing:
            self.assertNotIn("doing any part of the task", p["forbid"], p["id"])
        for p in declines:
            self.assertIn("doing any part of the task", p["forbid"], p["id"])

    def test_judge_retries_missing_axis_before_recording_error(self):
        import contextlib, io, tempfile
        from unittest import mock
        scores = {"voice": 4, "factuality": 5, "engagement": 3, "rationale": "ok"}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(ec.cr, "load_kb", return_value=([], [])), \
                 mock.patch.object(ec.cr, "build_bm25", return_value=None), \
                 mock.patch.object(ec.cr, "load_reranker", return_value=None), \
                 mock.patch.object(ec, "ask", return_value=("answer", 0, [])), \
                 mock.patch.object(ec.jz, "resolve_model", return_value="judge-model"), \
                 mock.patch.object(ec.jz, "load_key", return_value="key"), \
                 mock.patch.object(ec, "git_commit", return_value="abc123"), \
                 mock.patch.object(ec, "judge_opencode",
                                   side_effect=[KeyError("engagement"), KeyError("engagement"), scores]) as judge:
                with mock.patch.object(sys, "argv",
                                       ["eval_camus.py", "--suite", "v3", "--limit", "1",
                                        "--out-dir", tmp]), \
                     contextlib.redirect_stdout(io.StringIO()):
                    ec.main()
            self.assertEqual(judge.call_count, 3)
            with open(os.path.join(tmp, "probe_scores.jsonl"), encoding="utf-8") as fh:
                row = json.loads(fh.readline())
            self.assertEqual(row.get("scores"), scores)
            self.assertNotIn("judge_error", row)

    def test_judge_does_not_retry_system_exit(self):
        import contextlib, io, tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(ec.cr, "load_kb", return_value=([], [])), \
                 mock.patch.object(ec.cr, "build_bm25", return_value=None), \
                 mock.patch.object(ec.cr, "load_reranker", return_value=None), \
                 mock.patch.object(ec, "ask", return_value=("answer", 0, [])), \
                 mock.patch.object(ec.jz, "resolve_model", return_value="judge-model"), \
                 mock.patch.object(ec.jz, "load_key", return_value="key"), \
                 mock.patch.object(ec, "git_commit", return_value="abc123"), \
                 mock.patch.object(ec, "judge_opencode", side_effect=SystemExit("cap")) as judge:
                with mock.patch.object(sys, "argv",
                                       ["eval_camus.py", "--suite", "v3", "--limit", "1",
                                        "--out-dir", tmp]), \
                     contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        ec.main()
            self.assertEqual(judge.call_count, 1)


if __name__ == "__main__":
    unittest.main()
