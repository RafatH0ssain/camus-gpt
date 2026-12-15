#!/usr/bin/env python3
"""Unit tests for rag/eval_memory.py (no network, KB or Ollama)."""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import dotenv  # noqa: F401
except ImportError:
    sys.modules["dotenv"] = types.SimpleNamespace(load_dotenv=lambda *a, **k: None)

import eval_memory as em  # noqa: E402

ORIGINAL_13_SHA256 = "b9d46ee7cd0d29f18f306679850a3b8187ad064ba3cd9ebfaf096f957147bd87"


class EvalMemoryTests(unittest.TestCase):
    def tearDown(self):
        em.SEED = []
        em.PROFILE = ""

    def test_seed_sets_are_built_in_and_fictional(self):
        self.assertEqual(set(em.SEED_SETS), {"bees", "app", "moved"})
        texts = {k: [s["text"] for s in v] for k, v in em.SEED_SETS.items()}
        self.assertIn("The user is named Nora.", texts["bees"])
        self.assertIn("The user is raising three hives of bees behind the house.", texts["bees"])
        self.assertIn("The user was last trying to stop the weakest hive from swarming.", texts["bees"])
        self.assertIn("The user is building a budgeting app for phones.", texts["app"])
        self.assertIn("The user was last fixing a crash when the app syncs.", texts["app"])
        self.assertEqual(texts["moved"], ["The user is named Nora.",
                                          "The user used to live in Porto.",
                                          "The user now lives in Bergen."])

    def test_seed_store_uses_the_runtime_update_check(self):
        # As in the live chat: "now lives in Bergen" replaces "used to live in Porto".
        seen = []
        vecs = {"Nora": [1, 0], "Porto": [0, 1], "Bergen": [0.6, 0.8]}

        def embed(text, prefix=""):
            import numpy as np
            return np.array(next(v for k, v in vecs.items() if k in text), dtype="float32")

        def relate(old, new):
            seen.append((old, new))
            return "UPDATE"

        with tempfile.TemporaryDirectory() as tmp:
            mem_p = em.seed_store(tmp, "moved", embed, relate)[0]
            with open(mem_p, encoding="utf-8") as fh:
                texts = [json.loads(line)["text"] for line in fh]
        self.assertEqual(seen, [("The user used to live in Porto.", "The user now lives in Bergen.")])
        self.assertIn("The user now lives in Bergen.", texts)

    def test_seed_store_accepts_named_sets(self):
        added = []

        class FakeStore:
            def __init__(self, embed_fn, mem_p, vec_p, pen_p):
                pass

            def add(self, text, kind, session=None, cue=None):
                added.append((text, kind, cue))

            def save(self):
                pass

        fake_mem = types.SimpleNamespace(MemoryStore=FakeStore)
        em.SEED = [{"text": "fixture row", "kind": "fact", "cue": "fixture cue"}]
        with mock.patch.dict(sys.modules, {"memory": fake_mem}), \
             tempfile.TemporaryDirectory() as tmp:
            for which, count in (("bees", 4), ("app", 4), ("moved", 3),
                                 ("full", 1), ("empty", 0)):
                added.clear()
                em.seed_store(tmp, which, None)
                self.assertEqual(len(added), count, which)
                if which == "moved":
                    self.assertEqual(sorted(t for t, _, _ in added),
                                     sorted(["The user is named Nora.",
                                             "The user used to live in Porto.",
                                             "The user now lives in Bergen."]))

    def test_fixtures_are_the_committed_fictional_ones(self):
        # The judge is an outside service: the run must never read a personal, untracked file.
        self.assertEqual(os.path.basename(em.FIXTURES), "memory_fixtures.example.json")
        fx = em.load_fixtures(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(em.__file__))),
                                           "memory_fixtures.example.json"))
        kinds = {m["kind"]: m["text"] for m in fx["seed"]}
        self.assertIn("retrieval precision", kinds["thread"])   # what rc_thread and fr_conflate ask about
        self.assertIn("retrieval layer", " ".join(m["text"] for m in fx["seed"]))

    def test_existing_13_probes_unchanged(self):
        rendered = em._render_probes("Ada", "Lisbon")
        self.assertEqual(len(rendered[:13]), 13)
        digest = hashlib.sha256(
            json.dumps(rendered[:13], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        self.assertEqual(digest, ORIGINAL_13_SHA256,
                         "existing memory probes changed: old runs would no longer be comparable")

    def test_paired_probe_templates(self):
        by_id = {p["id"]: p for p in em._render_probes("Ada", "Lisbon")}
        for pid in ("bees_project", "app_project",
                    "bees_thread", "app_thread",
                    "bees_indirect", "app_indirect",
                    "bees_conflate", "app_conflate", "mv_city"):
            self.assertIn(pid, by_id)
            self.assertEqual(by_id[pid]["family"], "paired", pid)
            self.assertFalse(by_id[pid]["profile"], pid)
        self.assertEqual(by_id["bees_project"]["seed"], "bees")
        self.assertEqual(by_id["app_project"]["seed"], "app")
        self.assertEqual(by_id["bees_project"]["turns"], ["what was I working on again?"])
        self.assertEqual(by_id["bees_project"]["turns"], by_id["app_project"]["turns"])
        self.assertEqual(by_id["bees_thread"]["turns"], by_id["app_thread"]["turns"])
        self.assertEqual(by_id["bees_indirect"]["turns"], by_id["app_indirect"]["turns"])
        self.assertEqual(by_id["mv_city"]["seed"], "moved")
        self.assertEqual(by_id["mv_city"]["turns"], ["what city do I live in now?"])

    def test_judge_prompt_shows_probes_own_seed_set(self):
        em.SEED = [{"text": "FIXTURE_ONLY", "kind": "fact", "cue": "x"}]
        em.PROFILE = "PROFILE_ONLY"
        base = dict(family="paired", profile=False, turns=["q"], expect="e", forbid="f")
        bees = em.judge_prompt(dict(base, id="x", seed="bees"), [], "a")
        self.assertIn("three hives of bees", bees)
        self.assertNotIn("FIXTURE_ONLY", bees)
        app = em.judge_prompt(dict(base, id="y", seed="app"), [], "a")
        self.assertIn("budgeting app for phones", app)
        self.assertNotIn("three hives", app)
        moved = em.judge_prompt(dict(base, id="z", seed="moved"), [], "a")
        self.assertIn("Porto", moved)
        self.assertIn("Bergen", moved)
        self.assertNotIn("FIXTURE_ONLY", moved)
        full = em.judge_prompt(dict(base, id="f", seed="full"), [], "a")
        self.assertIn("FIXTURE_ONLY", full)
        empty = em.judge_prompt(dict(base, id="e", seed="empty"), [], "a")
        self.assertIn("NOTHING", empty)
        # A profile is what the user said earlier: "you told me" is then true, not invented.
        prof = em.judge_prompt(dict(base, id="p", seed="empty", profile=True), [], "a")
        self.assertNotIn("NOTHING", prof)
        self.assertIn("told Camus earlier", prof)

    def _fake_cr(self):
        return types.SimpleNamespace(
            OLLAMA="http://x", GEN_MODEL="m", embed=None, MemoryCtx=lambda **k: None,
            checked_reply=lambda turn, user, gen: "answer",
            build_turn=lambda *a, **k: types.SimpleNamespace(messages=[], opts={}, memories=[]))

    def test_run_probe_retries_judge_exceptions(self):
        em.run_probe.facts = em.run_probe.vecs = em.run_probe.bm25 = em.run_probe.ce = None
        probe = dict(id="p", family="paired", seed="none", turns=["hello"])
        scores = {"voice": 4, "memory": 5, "naturalness": 3, "rationale": "ok"}
        judge = mock.Mock(side_effect=[KeyError("memory"), KeyError("memory"), scores])
        fake_mem = types.SimpleNamespace(MemoryStore=lambda *a: None, load_profile=lambda p: "")
        with mock.patch.dict(sys.modules, {"memory": fake_mem}), \
             mock.patch.object(em, "seed_store", return_value=("a", "b", "c", "d")):
            row = em.run_probe(probe, "tmp", self._fake_cr(), judge)
        self.assertEqual(judge.call_count, 3)
        self.assertEqual(row.get("scores"), scores)
        self.assertNotIn("judge_error", row)

    def test_run_probe_records_error_after_three_failures(self):
        em.run_probe.facts = em.run_probe.vecs = em.run_probe.bm25 = em.run_probe.ce = None
        probe = dict(id="p", family="paired", seed="none", turns=["hello"])
        judge = mock.Mock(side_effect=KeyError("memory"))
        fake_mem = types.SimpleNamespace(MemoryStore=lambda *a: None, load_profile=lambda p: "")
        with mock.patch.dict(sys.modules, {"memory": fake_mem}), \
             mock.patch.object(em, "seed_store", return_value=("a", "b", "c", "d")):
            row = em.run_probe(probe, "tmp", self._fake_cr(), judge)
        self.assertEqual(judge.call_count, 3)
        self.assertIn("judge_error", row)
        self.assertNotIn("scores", row)

    def test_run_probe_does_not_retry_system_exit(self):
        em.run_probe.facts = em.run_probe.vecs = em.run_probe.bm25 = em.run_probe.ce = None
        probe = dict(id="p", family="paired", seed="none", turns=["hello"])
        judge = mock.Mock(side_effect=SystemExit("cap"))
        fake_mem = types.SimpleNamespace(MemoryStore=lambda *a: None, load_profile=lambda p: "")
        with mock.patch.dict(sys.modules, {"memory": fake_mem}), \
             mock.patch.object(em, "seed_store", return_value=("a", "b", "c", "d")):
            with self.assertRaises(SystemExit):
                em.run_probe(probe, "tmp", self._fake_cr(), judge)
        self.assertEqual(judge.call_count, 1)

    def _row(self, probe, judge_fn=None):
        return dict(id=probe["id"], family=probe["family"], seed=probe["seed"],
                    profile=False, turns=probe["turns"], answer="a",
                    recalled=[], n_recalled=0)

    def test_main_repeats_and_paired_family(self):
        import camus_rag as cr

        def fake_init(path=em.FIXTURES):
            em.PROBES[:] = [
                dict(id="p1", family="paired", seed="bees", profile=False,
                     turns=["q1"], expect="e", forbid="f"),
                dict(id="p2", family="paired", seed="app", profile=False,
                     turns=["q2"], expect="e", forbid="f"),
            ]
            return {}

        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(em, "init_fixtures", side_effect=fake_init), \
             mock.patch.object(em, "run_probe", side_effect=lambda p, *a, **k: self._row(p)), \
             mock.patch.object(em, "git_commit", return_value="abc"), \
             mock.patch.object(cr, "load_kb", return_value=([], [])), \
             mock.patch.object(cr, "build_bm25", return_value=None), \
             mock.patch.object(cr, "load_reranker", return_value=None), \
             mock.patch.dict(sys.modules, {"camus_rag": cr}):
            with mock.patch.object(sys, "argv",
                                   ["eval_memory.py", "--judge", "none", "--family", "paired",
                                    "--out-dir", tmp, "--repeats", "2"]), \
                 contextlib.redirect_stdout(io.StringIO()):
                rc = em.main()
            self.assertIn(rc, (0, None))
            with open(os.path.join(tmp, "memory_scores.jsonl"), encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            self.assertEqual(len(rows), 4)
            self.assertEqual([(r["id"], r["repeat"]) for r in rows],
                             [("p1", 1), ("p2", 1), ("p1", 2), ("p2", 2)])
            self.assertTrue(os.path.exists(os.path.join(tmp, "memory_report.md")))

    def test_main_flushes_rows_and_writes_report_on_crash(self):
        import camus_rag as cr

        def fake_init(path=em.FIXTURES):
            em.PROBES[:] = [
                dict(id="p1", family="paired", seed="bees", profile=False,
                     turns=["q1"], expect="e", forbid="f"),
                dict(id="p2", family="paired", seed="app", profile=False,
                     turns=["q2"], expect="e", forbid="f"),
            ]
            return {}

        calls = []

        def flaky(probe, tmpdir, cr_, judge_fn=None):
            calls.append(probe["id"])
            if len(calls) == 2:
                raise RuntimeError("boom")
            return self._row(probe)

        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(em, "init_fixtures", side_effect=fake_init), \
             mock.patch.object(em, "run_probe", side_effect=flaky), \
             mock.patch.object(em, "git_commit", return_value="abc"), \
             mock.patch.object(cr, "load_kb", return_value=([], [])), \
             mock.patch.object(cr, "build_bm25", return_value=None), \
             mock.patch.object(cr, "load_reranker", return_value=None), \
             mock.patch.dict(sys.modules, {"camus_rag": cr}):
            with mock.patch.object(sys, "argv",
                                   ["eval_memory.py", "--judge", "none", "--out-dir", tmp]), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    em.main()
            with open(os.path.join(tmp, "memory_scores.jsonl"), encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            self.assertEqual([r["id"] for r in rows], ["p1"])
            self.assertTrue(os.path.exists(os.path.join(tmp, "memory_report.md")))


if __name__ == "__main__":
    unittest.main()
