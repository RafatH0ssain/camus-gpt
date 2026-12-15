#!/usr/bin/env python3
import os, sys, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import judge_opencode as jz
import fact_check as fc
from unittest import mock
TWO = ("first-model", "mimo-v2.6-flash")   # fallback tests need a backup model


class FactCheckTests(unittest.TestCase):
    def test_ok_passthrough(self):
        def fake(model, system, prompt):
            return '{"ok": true, "problem": ""}'
        r = fc.check_reply("u", "d", "c", judge=fake)
        self.assertTrue(r["ok"])
        self.assertEqual(r["model"], "mimo-v2.6-flash")

    def test_flag_parsed(self):
        def fake(model, system, prompt):
            return '```json\n{"ok": false, "problem": "Nuptials is not posthumous"}\n```'
        r = fc.check_reply("u", "d", "c", judge=fake)
        self.assertFalse(r["ok"])
        self.assertIn("Nuptials", r["problem"])

    @mock.patch.object(fc, "CHECK_MODELS", TWO)
    def test_unparseable_falls_to_backup(self):
        calls = []

        def fake(model, system, prompt):
            calls.append(model)
            if model == "first-model":
                return "looks fine"
            return '{"ok": true, "problem": ""}'

        r = fc.check_reply("u", "d", "c", judge=fake)
        self.assertEqual(r["model"], "mimo-v2.6-flash")
        self.assertEqual(calls, list(fc.CHECK_MODELS))

    @mock.patch.object(fc, "CHECK_MODELS", TWO)
    def test_non_bool_ok_falls_to_backup(self):
        def fake(model, system, prompt):
            return '{"problem": "x"}' if model == "first-model" else '{"ok": "false", "problem": ""}'
        r = fc.check_reply("u", "d", "c", judge=fake)
        self.assertTrue(r["skipped"])

    def test_missing_key_skips(self):
        def fake(model, system, prompt):
            raise SystemExit("no OpenCode key")
        r = fc.check_reply("u", "d", "c", judge=fake)
        self.assertTrue(r["skipped"])

    def test_system_ignores_views(self):
        self.assertIn("views", fc.CHECK_SYSTEM.lower())
        self.assertIn("never flag", fc.CHECK_SYSTEM.lower())

    def test_system_says_claims_about_the_user_cannot_be_checked(self):
        self.assertIn("CONTEXT says nothing about the USER", fc.CHECK_SYSTEM)
        self.assertNotIn("Notes and earlier turns", fc.CHECK_SYSTEM)

    def test_all_models_fail_returns_draft(self):
        def fake(model, system, prompt):
            raise RuntimeError("boom")

        r = fc.check_reply("u", "d", "c", judge=fake)
        self.assertTrue(r["skipped"])

    def test_usage_cap_skips_immediately(self):
        calls = []

        def fake(model, system, prompt):
            calls.append(model)
            raise jz.UsageCapReached("cap")

        r = fc.check_reply("u", "d", "c", judge=fake)
        self.assertTrue(r["skipped"])
        self.assertEqual(len(calls), 1)

    def test_prompt_carries_inputs(self):
        seen = {}

        def fake(model, system, prompt):
            seen["prompt"] = prompt
            return '{"ok": true, "problem": ""}'

        fc.check_reply("hello user", "draft reply", "ctx passage", judge=fake)
        p = seen["prompt"]
        self.assertIn("hello user", p)
        self.assertIn("draft reply", p)
        self.assertIn("ctx passage", p)

    def test_default_judge_uses_live_deadline_and_single_attempt(self):
        from unittest import mock
        with mock.patch.object(fc.jz, "judge", return_value='{"ok": true, "problem": ""}') as j:
            r = fc.check_reply("u", "d", "c")
        self.assertTrue(r["ok"])
        self.assertEqual(j.call_args.kwargs["deadline"], fc.CHECK_DEADLINE)
        self.assertEqual(j.call_args.kwargs["attempts"], fc.CHECK_ATTEMPTS)

    def test_claim_gate_skips_banter_and_catches_factual_claims(self):
        from unittest import mock
        with mock.patch.object(fc, "CHECK_ALWAYS", False):
            # Pure banter / reflection: skip
            self.assertFalse(fc.needs_fact_check("how are you today?", "Tired, mostly. The light is good."))
            self.assertFalse(fc.needs_fact_check("rough week at work", "Then sit down and catch your breath."))
            self.assertFalse(fc.needs_fact_check("what did I say my work was?", "Baking, and the four o'clock start."))
            # Biographical / attribution / dates / proper nouns / curated facts: check
            self.assertTrue(fc.needs_fact_check("name your posthumous works", "A Happy Death and The First Man."))
            self.assertTrue(fc.needs_fact_check("You never kept animals, did you?", "No, I didn't keep any."))
            self.assertTrue(fc.needs_fact_check("tell me about him", "I met Sartre in 1943."))
            self.assertTrue(fc.needs_fact_check("is this yours?", "No, that line is not mine."))
            self.assertTrue(fc.needs_fact_check(
                "did you say this?", "I do not think so.",
                hits=[{"type": "fact", "source": "curated (verified)", "score": 0.70, "text": "misattributed"}]))

    def test_claim_gate_always_override(self):
        from unittest import mock
        with mock.patch.object(fc, "CHECK_ALWAYS", True):
            self.assertTrue(fc.needs_fact_check("how are you?", "Fine."))


if __name__ == "__main__":
    unittest.main()
