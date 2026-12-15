#!/usr/bin/env python3
"""Unit tests for pipeline/build_v13.py (no Ollama, KB, or network required)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_v13 as b13  # noqa: E402


def row(**kw):
    base = dict(id="r1", category="recall", profile="", prior=[], user="what's that boat thing of mine?",
                reply="The sailboat. You were sanding the hull.",
                memories=[{"text": "The user is restoring a sailboat."}],
                messages=[{"role": "system", "content": "CORE\n- The user is restoring a sailboat."},
                          {"role": "user", "content": "what's that boat thing of mine?"}])
    return dict(base, **kw)


class BuildV13Tests(unittest.TestCase):
    def test_clean_row_passes_and_ends_on_his_reply(self):
        self.assertEqual(b13.validate([row()], eval_probes=[]), [])
        out = b13.to_row(row())
        self.assertEqual(out["messages"][-1], {"role": "assistant", "content": "The sailboat. You were sanding the hull."})
        self.assertEqual(out["kind"], "v13_recall")

    def test_memory_missing_from_the_prompt_is_an_error(self):
        bad = row(messages=[{"role": "system", "content": "CORE"}, {"role": "user", "content": "what's that boat thing of mine?"}])
        self.assertEqual(b13.validate([bad], eval_probes=[]), [("r1", "no stored memory reached the prompt")])

    def test_eval_probe_overlap_is_an_error(self):
        self.assertTrue(b13.validate([row()], eval_probes=["what's that boat thing of mine?"]))

    def test_review_sheet_shows_the_notes_and_both_lines(self):
        sheet = b13.review_sheet([row()])
        for text in ("restoring a sailboat", "**user:** what's that boat", "**him:** The sailboat."):
            self.assertIn(text, sheet)


if __name__ == "__main__":
    unittest.main()
