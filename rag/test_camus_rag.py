#!/usr/bin/env python3
"""
test_camus_rag.py — unit tests for the chat pipeline (rag/camus_rag.py and its callers).

No Ollama, network, GPU or knowledge base is touched: requests.post is patched and
sentence-transformers is never needed.

    python -m unittest discover -s rag -p "test_*.py"
"""
import ast
import contextlib
import importlib
import io
import json
import os
import sys
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, os.path.join(ROOT, "pipeline")):
    if p not in sys.path:
        sys.path.insert(0, p)

# The eval scripts load .env at import; a stub keeps the tests independent of python-dotenv.
sys.modules.setdefault("dotenv", types.SimpleNamespace(load_dotenv=lambda *a, **k: None))

import camus_rag as cr  # noqa: E402


def load_variant(name):
    """Import a fresh copy of camus_rag with CORE_VARIANT set."""
    with mock.patch.dict(os.environ, {"CORE_VARIANT": name}):
        spec = importlib.util.spec_from_file_location(f"camus_rag_{name}", os.path.join(HERE, "camus_rag.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def import_eval_memory():
    """eval_memory loads fixtures lazily in main(), so importing it touches nothing on disk."""
    import eval_memory
    return eval_memory


def fake_response(content="ok"):
    r = mock.Mock()
    r.json.return_value = {"message": {"content": content}}
    r.raise_for_status.return_value = None
    r.iter_lines.return_value = [json.dumps({"message": {"content": content}, "done": True}).encode()]
    return r


def hit(text, score, type_="fact", **kw):
    return dict(text=text, score=score, type=type_, **kw)


class GateTests(unittest.TestCase):
    def test_is_task(self):
        self.assertTrue(cr.is_task("Please analyze this letter I found."))
        self.assertTrue(cr.is_task("x" * 300))
        self.assertFalse(cr.is_task("Where were you born?"))
        self.assertFalse(cr.is_task("What was your cat called?"))

    def test_is_task_keeps_biographical_questions(self):
        for q in ("What can you tell me about Louis Germain?",
                  "What can you tell me about your mother?",
                  "Who is the author of The Plague?",
                  "What do you make of your time at Combat?"):
            with self.subTest(q=q):
                self.assertFalse(cr.is_task(q))
        for q in ("What can you tell from this letter?", "What do you make of this poem?",
                  "Guess the author of this passage."):
            with self.subTest(q=q):
                self.assertTrue(cr.is_task(q))

    def test_is_followup(self):
        self.assertTrue(cr.is_followup("and why?"))
        self.assertTrue(cr.is_followup(""))
        self.assertTrue(cr.is_followup("What about the dogs, and how they behaved around the house?"))
        self.assertFalse(cr.is_followup("Tell me about the village where you grew up as a boy."))

    def test_is_self_ref(self):
        self.assertTrue(cr.is_self_ref("What was I working on again?"))
        self.assertTrue(cr.is_self_ref("Where did we leave off?"))
        self.assertTrue(cr.is_self_ref("I'm stuck again, same as last time."))
        self.assertFalse(cr.is_self_ref("Where were you born?"))
        self.assertFalse(cr.is_self_ref("I like your novels."))
        self.assertFalse(cr.is_self_ref(""))
        self.assertFalse(cr.is_self_ref(None))


class BuildSystemTests(unittest.TestCase):
    def test_facts_shown_when_not_suppressed(self):
        s = cr.build_system([hit("UNIQUEFACT he kept a cat", 0.9)])
        self.assertIn("UNIQUEFACT", s)
        self.assertIn("Facts about your life:", s)

    def test_facts_absent_when_suppressed(self):
        # Suppression happens upstream (hits emptied); the flag must also avoid the
        # "no memory matched" disclaimer.
        s = cr.build_system([], kb_suppressed=True)
        self.assertEqual(s, cr.CORE)
        self.assertNotIn("No memory closely matched", s)

    def test_no_hits_adds_disclaimer(self):
        self.assertIn("No memory closely matched", cr.build_system([]))

    def test_confidence_tiers(self):
        self.assertIn("Possibly-related", cr.build_system([hit("f", 0.63)]))
        self.assertIn("probably NOT relevant", cr.build_system([hit("f", 0.56)]))

    def test_confidence_tiers_are_per_hit_and_strongest_first(self):
        s = cr.build_system([hit("weak", 0.56), hit("strong", 0.9), hit("mid", 0.63)])
        self.assertIn("Facts about your life:\n- strong", s)
        self.assertIn("Possibly-related memories", s)
        self.assertIn("Background that is probably NOT relevant", s)
        self.assertLess(s.index("Facts about your life:"), s.index("Possibly-related memories"))
        self.assertLess(s.index("Possibly-related memories"), s.index("Background that is probably NOT relevant"))

    def test_all_hits_same_tier_keep_one_heading(self):
        s = cr.build_system([hit("one", 0.9), hit("two", 0.8)])
        self.assertEqual(s.count("Facts about your life:"), 1)
        self.assertIn("- one\n- two", s)

    def test_views_with_quote(self):
        s = cr.build_system([hit("a view", 0.9, "view", quote="a quote")])
        self.assertIn('(your words: "a quote")', s)

    def test_identity_card_always_present(self):
        for hits, sup in (([], False), ([], True), ([hit("f", 0.9)], False), ([hit("f", 0.56)], False)):
            self.assertIn(cr._IDENTITY_CARD, cr.build_system(hits, sup))

    def test_identity_card_is_known_not_recited(self):
        # camus4/camus6 answered "do you like cats" with the whole pet roll-call: the card's
        # list rule must only fire on a request to name or list, and say not to recite.
        last = cr._IDENTITY_CARD.strip().splitlines()[-1]
        self.assertIn("never recite", last)
        self.assertIn("Only when asked to name or list", last)

    def test_identity_card_has_marriages_sartre_and_the_unnamed_arab(self):
        # camus7 denied ever having a wife, dated meeting Sartre to "1945, in Algiers" and named
        # the Arab in The Stranger "Daru" (the schoolteacher in The Guest).
        card = cr._IDENTITY_CARD
        for fact in ("Simone Hié", "Francine Faure", "Catherine and Jean", "Sartre", "1943",
                     "never named"):
            self.assertIn(fact, card)

    def test_core_variants_share_identity_card(self):
        cores = {}
        for name in ("current", "lean", "persona"):
            mod = load_variant(name)
            self.assertEqual(mod._IDENTITY_CARD, cr._IDENTITY_CARD)
            self.assertTrue(mod.CORE.endswith(mod._IDENTITY_CARD))
            cores[name] = mod.CORE
        prose = {k: v[: -len(cr._IDENTITY_CARD)] for k, v in cores.items()}
        self.assertEqual(len(set(prose.values())), 3)


class RetrievalTests(unittest.TestCase):
    def test_threshold_filter_precedes_cross_encoder_top_k(self):
        facts = [{"text": "eligible", "type": "fact"}, {"text": "weak", "type": "fact"}]
        vecs = cr.np.asarray([[0.56, 0.828493], [0.54, 0.841665]], dtype=cr.np.float32)
        ce = mock.Mock()
        ce.predict.return_value = [-10.0, 10.0]
        with mock.patch.object(cr, "embed", return_value=cr.np.asarray([1.0, 0.0], dtype=cr.np.float32)), \
             mock.patch.object(cr, "TOP_K", 1), mock.patch.object(cr, "DENSE_FLOOR", 2), \
             mock.patch.object(cr, "FUSE_K", 2):
            hits = cr.retrieve("q", facts, vecs, ce=ce)
        self.assertEqual([h["text"] for h in hits], ["eligible"])

    def test_without_cross_encoder_uses_rrf_order(self):
        facts = [{"text": "dense", "type": "fact"}, {"text": "keyword", "type": "fact"},
                 {"text": "other", "type": "fact"}]
        vecs = cr.np.asarray([[0.9, 0.43589], [0.8, 0.6], [0.7, 0.71414]], dtype=cr.np.float32)
        bm25 = mock.Mock()
        bm25.get_scores.return_value = cr.np.asarray([0.0, 2.0, 1.0])
        with mock.patch.object(cr, "embed", return_value=cr.np.asarray([1.0, 0.0], dtype=cr.np.float32)), \
             mock.patch.object(cr, "TOP_K", 2), mock.patch.object(cr, "DENSE_FLOOR", 3), \
             mock.patch.object(cr, "FUSE_K", 3):
            hits = cr.retrieve("q", facts, vecs, bm25=bm25, ce=None)
        self.assertEqual([h["text"] for h in hits], ["keyword", "dense"])

    def test_unknown_variant_exits(self):
        with self.assertRaises(SystemExit):
            load_variant("nonsense")


class ThinkFalseTests(unittest.TestCase):
    """Every /api/chat payload must carry "think": False (Gemma otherwise returns empty content)."""

    def assertThinkFalse(self, post):
        self.assertTrue(post.called, "requests.post was never called")
        for call in post.call_args_list:
            body = call.kwargs.get("json")
            self.assertIsNotNone(body)
            self.assertIs(body.get("think"), False, f"missing think:false in {call}")

    def test_stream_chat(self):
        with mock.patch.object(cr.requests, "post", return_value=fake_response("hi")) as post, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cr.stream_chat([{"role": "user", "content": "x"}]), "hi")
        self.assertThinkFalse(post)

    def test_iter_chat_yields_tokens_until_done(self):
        r = mock.Mock()
        r.raise_for_status.return_value = None
        r.iter_lines.return_value = [b'{"message":{"content":"Hel"}}', b'',
                                     b'{"message":{"content":"lo"},"done":true}',
                                     b'{"message":{"content":"X"}}']
        with mock.patch.object(cr.requests, "post", return_value=r) as post:
            self.assertEqual(list(cr.iter_chat([{"role": "user", "content": "hi"}])), ["Hel", "lo"])
        self.assertThinkFalse(post)

    def test_stream_chat_returns_joined_tokens(self):
        with mock.patch.object(cr, "iter_chat", return_value=iter(["a", "b"])), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cr.stream_chat([]), "ab")
        self.assertEqual(out.getvalue(), "camus: ab\n\n")

    def test_util_chat(self):
        with mock.patch.object(cr, "UTIL_MODEL", "some-model"), \
             mock.patch.object(cr.requests, "post", return_value=fake_response("sum")) as post:
            cr.util_chat([{"role": "user", "content": "x"}])
            cr.util_chat([{"role": "user", "content": "x"}], fmt="json", system="s")
        self.assertThinkFalse(post)

    def test_eval_camus_ask(self):
        import eval_camus as ec
        turn = types.SimpleNamespace(messages=[], opts={}, hits=[])
        with mock.patch.object(ec.cr, "build_turn", return_value=turn), \
             mock.patch.object(ec.requests, "post", return_value=fake_response("a")) as post:
            ec.ask.kb, ec.ask.bm25, ec.ask.ce = ([], None), None, None
            ec.ask(["one", "two"])
        self.assertEqual(post.call_count, 2)
        self.assertThinkFalse(post)

    def test_eval_memory_run_probe(self):
        em = import_eval_memory()
        fake_cr = types.SimpleNamespace(
            OLLAMA="http://x", GEN_MODEL="m", embed=None, MemoryCtx=lambda **k: None,
            build_turn=lambda *a, **k: types.SimpleNamespace(messages=[], opts={}, memories=[]))
        fake_mem = types.SimpleNamespace(MemoryStore=lambda *a: None, load_profile=lambda p: "")
        em.run_probe.facts = em.run_probe.vecs = em.run_probe.bm25 = em.run_probe.ce = None
        probe = dict(id="p", family="f", seed="none", turns=["hello"])
        with mock.patch.dict(sys.modules, {"memory": fake_mem}), \
             mock.patch.object(em, "seed_store", return_value=("a", "b", "c", "d")), \
             mock.patch.object(em.requests, "post", return_value=fake_response("a")) as post:
            row = em.run_probe(probe, "tmp", fake_cr)
        self.assertEqual(row["answer"], "a")
        self.assertThinkFalse(post)

    def test_camus_client_generate(self):
        import camus_client as cc
        client = cc.CamusClient.__new__(cc.CamusClient)
        with mock.patch.object(cc.requests, "post", return_value=fake_response("a")) as post:
            self.assertEqual(client._generate([{"role": "user", "content": "x"}], {}), "a")
        self.assertThinkFalse(post)

    def test_eval_camus_judge_ollama(self):
        import eval_camus as ec
        with mock.patch.object(ec.requests, "post", return_value=fake_response("{}")) as post, \
             mock.patch.object(ec, "parse_judge", side_effect=lambda text: text), \
             mock.patch.object(ec, "judge_prompt", return_value="p"):
            ec.judge_ollama("judge", {}, [], "a")
        self.assertThinkFalse(post)

    def test_eval_memory_run_probe_uses_checked_reply(self):
        em = import_eval_memory()
        checked = mock.Mock(return_value="checked")
        fake_cr = types.SimpleNamespace(
            OLLAMA="http://x", GEN_MODEL="m", embed=None, MemoryCtx=lambda **k: None,
            build_turn=lambda *a, **k: types.SimpleNamespace(messages=[], opts={}, memories=[]),
            checked_reply=checked)
        fake_mem = types.SimpleNamespace(MemoryStore=lambda *a: None, load_profile=lambda p: "")
        em.run_probe.facts = em.run_probe.vecs = em.run_probe.bm25 = em.run_probe.ce = None
        probe = dict(id="p", family="f", seed="none", turns=["where were you born?"])
        with mock.patch.dict(sys.modules, {"memory": fake_mem}), \
             mock.patch.object(em, "seed_store", return_value=("a", "b", "c", "d")):
            row = em.run_probe(probe, "tmp", fake_cr)
        self.assertEqual(row["answer"], "checked")
        checked.assert_called_once()

    def test_eval_memory_judge_ollama(self):
        em = import_eval_memory()
        fake_cr = types.SimpleNamespace(OLLAMA="http://x")
        with mock.patch.object(em.requests, "post", return_value=fake_response("{}")) as post, \
             mock.patch.object(em, "parse_judge", side_effect=lambda text: text), \
             mock.patch.object(em, "judge_prompt", return_value="p"):
            em.judge_ollama("judge", {}, [], "a", cr=fake_cr)
        self.assertThinkFalse(post)
        self.assertEqual(post.call_args.kwargs["json"].get("format"), "json")


class KeepAliveTests(unittest.TestCase):
    """CAMUS_KEEP_ALIVE -> keep_alive in generation payloads; absent when unset."""

    def test_keep_alive_in_generation_payloads(self):
        with mock.patch.object(cr, "KEEP_ALIVE", "30m"), \
                mock.patch.object(cr.requests, "post", return_value=fake_response("hi")) as post:
            list(cr.iter_chat([{"role": "user", "content": "x"}]))
            cr.chat_once([{"role": "user", "content": "x"}])
        self.assertEqual(post.call_args_list[0].kwargs["json"].get("keep_alive"), "30m")
        self.assertEqual(post.call_args_list[1].kwargs["json"].get("keep_alive"), "30m")

        with mock.patch.object(cr, "KEEP_ALIVE", None), \
                mock.patch.object(cr.requests, "post", return_value=fake_response("hi")) as post:
            list(cr.iter_chat([{"role": "user", "content": "x"}]))
            cr.chat_once([{"role": "user", "content": "x"}])
        self.assertNotIn("keep_alive", post.call_args_list[0].kwargs["json"])
        self.assertNotIn("keep_alive", post.call_args_list[1].kwargs["json"])


class HistoryTests(unittest.TestCase):
    def test_recent_user(self):
        h = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
             {"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}]
        self.assertEqual(cr.recent_user(h), "c")
        self.assertEqual(cr.recent_user(h, 2), "a c")
        self.assertEqual(cr.recent_user([]), "")
        self.assertEqual(cr.recent_user([{"role": "assistant", "content": "z"}]), "")

    def test_history_window_trimming(self):
        history = []
        for i in range(40):
            history += [{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}]
        with mock.patch.object(cr, "retrieve", return_value=[]):
            turn = cr.build_turn("Where were you born?", history, [], None)
        msgs = turn.messages
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(len(msgs), 1 + cr.HIST_WINDOW + 1)
        self.assertEqual(msgs[1], history[-cr.HIST_WINDOW])
        self.assertEqual(msgs[-2], history[-1])
        self.assertEqual(msgs[-1], {"role": "user", "content": "Where were you born?"})

    def test_summary_reaches_system_prompt_without_memory(self):
        with mock.patch.object(cr, "retrieve", return_value=[]):
            t = cr.build_turn("what did I drink?", [], [], None, summary="The user drank vodka.")
        self.assertIn("The user drank vodka.", t.messages[0]["content"])

    def test_fold_evicted_summarises_and_trims(self):
        history = []
        for i in range(cr.HIST_WINDOW // 2 + 1):
            history += [{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}]
        seen = []
        def fake_chat(msgs):
            seen.append(msgs[0]["content"])
            return "The user said u0."
        h, s = cr.fold_evicted(history, "", fake_chat)
        keep = cr.HIST_WINDOW - 2 * cr.EVICT_EXCHANGES
        self.assertEqual(h, history[-keep:])
        self.assertEqual(s, "The user said u0.")
        self.assertIn("user: u0", seen[0])

    def test_fold_evicted_summarises_once_per_batch(self):
        calls, h, s = [], [], ""
        for i in range(40):
            h = h + [{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}]
            h, s = cr.fold_evicted(h, s, lambda m: calls.append(1) or "sum")
            self.assertLessEqual(len(h), cr.HIST_WINDOW)
        self.assertEqual(len(calls), (40 - cr.HIST_WINDOW // 2 - 1) // cr.EVICT_EXCHANGES + 1)

    def test_fold_evicted_is_noop_inside_window(self):
        history = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
        h, s = cr.fold_evicted(history, "prior", lambda m: self.fail("must not summarise"))
        self.assertEqual((h, s), (history, "prior"))

    def test_fold_evicted_keeps_prior_summary_on_failure(self):
        history = [{"role": "user", "content": "u"}] * (cr.HIST_WINDOW + 2)
        def boom(msgs): raise RuntimeError("ollama down")
        with contextlib.redirect_stdout(io.StringIO()):
            h, s = cr.fold_evicted(history, "prior", boom)
        self.assertEqual(h, history)
        self.assertEqual(s, "prior")

    def test_fold_evicted_keeps_history_on_blank_summary(self):
        history = [{"role": "user", "content": "u"}] * (cr.HIST_WINDOW + 1)
        h, s = cr.fold_evicted(history, "prior", lambda msgs: "  ")
        self.assertEqual(h, history)
        self.assertEqual(s, "prior")

    def test_short_history_untrimmed_and_temperature(self):
        with mock.patch.object(cr, "retrieve", return_value=[]):
            t = cr.build_turn("Where were you born?", [], [], None)
            task = cr.build_turn("Please analyze this letter.", [], [], None)
        self.assertEqual(len(t.messages), 2)
        self.assertEqual(t.opts["temperature"], cr.TEMP_FACTUAL)
        self.assertEqual(task.opts["temperature"], cr.TEMP_TASK)
        self.assertEqual(task.hits, [])

    def test_followup_folds_previous_user_turn(self):
        history = [{"role": "user", "content": "Tell me about Cigarette"},
                   {"role": "assistant", "content": "A cat."}]
        with mock.patch.object(cr, "retrieve", return_value=[]) as ret:
            cr.build_turn("and the dogs?", history, [], None)
        self.assertEqual(ret.call_args.args[0], "Tell me about Cigarette and the dogs?")



import tempfile


class CheckedReplyTests(unittest.TestCase):
    def _turn(self, task=False, content="ctx"):
        return cr.Turn(messages=[{"role": "system", "content": content}],
                       opts={"temperature": 0.5}, hits=[], task=task)

    def _gen(self, outputs):
        calls = []

        def gen(messages, opts):
            calls.append((messages, opts))
            idx = len(calls) - 1
            if isinstance(outputs, list):
                return outputs[idx]
            return outputs

        gen.calls = calls
        return gen

    def test_ok_returns_draft(self):
        turn = self._turn()
        gen = self._gen("I wrote The Plague in 1947.")
        check = mock.Mock(return_value={"ok": True, "problem": "", "model": "beam-free"})
        with mock.patch.object(cr, "FACT_CHECK", True), mock.patch.object(cr, "FACT_CHECK_LOG", None):
            out = cr.checked_reply(turn, "when did you write The Plague?", gen, check=check)
        self.assertEqual(out, "I wrote The Plague in 1947.")
        self.assertEqual(len(gen.calls), 1)
        self.assertEqual(check.call_count, 1)

    def test_check_context_has_facts_not_views(self):
        turn = cr.Turn(messages=[{"role": "system", "content": "full prompt"}], opts={"temperature": 0.5},
                       hits=[{"type": "fact", "text": "Exile and the Kingdom came out in 1957.", "score": 0.9},
                             {"type": "view", "text": "Happiness is the aim.", "score": 0.9}])
        check = mock.Mock(return_value={"ok": True, "problem": "", "model": "beam-free"})
        with mock.patch.object(cr, "FACT_CHECK", True), mock.patch.object(cr, "FACT_CHECK_LOG", None):
            cr.checked_reply(turn, "when did Exile and the Kingdom come out?",
                             self._gen("Exile and the Kingdom came out in 1957."), check=check)
        ctx = check.call_args.args[2]
        self.assertIn("Exile and the Kingdom came out in 1957.", ctx)
        self.assertNotIn("Happiness is the aim.", ctx)
        self.assertIn(cr.CORE[:80], ctx)

    def test_check_context_has_user_memory_and_earlier_turns(self):
        turn = cr.Turn(messages=[{"role": "system", "content": "full prompt"},
                                {"role": "user", "content": "I bake."},
                                {"role": "assistant", "content": "You bake."},
                                {"role": "user", "content": "what did I say my work was?"}],
                       opts={"temperature": 0.5}, hits=[], mem_block="The user works in baking.")
        check = mock.Mock(return_value={"ok": True, "problem": "", "model": "beam-free"})
        with mock.patch.object(cr, "FACT_CHECK", True), mock.patch.object(cr, "FACT_CHECK_LOG", None), \
             mock.patch.object(cr.fact_check, "needs_fact_check", return_value=True):
            cr.checked_reply(turn, "what did I say my work was?",
                             self._gen("Baking; up at four every morning."), check=check)
        ctx = check.call_args.args[2]
        self.assertIn("NOTES ABOUT THE USER", ctx)
        self.assertIn("The user works in baking.", ctx)
        self.assertIn("USER: I bake.", ctx)
        self.assertIn("CAMUS: You bake.", ctx)

    def test_short_claiming_message_is_not_skipped(self):
        turn = self._turn()
        check = mock.Mock(return_value={"ok": True, "problem": "", "model": "beam-free"})
        with mock.patch.object(cr, "FACT_CHECK", True), mock.patch.object(cr, "FACT_CHECK_LOG", None):
            cr.checked_reply(turn, "Name your pets", self._gen("Cigarette."), check=check)
        check.assert_called_once()

    def test_flag_regenerates_once(self):
        turn = self._turn()
        gen = self._gen(["I wrote The Plague in 1950.", "retry text"])
        check = mock.Mock(return_value={"ok": False, "problem": "X is wrong", "model": "beam-free"})
        with mock.patch.object(cr, "FACT_CHECK", True), mock.patch.object(cr, "FACT_CHECK_LOG", None):
            out = cr.checked_reply(turn, "when did you write The Plague?", gen, check=check)
        self.assertEqual(out, "retry text")
        self.assertEqual(len(gen.calls), 2)
        second_msgs, second_opts = gen.calls[1]
        self.assertIn("X is wrong", second_msgs[0]["content"])
        self.assertEqual(second_opts["temperature"], cr.RETRY_TEMP)
        self.assertEqual(check.call_count, 1)

    def test_empty_retry_keeps_draft(self):
        turn = self._turn()
        gen = self._gen(["I wrote The Plague in 1950.", "  "])
        check = mock.Mock(return_value={"ok": False, "problem": "X is wrong", "model": "beam-free"})
        with mock.patch.object(cr, "FACT_CHECK", True), mock.patch.object(cr, "FACT_CHECK_LOG", None):
            out = cr.checked_reply(turn, "when did you write The Plague?", gen, check=check)
        self.assertEqual(out, "I wrote The Plague in 1950.")

    def test_skipped_returns_draft(self):
        turn = self._turn()
        gen = self._gen("I wrote The Plague in 1947.")
        check = mock.Mock(return_value={"skipped": True, "error": "x"})
        with mock.patch.object(cr, "FACT_CHECK", True), mock.patch.object(cr, "FACT_CHECK_LOG", None):
            out = cr.checked_reply(turn, "when did you write The Plague?", gen, check=check)
        self.assertEqual(out, "I wrote The Plague in 1947.")
        self.assertEqual(len(gen.calls), 1)

    def test_task_and_greeting_skip_check(self):
        # task turn
        turn = self._turn(task=True)
        gen = self._gen("draft")
        check = mock.Mock(return_value={"ok": True, "problem": "", "model": "beam-free"})
        with mock.patch.object(cr, "FACT_CHECK", True), mock.patch.object(cr, "FACT_CHECK_LOG", None):
            cr.checked_reply(turn, "how are you?", gen, check=check)
        self.assertEqual(check.call_count, 0)

        # greeting
        turn2 = self._turn()
        gen2 = self._gen("draft")
        check2 = mock.Mock(return_value={"ok": True, "problem": "", "model": "beam-free"})
        with mock.patch.object(cr, "FACT_CHECK", True), mock.patch.object(cr, "FACT_CHECK_LOG", None):
            cr.checked_reply(turn2, "hey there", gen2, check=check2)
        self.assertEqual(check2.call_count, 0)

        # pure banter skips check via claim gate
        turn3 = self._turn()
        gen3 = self._gen("Tired, mostly. The light is good.")
        check3 = mock.Mock(return_value={"ok": True, "problem": "", "model": "beam-free"})
        with mock.patch.object(cr, "FACT_CHECK", True), mock.patch.object(cr, "FACT_CHECK_LOG", None):
            cr.checked_reply(turn3, "how are you?", gen3, check=check3)
        self.assertEqual(check3.call_count, 0)

        # factual question is checked
        turn4 = self._turn()
        gen4 = self._gen("I wrote The Plague in 1947.")
        check4 = mock.Mock(return_value={"ok": True, "problem": "", "model": "beam-free"})
        with mock.patch.object(cr, "FACT_CHECK", True), mock.patch.object(cr, "FACT_CHECK_LOG", None):
            cr.checked_reply(turn4, "when did you write The Plague?", gen4, check=check4)
        self.assertEqual(check4.call_count, 1)

    def test_env_off(self):
        turn = self._turn()
        gen = self._gen("draft")
        check = mock.Mock(return_value={"ok": True, "problem": "", "model": "beam-free"})
        with mock.patch.object(cr, "FACT_CHECK", False), mock.patch.object(cr, "FACT_CHECK_LOG", None):
            out = cr.checked_reply(turn, "when did you write The Plague?", gen, check=check)
        self.assertEqual(out, "draft")
        self.assertEqual(check.call_count, 0)

    def test_log_written(self):
        turn = self._turn()
        gen = self._gen(["I wrote The Plague in 1950.", "retry text"])
        check = mock.Mock(return_value={"ok": False, "problem": "X is wrong", "model": "beam-free"})
        fd, path = tempfile.mkstemp()
        os.close(fd)
        try:
            with mock.patch.object(cr, "FACT_CHECK", True), mock.patch.object(cr, "FACT_CHECK_LOG", path):
                cr.checked_reply(turn, "when did you write The Plague?", gen, check=check)
            with open(path, encoding="utf-8") as fh:
                lines = [l for l in fh.read().splitlines() if l.strip()]
            self.assertEqual(len(lines), 1)
            obj = json.loads(lines[0])
            self.assertTrue(obj.get("retried"))
        finally:
            os.remove(path)

    def test_build_turn_sets_task(self):
        text = "analyse this passage: " + ("x" * 50)
        with mock.patch.object(cr, "retrieve", return_value=[]):
            turn = cr.build_turn(text, [], [], None)
        self.assertEqual(turn.task, cr.is_task(text))



class RouteTests(unittest.TestCase):
    def test_client_say_uses_checked_reply(self):
        import camus_client as cc
        client = cc.CamusClient.__new__(cc.CamusClient)
        client.facts, client.vecs = [], None
        client.bm25, client.ce = None, None
        client.history, client.summary = [], ""
        turn = types.SimpleNamespace(messages=[], opts={}, hits=[])
        with mock.patch.object(cc, "build_turn", return_value=turn), \
             mock.patch.object(cc.cr, "checked_reply", return_value="reply") as cr_mock, \
             mock.patch.object(cc, "fold_evicted", side_effect=lambda h, s: (h, s)):
            res = client.say("hi")
        cr_mock.assert_called_once()
        args, kwargs = cr_mock.call_args
        gen = args[2] if len(args) >= 3 else kwargs.get("generate")
        self.assertEqual(gen, client._generate)
        self.assertEqual(res["reply"], "reply")

    def test_eval_ask_uses_checked_reply(self):
        import eval_camus as ec
        turn = types.SimpleNamespace(messages=[], opts={}, hits=[])
        with mock.patch.object(ec.cr, "build_turn", return_value=turn), \
             mock.patch.object(ec.cr, "checked_reply", return_value="a") as cr_mock, \
             mock.patch.object(ec.requests, "post", return_value=fake_response("a")):
            ec.ask.kb, ec.ask.bm25, ec.ask.ce = ([], None), None, None
            ans, n_hits, history = ec.ask(["one"])
        cr_mock.assert_called_once()
        self.assertEqual(ans, "a")

    def test_cli_prints_once_when_checking(self):
        with mock.patch("sys.argv", ["camus_rag.py"]), \
             mock.patch.object(cr, "load_kb", return_value=([], None)), \
             mock.patch.object(cr, "build_bm25", return_value=None), \
             mock.patch.object(cr, "load_reranker", return_value=None), \
             mock.patch.object(cr, "retrieve", return_value=[]), \
             mock.patch.object(cr, "FACT_CHECK", True), \
             mock.patch.object(cr.fact_check, "available", return_value=True), \
             mock.patch.object(cr, "chat_once", side_effect=["draft", "retry"]) as chat_mock, \
             mock.patch.object(cr.fact_check, "check_reply", return_value={"ok": False, "problem": "x", "model": "beam-free"}), \
             mock.patch("builtins.input", side_effect=["did you write The Plague?", EOFError]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cr.main()
            out = buf.getvalue()
        self.assertEqual(out.count("camus: "), 1)
        self.assertIn("retry", out)
        self.assertNotIn("draft", out)

    def test_cli_streams_when_no_fact_check_key(self):
        with mock.patch("sys.argv", ["camus_rag.py"]), \
             mock.patch.object(cr, "load_kb", return_value=([], None)), \
             mock.patch.object(cr, "build_bm25", return_value=None), \
             mock.patch.object(cr, "load_reranker", return_value=None), \
             mock.patch.object(cr, "retrieve", return_value=[]), \
             mock.patch.object(cr, "FACT_CHECK", True), \
             mock.patch.object(cr.fact_check, "available", return_value=False), \
             mock.patch.object(cr, "iter_chat", side_effect=lambda *a, **k: iter(["streamed"])) as iter_mock, \
             mock.patch.object(cr, "chat_once") as chat_mock, \
             mock.patch("builtins.input", side_effect=["did you write The Plague?", EOFError]):
            with contextlib.redirect_stdout(io.StringIO()):
                cr.main()
        iter_mock.assert_called_once()
        chat_mock.assert_not_called()

    def test_summary_chat_keeps_gen_model_loaded_on_fallback(self):
        with mock.patch.object(cr, "SUMMARY_MODEL", cr.GEN_MODEL), \
             mock.patch.object(cr, "util_chat", return_value="sum") as util_mock:
            cr.summary_chat([{"role": "user", "content": "x"}])
        self.assertIsNone(util_mock.call_args.kwargs["keep_alive"])

        with mock.patch.object(cr, "SUMMARY_MODEL", "gemma3:4b"), \
             mock.patch.object(cr, "util_chat", return_value="sum") as util_mock:
            cr.summary_chat([{"role": "user", "content": "x"}])
        self.assertEqual(util_mock.call_args.kwargs["keep_alive"], 0)

    def test_chat_once(self):
        with mock.patch.object(cr.requests, "post", return_value=fake_response("hi")) as post:
            self.assertEqual(cr.chat_once([{"role": "user", "content": "x"}], {"temperature": 0.1}), "hi")
        body = post.call_args.kwargs["json"]
        self.assertIs(body.get("think"), False)
        self.assertEqual(body.get("stream"), False)
        self.assertEqual(body.get("options"), {"temperature": 0.1})

    def test_cli_streams_greeting_even_when_fact_check_on(self):
        with mock.patch("sys.argv", ["camus_rag.py"]), \
             mock.patch.object(cr, "load_kb", return_value=([], None)), \
             mock.patch.object(cr, "build_bm25", return_value=None), \
             mock.patch.object(cr, "load_reranker", return_value=None), \
             mock.patch.object(cr, "retrieve", return_value=[]), \
             mock.patch.object(cr, "FACT_CHECK", True), \
             mock.patch.object(cr.fact_check, "available", return_value=True), \
             mock.patch.object(cr, "iter_chat", side_effect=lambda *a, **k: iter(["Hello."])) as iter_mock, \
             mock.patch.object(cr, "chat_once") as chat_mock, \
             mock.patch("builtins.input", side_effect=["hey there", EOFError]):
            with contextlib.redirect_stdout(io.StringIO()):
                cr.main()
        iter_mock.assert_called_once()
        chat_mock.assert_not_called()

    def test_slash_commands_flag_mem_forget_help(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            fpath = os.path.join(tmp, "live_flags.jsonl")
            # /flag with no prior turn
            handled, out = cr.handle_slash_command("/flag too stiff", None, flags_path=fpath)
            self.assertTrue(handled)
            self.assertIn("no previous turn", out)
            self.assertFalse(os.path.exists(fpath))

            # /flag with prior turn writes jsonl
            last = {"user": "hi", "reply": "hello", "hits": [], "memories": [], "fact_check": {}}
            handled, out = cr.handle_slash_command("/flag too therapist", last, flags_path=fpath)
            self.assertTrue(handled)
            self.assertIn("saved", out)
            with open(fpath, encoding="utf-8") as fh:
                rows = [json.loads(l) for l in fh if l.strip()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["note"], "too therapist")
            self.assertEqual(rows[0]["reply"], "hello")

            # /mem and /forget when memory is off
            handled, out = cr.handle_slash_command("/mem", last, memctx=None)
            self.assertTrue(handled); self.assertIn("off", out)
            handled, out = cr.handle_slash_command("/forget dog", last, memctx=None)
            self.assertTrue(handled); self.assertIn("off", out)

            # /mem and /forget with mock memory context
            store = mock.Mock()
            store.rows = [{"kind": "fact", "hits": 2, "text": "User lives in Halifax."}]
            store.pending_path = os.path.join(tmp, "pending.jsonl")
            with open(store.pending_path, "w", encoding="utf-8") as fh:
                fh.write('{"text": "pending"}\n')
            store.forget.return_value = 1
            memctx = cr.MemoryCtx(store=store)
            handled, out = cr.handle_slash_command("/mem", last, memctx=memctx)
            self.assertTrue(handled); self.assertIn("1 stored, 1 pending", out); self.assertIn("Halifax", out)
            handled, out = cr.handle_slash_command("/forget Halifax", last, memctx=memctx)
            self.assertTrue(handled); self.assertIn("forgot 1 memory", out)
            store.forget.assert_called_once_with("Halifax")
            store.save.assert_called_once()

            # /help and unhandled normal input
            handled, out = cr.handle_slash_command("/help", last)
            self.assertTrue(handled); self.assertIn("/flag", out)
            self.assertEqual(cr.handle_slash_command("hello", last), (False, ""))
            self.assertEqual(cr.handle_slash_command("/unknown", last), (False, ""))


if __name__ == "__main__":
    unittest.main()
