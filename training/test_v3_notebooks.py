"""Static checks on the v3 (Gemma 4) notebooks.

These are the mistakes that cannot be caught by reading the diff, because they are
silent: a wrong base model id, a chat template applied without thinking disabled, a
response mask that spans the prompt instead of the reply. None of them raise at import
time — they just quietly train the wrong thing. A notebook is a script that only runs
on Colab, so the checks that CAN run locally run here instead.

Run:
    python3 -m unittest discover -s training -p "test_v3_notebooks.py"
    python3 training/test_v3_notebooks.py
"""

import ast
import json
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))

NOTEBOOKS = [
    "CamusGPT_Phase1_VoiceSFT_Gemma4.ipynb",
    "CamusGPT_Phase2_SFT_Gemma4.ipynb",
    "CamusGPT_Export_GGUF_Gemma4.ipynb",
]

# The older architecture's chat markup and base-model id. None may appear anywhere in
# a v3 notebook: a single leftover "<start_of_turn>" is enough to mis-mask the loss.
FORBIDDEN = ["<start_of_turn>", "<end_of_turn>", "gemma-3"]

# Gemma 4 turned these on: the base id, the loader its model card uses, thinking
# disabled at render time, and the model-turn marker the mask is anchored on.
# The turn markers are raw strings: what a notebook has to contain is the literal
# source text "<|turn>model\n" (backslash + n), not a real newline.
REQUIRED = [
    "gemma-4-12b-it",
    "FastModel",
    "enable_thinking=False",
    r"<|turn>model\n",
]


def load(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return json.load(f)


def cell_text(nb):
    return "".join("".join(c.get("source", [])) for c in nb["cells"])


class TestV3Notebooks(unittest.TestCase):
    def test_every_notebook_exists(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name):
                self.assertTrue(os.path.exists(os.path.join(HERE, name)),
                                f"{name} is missing")

    def test_parses_as_json(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name):
                nb = load(name)
                self.assertIsInstance(nb, dict)
                self.assertEqual(nb.get("nbformat"), 4)
                self.assertIn("cells", nb)
                self.assertTrue(nb["cells"], f"{name} has no cells")

    def test_outputs_and_execution_counts_cleared(self):
        """A committed notebook with stale outputs misleads the next reader: they look
        like a successful run of code that has since changed."""
        for name in NOTEBOOKS:
            nb = load(name)
            with self.subTest(notebook=name):
                for i, cell in enumerate(nb["cells"]):
                    if cell["cell_type"] == "code":
                        self.assertEqual(cell.get("outputs", []), [],
                                         f"{name} cell {i} still has outputs")
                        self.assertIsNone(cell.get("execution_count"),
                                          f"{name} cell {i} still has an execution_count")
                    else:
                        self.assertNotIn("outputs", cell,
                                         f"{name} cell {i} is not code but has outputs")

    def test_required_gemma4_markers_present(self):
        for name in NOTEBOOKS:
            text = cell_text(load(name))
            for needle in REQUIRED:
                with self.subTest(notebook=name, needle=needle):
                    self.assertIn(needle, text,
                                  f"{name} does not mention {needle!r}")

    def test_no_legacy_chat_markup(self):
        for name in NOTEBOOKS:
            text = cell_text(load(name))
            for needle in FORBIDDEN:
                with self.subTest(notebook=name, needle=needle):
                    self.assertNotIn(needle, text,
                                     f"{name} still mentions {needle!r}")

    def test_end_of_turn_token_retargeted(self):
        """The mask is anchored on the model-turn marker; the generation stop token is
        the separate '<turn|>'. If one is renamed, the other must be too."""
        for name in NOTEBOOKS:
            text = cell_text(load(name))
            with self.subTest(notebook=name):
                self.assertIn("<turn|>", text, f"{name} does not use the Gemma 4 EOT token")

    def test_tokenizer_unwrap_kept(self):
        """Unsloth may return a wrapper; the plain tokenizer underneath is the one whose
        decode()/convert_tokens_to_ids() speak Gemma 4 markup."""
        for name in NOTEBOOKS:
            text = cell_text(load(name))
            with self.subTest(notebook=name):
                if "convert_tokens_to_ids" in text or "decode(" in text:
                    self.assertIn('getattr(tokenizer, "tokenizer", tokenizer)', text,
                                  f"{name} uses the tokenizer without unwrapping it")

    def test_training_notebooks_probe_token_type_ids(self):
        """Gemma 3 needed zero-filled token_type_ids; that was architecture-specific.
        The wrapper must be conditional, not unconditional."""
        for name in NOTEBOOKS[:2]:
            text = cell_text(load(name))
            with self.subTest(notebook=name):
                self.assertIn("token_type_ids", text)
                self.assertIn("TOKEN_TYPE_IDS_PATH", text,
                              f"{name} does not report which token_type_ids path it took")
                self.assertIn('if "token_type_ids" not in str(e)', text,
                              f"{name} installs the wrapper without checking the error")

    def test_training_notebooks_keep_trainer_settings(self):
        """TRL/accelerate concerns, not architecture ones: do not lose them in a port."""
        for name in NOTEBOOKS[:2]:
            text = cell_text(load(name))
            for needle in ("average_tokens_across_devices = False",
                           "remove_unused_columns",
                           "train_on_responses_only"):
                with self.subTest(notebook=name, needle=needle):
                    self.assertIn(needle, text, f"{name} lost {needle!r}")

    def test_training_notebooks_check_thought_channel(self):
        for name in NOTEBOOKS[:2]:
            text = cell_text(load(name))
            with self.subTest(notebook=name):
                self.assertIn("assert_no_thoughts", text,
                              f"{name} never checks for a thought channel")
                self.assertIn("<|channel>thought", text)

    def test_training_notebooks_read_the_shared_corpus(self):
        """The per-corpus loading is gone; the two runs are selected by one variable."""
        p1 = cell_text(load(NOTEBOOKS[0]))
        with self.subTest(notebook=NOTEBOOKS[0]):
            self.assertIn('PHASE1_CORPUS = "v4"', p1)
            self.assertIn('PHASE1_CORPUS in ("new", "old", "v4")', p1)
            self.assertIn("phase1_{PHASE1_CORPUS}.jsonl", p1)
            self.assertIn("data_v3", p1)
            # the adapter folder name has to carry the corpus, or the two runs collide
            self.assertIn("camus3_voice_lora_{PHASE1_CORPUS}", p1)
            for old in ("camus_sft.jsonl", "camus_conversational.jsonl"):
                self.assertNotIn(old, p1, f"{NOTEBOOKS[0]} still loads {old} directly")

        p2 = cell_text(load(NOTEBOOKS[1]))
        with self.subTest(notebook=NOTEBOOKS[1]):
            self.assertIn("data_v3/{PHASE2_SET}.jsonl", p2)
            self.assertIn('man["sets"][PHASE2_SET]', p2)
            # each Phase 2 set writes its own guardrail adapter, so a retrain never
            # overwrites the adapter behind an earlier model
            self.assertIn('{"phase2": "", "phase2_v4": "_v4", "phase2_v5": "_v5", "phase2_v6": "_v6", "phase2_v7": "_v7", "phase2_v8": "_v8", "phase2_v9": "_v9", "phase2_v10": "_v10", "phase2_v11": "_v11", "phase2_v12": "_v12", "phase2_v13": "_v13"}[PHASE2_SET]', p2)
            self.assertIn("LORA_R = 16", p2)
            self.assertIn("CHECK 2b", p2)
            self.assertLess(p2.index("model.save_pretrained(GUARD_ADAPTER)"), p2.index("CHECK 2b"))
            self.assertLess(p2.index("CHECK 2b"), p2.index("PatchDPOTrainer()"))
            for old in ("camus_refusals.jsonl", "camus_epistemic.jsonl",
                        "camus_analysis.jsonl", "camus_multiturn.jsonl",
                        "camus_phase3.jsonl"):
                self.assertNotIn(old, p2, f"{NOTEBOOKS[1]} still loads {old} directly")

    def test_phase2_v13_selected_and_suffix_mapped(self):
        p2 = cell_text(load(NOTEBOOKS[1]))
        self.assertIn('PHASE2_SET = os.environ.get("PHASE2_SET", "phase2_v13")', p2)
        self.assertIn('"phase2_v13": "_v13"', p2)
        ex = cell_text(load(NOTEBOOKS[2]))
        self.assertIn('PHASE2_SET = os.environ.get("PHASE2_SET", "phase2_v13")', ex)
        self.assertIn('USE_DPO = os.environ.get("USE_DPO", "0") == "1"', ex)
        self.assertIn('"phase2_v13": "camus13"', ex)
        self.assertIn('"phase2_v13": "_v13"', ex)

    def test_drive_mount_is_guarded_in_phase2_and_export(self):
        for name in NOTEBOOKS[1:]:
            text = cell_text(load(name))
            with self.subTest(notebook=name):
                self.assertIn('if not os.path.exists("/content/drive/MyDrive"):', text)
                self.assertIn('    drive.mount("/content/drive")', text)
                self.assertNotIn('from google.colab import drive\ndrive.mount("/content/drive")', text)

    def test_phase2_recipe_is_hashed_into_checkpoints_and_drives_sftconfig(self):
        p2 = cell_text(load(NOTEBOOKS[1]))
        for key in ("lora_r", "lora_alpha", "use_rslora", "lora_dropout",
                    "learning_rate", "scheduler", "warmup_steps", "weight_decay",
                    "epochs", "batch", "grad_accum", "neftune_noise_alpha",
                    "max_grad_norm", "optim", "max_seq", "seed"):
            with self.subTest(key=key):
                self.assertIn(f'"{key}":', p2)
        self.assertIn('"max_grad_norm": 1.0', p2)
        self.assertIn('RECIPE_SHA = hashlib.sha256(json.dumps(RECIPE, sort_keys=True).encode("utf-8")).hexdigest()[:8]', p2)
        self.assertIn('CKPT_DIR = f"{DRIVE}/checkpoints/phase2_{CORPUS_SHA}_{PHASE1_CORPUS}_{P1_SHA}_{RECIPE_SHA}"', p2)
        self.assertIn('print("RECIPE:", RECIPE)', p2)
        self.assertLess(p2.index("RECIPE = {"), p2.index("trainer = SFTTrainer("))
        for assignment in (
                'max_seq_length = RECIPE["max_seq"]',
                'per_device_train_batch_size = RECIPE["batch"]',
                'gradient_accumulation_steps = RECIPE["grad_accum"]',
                'warmup_steps = RECIPE["warmup_steps"]',
                'num_train_epochs = RECIPE["epochs"]',
                'learning_rate = RECIPE["learning_rate"]',
                'lr_scheduler_type = RECIPE["scheduler"]',
                'weight_decay = RECIPE["weight_decay"]',
                'optim = RECIPE["optim"]',
                'neftune_noise_alpha = RECIPE["neftune_noise_alpha"]',
                'max_grad_norm = RECIPE["max_grad_norm"]',
                'seed = RECIPE["seed"]'):
            with self.subTest(assignment=assignment):
                self.assertIn(assignment, p2)

    def test_phase2_resume_is_explicit(self):
        p2 = cell_text(load(NOTEBOOKS[1]))
        self.assertIn('RESUME = os.environ.get("RESUME", "0") == "1"', p2)
        self.assertIn("if ckpt and not RESUME:", p2)
        self.assertIn("Set RESUME=1", p2)
        self.assertIn("delete the folder", p2)
        self.assertIn("resume_from_checkpoint=ckpt or False", p2)

    def test_phase2_persists_train_log_and_refuses_overwrite(self):
        p2 = cell_text(load(NOTEBOOKS[1]))
        self.assertIn('if os.path.exists(f"{GUARD_ADAPTER}/adapter_model.safetensors") and os.environ.get("OVERWRITE") != "1":', p2)
        self.assertIn("train_log.json", p2)
        for entry in ('"RECIPE": RECIPE', '"CORPUS_SHA": CORPUS_SHA',
                      '"P1_SHA": P1_SHA', '"log_history": trainer.state.log_history'):
            with self.subTest(entry=entry):
                self.assertIn(entry, p2)
        for pkg in ("torch", "transformers", "trl", "peft", "unsloth"):
            with self.subTest(package=pkg):
                self.assertIn(f'"{pkg}": {pkg}.__version__', p2)
        self.assertLess(p2.index("model.save_pretrained(GUARD_ADAPTER)"),
                        p2.index("train_log.json"))

    def test_phase2_dpo_is_opt_in_and_sft_fallback_sets_default_adapter(self):
        p2 = cell_text(load(NOTEBOOKS[1]))
        self.assertIn('DPO_SET     = os.environ.get("DPO_SET") or None', p2)
        self.assertIn("camus13 is SFT-only; DPO has to beat its own SFT checkpoint first.", p2)
        self.assertIn('else:\n    model.set_adapter("default")\n    print("DPO skipped', p2)

    def test_dpo_pass_uses_the_sft_adapter_as_reference_and_export_follows_it(self):
        p2 = cell_text(load(NOTEBOOKS[1]))
        self.assertIn('DPO_ADAPTER = GUARD_ADAPTER + "_dpo"', p2)
        # the frozen reference is the SFT adapter loaded a second time, not the bare base
        # named "ref": TRL 1.x picks that adapter up as the reference by itself
        self.assertIn('model.load_adapter(GUARD_ADAPTER, adapter_name="ref"', p2)
        self.assertIn('ref_adapter_name = "ref"', p2)
        self.assertIn("rpo_alpha", p2)
        self.assertIn('loss_type = ["sigmoid", "sft"]', p2)
        # DPO runs after the SFT adapter is saved and before the behavioural gate
        self.assertLess(p2.index("model.save_pretrained(GUARD_ADAPTER)"), p2.index("PatchDPOTrainer()"))
        self.assertLess(p2.index("PatchDPOTrainer()"), p2.index("CHECK 3"))
        ex = cell_text(load(NOTEBOOKS[2]))
        self.assertIn('+ ("_dpo" if USE_DPO else "")', ex)

    def test_training_notebooks_keep_system_role_separate(self):
        """Gemma 4 has a native system role. A system message must not be pasted onto
        the front of the first user turn any more."""
        for name in NOTEBOOKS[:2]:
            text = cell_text(load(name))
            with self.subTest(notebook=name):
                self.assertIn("<|turn>system", text,
                              f"{name} never renders a system turn")

    def test_adapter_is_saved_before_the_behavioural_gate(self):
        """The gate is a manual read. Persisting first means a run that fails the gate
        still leaves a diagnosable adapter instead of a discarded one."""
        for name in NOTEBOOKS[:2]:
            nb = load(name)
            save_at, gate_at = None, None
            for i, cell in enumerate(nb["cells"]):
                if cell["cell_type"] != "code":
                    continue
                text = "".join(cell["source"])
                if save_at is None and "save_pretrained(" in text and "merged" not in text:
                    save_at = i
                if gate_at is None and ("CHECK 3" in text or "behavioural GATE" in text):
                    gate_at = i
            with self.subTest(notebook=name):
                self.assertIsNotNone(save_at, f"{name} never persists the adapter")
                self.assertIsNotNone(gate_at, f"{name} has no behavioural gate")
                self.assertLess(save_at, gate_at,
                                f"{name} runs its behavioural gate before saving")

    def test_notebooks_report_wall_clock_and_point_at_the_roadmap(self):
        """No Gemma-3 run time is recorded anywhere in this repo, which is why the time
        estimate in docs/gemma4_assessment.md is a range. Do not repeat that."""
        for name in NOTEBOOKS:
            text = cell_text(load(name))
            with self.subTest(notebook=name):
                self.assertIn("T0 = time.time()", text)
                self.assertIn("time.time() - T0", text)
                self.assertIn("docs/ROADMAP.md", text)

    def test_export_notebook_uses_the_gguf4_ggml_path(self):
        text = cell_text(load(NOTEBOOKS[2]))
        for needle in ("convert_hf_to_gguf.py", "llama-quantize", "q4_k_m",
                       "camus3-12b.Q4_K_M.gguf", "RENDERER gemma4", "PARSER gemma4"):
            with self.subTest(needle=needle):
                self.assertIn(needle, text, f"export notebook lost {needle!r}")
        self.assertIn("mmproj", text,
                      "export notebook does not mention the projector it does not need")

    def test_no_notebook_uses_unsloth_merged_save(self):
        """save_pretrained_merged reported success on this Gemma 4 base while writing the
        base weights unchanged. Comments explaining why are fine; calls are not."""
        for name in NOTEBOOKS:
            nb = load(name)
            for i, cell in enumerate(nb["cells"]):
                if cell["cell_type"] == "code":
                    with self.subTest(notebook=name, cell=i):
                        self.assertNotIn(".save_pretrained_merged(", "".join(cell["source"]))

    def test_export_notebook_proves_the_merge_changed_the_model(self):
        text = cell_text(load(NOTEBOOKS[2]))
        for needle in ("merge_and_unload", "delta > 0", "wrapped > 300",
                       "same == 0", "identical to base"):
            with self.subTest(needle=needle):
                self.assertIn(needle, text, f"export notebook lost {needle!r}")

    def test_phase2_setup_cell_merges_with_peft(self):
        nb = load(NOTEBOOKS[1])
        cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        setup = [c for c in cells if "Rebuild merged Phase-1" in c]
        self.assertEqual(len(setup), 1, "expected exactly one Phase 2 setup cell")
        text = setup[0]
        for needle in ("merge_and_unload", "PeftModel.from_pretrained", "uninstall -y -q torchao",
                       "architectures[0]", "torch.bfloat16", "wrapped > 300", "delta > 0",
                       "language_model.layers[0].self_attn.q_proj.weight",
                       "load_in_4bit=True", "FastModel.get_peft_model"):
            with self.subTest(needle=needle):
                self.assertIn(needle, text)
        self.assertLess(text.index("merge_and_unload"), text.index("FastModel.get_peft_model"))

    def test_no_dataset_columns_are_concatenated(self):
        """Recent `datasets` returns a Column for ds["text"], and Column + Column raises
        TypeError mid-run on Colab. Wrap each side in list() first."""
        import re
        for name in NOTEBOOKS[:2]:
            with self.subTest(notebook=name):
                self.assertIsNone(re.search(r'_ds\["\w+"\]\s*\+', cell_text(load(name))))

    def test_code_cells_parse(self):
        """Colab is the only place these run, so a syntax error would surface mid-session.
        Magics and shell escapes are not Python; blank them out before parsing."""
        for name in NOTEBOOKS:
            nb = load(name)
            for i, cell in enumerate(nb["cells"]):
                if cell["cell_type"] != "code":
                    continue
                code = "".join(
                    "pass\n" if l.lstrip().startswith(("!", "%")) else l
                    for l in "".join(cell["source"]).splitlines(keepends=True))
                with self.subTest(notebook=name, cell=i):
                    ast.parse(code)


    def test_variant_switch_present_in_all_three_notebooks(self):
        for name in NOTEBOOKS:
            text = cell_text(load(name))
            with self.subTest(notebook=name):
                self.assertIn('VARIANT = "it"', text,
                              f"{name} does not default VARIANT to it")
                self.assertIn("VARIANT", text)
                self.assertIn("unsloth/gemma-4-12b-it", text)
                self.assertIn("unsloth/gemma-4-12b", text)
                self.assertIn('_raw', text)
                self.assertIn("raw tokenizer lacks the Gemma 4 turn markers; do not train",
                              text)
        ex = cell_text(load(NOTEBOOKS[2]))
        self.assertIn('MODEL_TAG = MODEL_TAG.replace("-sft", "") + "b"', ex,
                      "export notebook does not name the raw variant <tag>b (camus10b, camus11b)")

if __name__ == "__main__":
    unittest.main(verbosity=2)
