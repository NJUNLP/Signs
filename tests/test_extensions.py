from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

from opd import cli
from opd.config import ROOT, resolve
from opd.objectives.transforms import RolloutLogProbs, TransformResult, apply_transform, resolve_transform_spec
from opd.probe import ProbeSpec, run_probe


@unittest.skipIf(np is None, "requires numpy")
class AdvantageTransformTests(unittest.TestCase):
    def setUp(self):
        self.student = np.array([[-1.0, -2.0, -0.5, -3.0, -1.5, -0.2]], dtype=np.float32)
        self.teacher = np.array([[-0.5, -3.0, -0.2, -1.0, -2.5, -0.2]], dtype=np.float32)
        self.reference = np.array([[-1.5, -1.0, -0.1, -4.0, -0.5, -0.2]], dtype=np.float32)
        self.valid = np.array([[True, True, True, True, True, False]], dtype=bool)
        self.rollout = RolloutLogProbs(
            student=self.student,
            teacher=self.teacher,
            valid_mask=self.valid,
            reference=self.reference,
            step=3,
            seed=42,
            batch_identity="test-batch",
        )

    def test_builtin_standard_sign_swap_and_probe_match_reference_contracts(self):
        std = apply_transform({"name": "standard", "params": {}}, self.rollout)
        expected_std = np.array([[0.5, -1.0, 0.3, 2.0, -1.0, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(std.advantages, expected_std)
        self.assertEqual(std.audit["loss_denominator_token_count"], 5)
        self.assertEqual(std.audit["positive_token_count"], 3)
        self.assertEqual(std.audit["negative_token_count"], 2)

        swap = apply_transform({"name": "sign_swap", "params": {}}, self.rollout)
        # Signs from teacher - student (+, -, +, +, -), magnitudes from |ref - student| (0.5, 1.0, 0.4, 1.0, 1.0)
        expected_swap = np.array([[0.5, -1.0, 0.4, 1.0, -1.0, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(swap.advantages, expected_swap)

        probe_res = apply_transform({"name": "probe", "params": {"preset": "top20-mask"}}, self.rollout)
        direct = run_probe(
            self.student, self.teacher, self.reference, self.valid,
            ProbeSpec.from_dict({"preset": "top20-mask"}),
            seed=42, step=3, batch_identity="test-batch",
        )
        np.testing.assert_allclose(probe_res.advantages, direct.coefficients)
        np.testing.assert_array_equal(probe_res.target_mask, direct.target)
        self.assertEqual(probe_res.audit["loss_denominator_token_count"], 5)

    def test_custom_example_plugins_load_and_preserve_invariants(self):
        soft = apply_transform(
            {"name": "examples.custom_transform:soft_negative_scaling", "params": {"neg_scale": 0.2}},
            self.rollout,
        )
        expected_soft = np.array([[0.5, -0.2, 0.3, 2.0, -0.2, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(soft.advantages, expected_soft)
        self.assertEqual(soft.audit["neg_scale"], 0.2)
        self.assertEqual(soft.audit["loss_denominator_token_count"], 5)

        gated = apply_transform(
            {"name": "examples.custom_transform:disagreement_margin_gate", "params": {"min_abs_gap": 0.6}},
            self.rollout,
        )
        # Disagreements are indices 0 (|ref|=0.5), 1 (|ref|=1.0), 3 (|ref|=1.0), 4 (|ref|=1.0)
        expected_gated = np.array([[0.5, 0.0, 0.3, 0.0, 0.0, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(gated.advantages, expected_gated)
        self.assertEqual(gated.audit["gated_token_count"], 3)
        self.assertEqual(gated.audit["masked_token_count"], 3)
        self.assertEqual(gated.audit["loss_denominator_token_count"], 5)

    def test_invalid_transform_specs_are_rejected(self):
        for bad in ("unknown", "no_colon_module", "bad:123", {"name": "standard", "extra": 1}):
            with self.assertRaises(ValueError):
                resolve_transform_spec(bad)

    def test_in_place_plugin_cannot_change_evidence_or_loss_denominator(self):
        def mutate(data):
            data.valid_mask[:] = True
            data.student[:] = data.teacher
            data.reference[:] = 0
            return TransformResult(np.ones_like(data.student), {"loss_denominator_token_count": 900})

        originals = [x.copy() for x in (self.student, self.reference, self.valid)]
        with patch("opd.objectives.transforms.load_transform", return_value=mutate):
            result = apply_transform({"name": "custom:mutate"}, self.rollout)
        for actual, expected in zip((self.student, self.reference, self.valid), originals, strict=True):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(result.audit["loss_denominator_token_count"], 5)
        self.assertEqual(result.advantages[0, -1], 0)


@unittest.skipIf(np is None, "requires numpy")
class DualTeacherDiagnosticsTests(unittest.TestCase):
    def test_rescoring_uses_architecture_logits_across_chunk_boundaries(self):
        import importlib.util
        if not all(importlib.util.find_spec(name) for name in ("torch", "transformers")):
            self.skipTest("requires torch and transformers")
        import torch
        from transformers import Gemma2Config, Gemma2ForCausalLM
        from opd.diagnostics.tokens import score_model

        config = Gemma2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                              num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                              head_dim=8, sliding_window=256, final_logit_softcapping=.05)
        config._attn_implementation = "eager"
        with torch.random.fork_rng():
            torch.manual_seed(7)
            model = Gemma2ForCausalLM(config).eval()
        ids = list(range(32)) * 5
        start = 123
        targets = [4] * (len(ids) - start)
        with torch.no_grad():
            logits = model(torch.tensor([ids[:-1]]), use_cache=False).logits[0, start - 1:]
        lp = logits.log_softmax(-1)
        with patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=model):
            sampled, top, query = score_model("test", [(ids, start)], "cpu", [targets])
        np.testing.assert_allclose(sampled[0], lp.gather(1, torch.tensor(ids[start:])[:, None])[:, 0], atol=1e-6)
        np.testing.assert_array_equal(top[0], lp.argmax(-1))
        np.testing.assert_allclose(query[0], lp[:, 4], atol=1e-6)
    def test_dual_teacher_summary_reports_conflict_sandwiching_and_top20(self):
        from opd.diagnostics.tokens import summarize_dual_teacher_advantages
        student = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float32)
        # Ref gaps:  +4, -3, +0.2, +0.2, +0.2, -0.2, -0.2, +0.1, +0.1, -0.1 (top-20% = indices 0, 1)
        reference = student + np.array([4.0, -3.0, 0.2, 0.2, 0.2, -0.2, -0.2, 0.1, 0.1, -0.1], dtype=np.float32)
        # Teacher:   -3, +4, +0.2, +0.2, +0.2, -0.2, -0.2, +0.1, +0.1, -0.1 (top-20% = indices 0, 1; both disagree)
        teacher = student + np.array([-3.0, 4.0, 0.2, 0.2, 0.2, -0.2, -0.2, 0.1, 0.1, -0.1], dtype=np.float32)

        diag = summarize_dual_teacher_advantages(student, teacher, reference)
        comp = diag["comparison"]
        self.assertEqual(diag["valid_token_count"], 10)
        self.assertEqual(comp["disagreement_count"], 2)
        self.assertAlmostEqual(comp["disagreement_rate"], 0.2)
        self.assertAlmostEqual(comp["probability_sandwich_rate"], 0.2)
        self.assertAlmostEqual(comp["top20_overlap_rate"], 1.0)
        self.assertAlmostEqual(comp["top20_jaccard"], 1.0)
        self.assertAlmostEqual(comp["disagreement_rate_in_ref_top20"], 1.0)
        self.assertAlmostEqual(comp["disagreement_rate_in_teacher_top20"], 1.0)

    def test_zero_gpu_rollout_npz_diagnostics(self):
        from opd.diagnostics.tokens import summarize_rollout_npz
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step_00000001.npz"
            np.savez_compressed(
                path,
                old_log_probs=np.array([[-1.0, -1.0, -1.0, -1.0, -1.0]], dtype=np.float32),
                ref_log_prob=np.array([[-0.5, -2.0, -0.8, -1.2, -0.1]], dtype=np.float32),
                base_ref_log_prob=np.array([[-1.5, -0.5, -0.7, -1.3, -0.2]], dtype=np.float32),
                response_mask=np.array([[1, 1, 1, 1, 1]], dtype=np.int32),
            )
            result = summarize_rollout_npz(path)
            self.assertEqual(result["mode"], "saved_logprobs")
            self.assertTrue(result["has_reference_teacher"])
            self.assertEqual(result["advantage_diagnostics"]["comparison"]["disagreement_count"], 2)


class ExtensionCLITests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.work = Path(self.temporary.name).resolve()
        configured = {key: value for key, value in os.environ.items() if not key.startswith('OPD_')}
        configured.update(OPD_WORK_ROOT=str(self.work), OPD_PYTHON=sys.executable,
                          OPD_GPUS='0,1,2,3,4,5,6,7', OPD_EVAL_GPU='0')
        self.env = patch.dict(os.environ, configured, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        checkout = self.work / 'checkout'
        (checkout / 'scripts').mkdir(parents=True)
        self.entrypoint = checkout / 'scripts/opd.sh'
        shutil.copyfile(ROOT / 'scripts/opd.sh', self.entrypoint)
        (checkout / 'opd').symlink_to(ROOT / 'opd', target_is_directory=True)
        (checkout / 'examples').symlink_to(ROOT / 'examples', target_is_directory=True)
        (checkout / '.env').write_text(
            f'OPD_WORK_ROOT={shlex.quote(str(self.work))}\n'
            f'OPD_PYTHON={shlex.quote(sys.executable)}\n'
            'OPD_GPUS=0,1,2,3,4,5,6,7\nOPD_EVAL_GPU=0\n'
        )

    def command(self, *args):
        result = subprocess.run(
            ['bash', str(self.entrypoint), *args],
            cwd=self.work, capture_output=True, text=True, check=True,
        )
        return json.loads(result.stdout)

    def test_importance_weight_cli_switches_and_validation(self):
        enabled = self.command('train', '--experiment', 'math-justrl', '--importance-threshold', '3.5', '--dry-run')
        self.assertEqual(enabled['setting']['importance_threshold'], 3.5)
        self.assertEqual(enabled['hydra']['algorithm.rollout_correction.rollout_is'], 'token')
        self.assertEqual(enabled['hydra']['algorithm.rollout_correction.rollout_is_threshold'], 3.5)

        disabled = self.command('train', '--experiment', 'code-default', '--no-importance-correction', '--dry-run')
        self.assertIsNone(disabled['setting']['importance_threshold'])
        self.assertIsNone(disabled['hydra']['algorithm.rollout_correction.rollout_is'])

        with self.assertRaises(ValueError):
            resolve('math-justrl', importance_threshold=5.0, disable_importance_correction=True)
        with self.assertRaises(ValueError):
            resolve('math-justrl', objective='student_topk16', importance_threshold=5.0)

    def test_observer_teacher_preserves_single_teacher_coefficients(self):
        plan = self.command(
            'train', '--experiment', 'math-7b', '--observer-teacher', 'math_teacher', '--dry-run',
        )
        self.assertEqual(plan['setting']['teacher'], 'strong_teacher')
        self.assertEqual(plan['setting']['second_teacher'], 'math_teacher')
        self.assertEqual(plan['setting']['observer_teacher'], 'math_teacher')
        self.assertEqual(plan['setting']['coefficient_sources']['sign_model'], 'strong_teacher')
        self.assertEqual(plan['setting']['coefficient_sources']['magnitude_model'], 'strong_teacher')
        self.assertEqual(plan['setting']['coefficient_sources']['observer_model'], 'math_teacher')
        self.assertIn('actor_rollout_ref.ref.model.base_model_path', plan['hydra'])
        with self.assertRaisesRegex(ValueError, 'full-vocabulary observation requires a transform'):
            resolve('math-sign-swap', objective='full_vocabulary', observer_teacher='strong_teacher')

    def test_byos_recipe_validates_fields_inherits_seed_and_allows_cli_sign_swap(self):
        custom = self.work / 'custom_seed.json'
        custom.write_text(json.dumps({
            'name': 'seeded-opd',
            'profile': 'math',
            'domain': 'custom',
            'seed': 7,
            'student': '/abs/student',
            'teacher': '/abs/teacher-a',
            'observer_teacher': '/abs/teacher-b',
            'data': '/abs/train.parquet',
            'steps': 20,
        }))
        # CLI sign swaps override observer_teacher.
        swap_plan = self.command(
            'train', '--recipe', str(custom),
            '--sign-teacher', '/abs/teacher-a',
            '--magnitude-teacher', '/abs/teacher-b',
            '--dry-run',
        )
        self.assertEqual(swap_plan['setting']['coefficient_sources'],
                         {'sign_model': '/abs/teacher-a', 'magnitude_model': '/abs/teacher-b'})
        self.assertNotIn('observer_teacher', swap_plan['setting'])
        self.assertIn('/seeded-opd/full-s7', swap_plan['output'])

        # export and evaluate inherit custom recipe seed (7) automatically.
        with patch.object(sys, 'argv', ['opd', 'export', '--recipe', str(custom), '--step', '10']), \
             patch('opd.training.checkpoint.export') as export:
            cli.main()
        self.assertEqual(export.call_args.args[0].actor,
                         self.work / 'checkpoints/seeded-opd/full-s7/global_step_10/actor')
        eval_plan = self.command(
            'evaluate', '--domain', 'math', '--recipe', str(custom), '--step', '10', '--dry-run',
        )
        self.assertIn('/seeded-opd/full-s7/step-10', eval_plan['model'])

        # Changing the ratio keeps the preset mask operation.
        probe_recipe = self.work / 'probe_recipe.json'
        probe_recipe.write_text(json.dumps({
            'name': 'probe-byos',
            'student': '/abs/s',
            'teacher': '/abs/t1',
            'observer_teacher': '/abs/t2',
            'data': '/abs/train.parquet',
            'probe': {'preset': 'top20-mask'},
        }))
        merged_probe = self.command(
            'probe', '--recipe', str(probe_recipe), '--ratio', '0.1', '--dry-run',
        )
        self.assertEqual(merged_probe['setting']['probe']['sign_operation'], 'mask')
        self.assertEqual(merged_probe['setting']['probe']['ratio'], 0.1)

        # A CLI transform replaces the recipe probe.
        tf_override = self.command(
            'train', '--recipe', str(probe_recipe),
            '--transform', 'examples.custom_transform:soft_negative_scaling', '--dry-run',
        )
        self.assertNotIn('probe', tf_override['setting'])
        self.assertEqual(tf_override['setting']['transform']['name'],
                         'examples.custom_transform:soft_negative_scaling')

        # evaluate --dry-run rejects --max-model-len <= --max-tokens upfront with exit code 2.
        bad_eval = subprocess.run(
            ['bash', str(self.entrypoint), 'evaluate', '--domain', 'math',
             '--model-key', 'reasoning_student', '--max-tokens', '2048', '--max-model-len', '2048', '--dry-run'],
            cwd=self.work, capture_output=True, text=True,
        )
        self.assertEqual(bad_eval.returncode, 2)
        self.assertIn('must exceed effective max_tokens', bad_eval.stderr)

        # Invalid numeric fields inside a custom recipe are rejected.
        base = {'student': '/abs/s', 'teacher': '/abs/t', 'data': '/abs/d.parquet'}
        for bad in (
            {**base, 'seed': -1},
            {**base, 'teacher_temperature': 0.0},
            {**base, 'save_frequency': 0},
            {**base, 'steps': 0},
            {**base, 'batch': 10, 'mini_batch': 4},
        ):
            with self.assertRaises(ValueError):
                resolve(recipe=bad)

    def test_transform_plugin_cli_dry_run_with_inline_json_and_file(self):
        inline = self.command(
            'train', '--experiment', 'math-7b',
            '--transform', 'examples.custom_transform:soft_negative_scaling',
            '--transform-config', '{"neg_scale": 0.2}',
            '--dry-run',
        )
        self.assertEqual(
            inline['setting']['transform'],
            {'name': 'examples.custom_transform:soft_negative_scaling', 'params': {'neg_scale': 0.2}},
        )

        cfg_path = self.work / 'gate.json'
        cfg_path.write_text(json.dumps({'min_abs_gap': 0.75}))
        from_file = self.command(
            'train', '--experiment', 'math-7b', '--observer-teacher', 'math_teacher',
            '--transform', 'examples.custom_transform:disagreement_margin_gate',
            '--transform-config', str(cfg_path),
            '--dry-run',
        )
        self.assertEqual(from_file['setting']['transform']['params']['min_abs_gap'], 0.75)

    def test_recipe_overrides_flow_through_training_export_and_evaluation(self):
        recipe = self.work / "override.json"
        recipe.write_text(json.dumps({"objective": "full_vocabulary", "observer_teacher": "strong_teacher",
                                      "seed": 11, "magnitude_teacher": "math_teacher"}))
        plan = self.command("train", "--recipe", str(recipe), "--sign-teacher", "strong_teacher", "--dry-run")
        self.assertEqual(plan["setting"]["coefficient_sources"],
                         {"sign_model": "strong_teacher", "magnitude_model": "math_teacher"})
        self.assertNotIn("observer_teacher", plan["setting"])
        recipe.write_text(json.dumps({"objective": "full_vocabulary", "observer_teacher": "strong_teacher",
                                      "seed": 11}))
        observed = self.command("train", "--recipe", str(recipe), "--objective", "student_topk16", "--dry-run")
        self.assertEqual(observed["setting"]["observer_teacher"], "strong_teacher")
        with patch.object(sys, "argv", ["opd", "export", "--recipe", str(recipe), "--step", "1"]), \
             patch("opd.training.checkpoint.export") as export:
            cli.main()
        evaluated = self.command("evaluate", "--recipe", str(recipe), "--domain", "math",
                                 "--step", "1", "--dry-run")
        self.assertEqual(str(export.call_args.args[0].output), evaluated["model"])
        self.assertIn("/override/full-s11/", evaluated["model"])

    def test_probe_configuration_rejects_ineffective_or_ambiguous_options(self):
        for options in ({"transform": {"name": "probe", "params": {"preset": "top20-mask"}}},
                        {"transform": "standard", "magnitude_teacher": "strong_teacher"},
                        {"importance_threshold": float("nan")}, {"disable_importance_correction": "false"},
                        {"observe_gradients": -1}, {"probe": {}, "transform": "standard"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                resolve(recipe=options)
        swap = resolve(recipe={"transform": "sign_swap", "observer_teacher": "strong_teacher"})
        self.assertEqual(swap["coefficient_sources"]["magnitude_model"], "strong_teacher")

    def test_passive_teacher_cannot_narrow_the_rollout_support(self):
        import importlib.util
        if not all(importlib.util.find_spec(name) for name in ("pyarrow", "transformers")):
            self.skipTest("requires pyarrow and transformers")
        from opd.training.train import preflight

        template = ROOT / "configs/templates/byos.json"
        plan = self.command("train", "--recipe", str(template), "--dry-run")
        for role, size in (("student", 12), ("teacher", 12), ("second_teacher", 10)):
            directory = self.work / role
            directory.mkdir()
            for name in ("tokenizer.json", "tokenizer_config.json", "dummy.safetensors"):
                (directory / name).write_text("{}")
            (directory / "config.json").write_text(json.dumps({"vocab_size": size}))
            plan["setting"]["paths"][role] = str(directory)
        tokenizer = SimpleNamespace(get_vocab=lambda: {"x": 1})
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer), \
             self.assertRaisesRegex(ValueError, "observer vocabulary"):
            preflight(plan)

    def test_byos_template_supports_train_probe_and_export(self):
        template = ROOT / 'configs/templates/byos.json'
        train_plan = self.command('train', '--recipe', str(template), '--smoke', '--steps', '2', '--dry-run')
        self.assertEqual(train_plan['setting']['experiment'], 'my-custom-opd')
        self.assertTrue(train_plan['setting']['custom_recipe'])
        self.assertEqual(train_plan['setting']['paths']['student'], '/absolute/path/to/your-student-model')
        self.assertEqual(train_plan['setting']['paths']['teacher'], '/absolute/path/to/your-teacher-a')
        self.assertEqual(train_plan['setting']['paths']['second_teacher'], '/absolute/path/to/your-teacher-b')
        self.assertEqual(train_plan['data'], '/absolute/path/to/train.parquet')
        self.assertEqual(train_plan['hydra']['trainer.experiment_name'], 'my-custom-opd')

        probe_plan = self.command('probe', '--recipe', str(template), '--preset', 'top20-mask', '--steps', '10', '--dry-run')
        self.assertEqual(probe_plan['setting']['steps'], 10)
        self.assertEqual(probe_plan['setting']['probe']['reference_teacher'], '/absolute/path/to/your-teacher-b')

        with patch.object(sys, 'argv', ['opd', 'export', '--recipe', str(template), '--step', '20']), \
             patch('opd.training.checkpoint.export') as export:
            cli.main()
        export_args = export.call_args.args[0]
        self.assertEqual(export_args.actor, self.work / 'checkpoints/my-custom-opd/full-s42/global_step_20/actor')

        eval_plan = self.command(
            'evaluate', '--domain', 'math', '--recipe', str(template), '--step', '20', '--dry-run',
        )
        self.assertEqual(eval_plan['model'], str(export_args.output))
        self.assertIn('/my-custom-opd/full-s42/evaluation/step-20/full-seed0', eval_plan['output'])

    def test_all_cli_help_subcommands_render_cleanly(self):
        for sub in (
            ['--help'], ['list', '--help'], ['doctor', '--help'], ['test', '--help'],
            ['backend', '--help'], ['sources', '--help'], ['prepare', '--help'],
            ['train', '--help'], ['probe', '--help'], ['export', '--help'], ['evaluate', '--help'],
            ['diagnose', '--help'], ['diagnose', 'gradients', '--help'], ['diagnose', 'tokens', '--help'],
            ['diagnose', 'probe-profile', '--help'], ['diagnose', 'continuation', '--help'],
        ):
            res = subprocess.run(
                ['bash', str(self.entrypoint), *sub],
                cwd=self.work, capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, f'{sub}: {res.stderr}')

    @unittest.skipIf(np is None, 'requires numpy')
    def test_diagnose_tokens_zero_gpu_cli_works_and_rejects_partial_model_args(self):
        npz_path = self.work / 'step_00000001.npz'
        np.savez_compressed(
            npz_path,
            old_log_probs=np.array([[-1.0, -1.0, -1.0, -1.0, -1.0]], dtype=np.float32),
            ref_log_prob=np.array([[-0.5, -2.0, -0.8, -1.2, -0.1]], dtype=np.float32),
            base_ref_log_prob=np.array([[-1.5, -0.5, -0.7, -1.3, -0.2]], dtype=np.float32),
            response_mask=np.array([[1, 1, 1, 1, 1]], dtype=np.int32),
        )
        report = self.command('diagnose', 'tokens', '--rollouts', str(npz_path))
        self.assertEqual(report['mode'], 'saved_logprobs')
        self.assertEqual(report['advantage_diagnostics']['comparison']['disagreement_count'], 2)

        bad = subprocess.run(
            ['bash', str(self.entrypoint), 'diagnose', 'tokens', '--rollouts', str(npz_path), '--student', '/tmp/s'],
            cwd=self.work, capture_output=True, text=True,
        )
        self.assertEqual(bad.returncode, 2)


if __name__ == '__main__':
    unittest.main()
