import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import ModuleType, SimpleNamespace

from opd import cli
from opd.config import ROOT, workspace_paths
from opd.training.environment import package_errors
from opd.data.snapshots import _download_one
from opd.training.train import preflight, require_model_metadata


class WorkspaceCommandTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.work = Path(self.temporary.name).resolve()
        configured = {key: value for key, value in os.environ.items() if not key.startswith('OPD_')}
        configured.update(OPD_WORK_ROOT=str(self.work), OPD_PYTHON=sys.executable,
                          OPD_GPUS='0,1,2,3,4,5,6,7', OPD_EVAL_GPU='3')
        self.env = patch.dict(os.environ, configured, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        checkout = self.work / 'checkout'
        (checkout / 'scripts').mkdir(parents=True)
        self.entrypoint = checkout / 'scripts/opd.sh'
        shutil.copyfile(ROOT / 'scripts/opd.sh', self.entrypoint)
        (checkout / 'opd').symlink_to(ROOT / 'opd', target_is_directory=True)
        (checkout / '.env').write_text(
            f'OPD_WORK_ROOT={shlex.quote(str(self.work))}\n'
            f'OPD_PYTHON={shlex.quote(sys.executable)}\n'
            'OPD_GPUS=0,1,2,3,4,5,6,7\nOPD_EVAL_GPU=3\n')

    def command(self, *args):
        result = subprocess.run(['bash', str(self.entrypoint), *args],
                                cwd=self.work, capture_output=True, text=True, check=True)
        return json.loads(result.stdout)

    def preview(self, *args):
        result = subprocess.run(['bash', str(self.entrypoint), *args, '--preview'],
                                cwd=self.work, capture_output=True, text=True, check=True)
        self.assertFalse((self.work / 'runs').exists())
        self.assertFalse((self.work / 'checkpoints').exists())
        return result.stdout

    def test_preview_uses_the_resolved_probe_and_creates_no_run(self):
        args = ('probe', '--experiment', 'math-7b', '--preset', 'top20-mask')
        plan = self.command(*args, '--dry-run')
        preview = self.preview(*args)
        for role in ('student', 'teacher', 'second_teacher'):
            self.assertIn(plan['setting'][role], preview)
        for field in ('data', 'output', 'checkpoints'):
            self.assertIn(plan[field], preview)
        self.assertIn('20%', preview)
        self.assertIn('disagreement', preview)
        changed = self.preview(*args, '--ratio', '0.1', '--magnitude-operation', 'original', '--smoke')
        self.assertIn('10%', changed)
        self.assertIn('original magnitudes', changed)
        self.assertIn('2 steps', changed)

    def test_preview_distinguishes_sign_swaps_observers_and_global_probes(self):
        swap = self.preview('train', '--experiment', 'math-sign-swap', '--objective', 'student_topk16',
                            '--sign-teacher', 'math_teacher', '--magnitude-teacher', 'strong_teacher')
        self.assertRegex(swap, r'Signs .*math_teacher')
        self.assertRegex(swap, r'Magnitude .*strong_teacher')
        self.assertIn('64 prompts per mini-batch  |  optimizer updates/step: 1', swap)
        gradient = self.preview('train', '--experiment', 'math-sign-swap', '--objective',
                                'sampled_token_k1', '--observe-gradients', '4096')
        self.assertIn('16 prompts per mini-batch  |  optimizer updates/step: 4', gradient)
        observed = self.preview('train', '--recipe', str(ROOT / 'configs/templates/byos.json'))
        self.assertRegex(observed, r'Observer .*your-teacher-b')
        baseline = self.preview('probe', '--experiment', 'math-7b', '--preset', 'fixed-magnitude')
        self.assertNotIn('Selection', baseline)
        self.assertIn('fixed magnitude 1', baseline)

    def test_livecodebench_hands_the_saved_generations_to_the_scorer(self):
        from opd.eval import code as evaluate_code, runner as evaluate

        question = SimpleNamespace(question_id='q1')
        answer = SimpleNamespace(text='response', token_ids=[7], finish_reason='stop')
        args = SimpleNamespace(runtime=self.work, asset_root=self.work, output=self.work,
                               model=self.work / 'model', seed=0, smoke=True)

        def aggregate(release, problems, sample_path, scoring, lcb):
            self.assertEqual(sample_path, self.work / 'generations.jsonl')
            self.assertEqual(scoring.n_samples, 3)
            self.assertEqual(evaluate_code.existing_question_samples(sample_path)['q1'],
                             {0: 'response', 1: 'response', 2: 'response'})
            return None, None, None, {}

        with (patch.object(evaluate.os, 'chdir'), patch.object(evaluate.sys, 'path', sys.path.copy()),
              patch.object(evaluate_code, 'install_lcb_verl_namespace'),
              patch.object(evaluate_code, '_lcb_imports', return_value={'CodeGenerationProblem': object}),
              patch.object(evaluate_code, 'load_local_lcb_dataset', return_value=[question]),
              patch.object(evaluate_code, 'aggregate_release', side_effect=aggregate),
              patch.object(evaluate, 'generate', return_value=([SimpleNamespace(outputs=[answer] * 3)], None))):
            report = evaluate.run_code(args, {'samples': 3, 'temperature': .6})

        self.assertEqual(report['n_generations'], 3)

    def test_smoke_dry_run_resolves_defaults_for_each_domain(self):
        for domain, experiment in [('math', 'math-justrl'), ('code', 'code-default'),
                                   ('if', 'if-default'), ('tool', 'tool-default')]:
            with self.subTest(domain=domain):
                plan = self.command('train', '--experiment', experiment, '--smoke', '--steps', '2', '--dry-run')
                root = self.work / 'assets/datasets'
                self.assertEqual(plan['data'], str(root / domain / 'train.parquet'))
                self.assertEqual(plan['output'], str(self.work / 'runs' / experiment / 'smoke-s42'))
                self.assertEqual(plan['checkpoints'], str(self.work / 'checkpoints' / experiment / 'smoke-s42'))
                self.assertEqual(plan['hydra']['trainer.n_gpus_per_node'], 8)
                self.assertEqual(plan['setting']['steps'], 2)

    def test_formal_and_smoke_runs_have_separate_paths_and_profiles(self):
        full = self.command('train', '--experiment', 'math-justrl', '--dry-run')
        smoke = self.command('train', '--experiment', 'math-justrl', '--smoke', '--dry-run')
        self.assertNotEqual(full['output'], smoke['output'])
        self.assertEqual(full['setting']['steps'], 200)
        self.assertEqual(full['setting']['formal_protocol'], smoke['setting']['formal_protocol'])

    def test_explicit_paths_and_custom_seed_override_defaults(self):
        plan = self.command('train', '--experiment', 'code-default', '--seed', '123',
                            '--data', str(self.work / 'custom.parquet'), '--output', str(self.work / 'result'),
                            '--checkpoints', str(self.work / 'weights'), '--gpus', '2,3', '--dry-run')
        self.assertEqual(plan['output'], str(self.work / 'result'))
        self.assertEqual(plan['data'], str(self.work / 'custom.parquet'))
        self.assertEqual(plan['setting']['seed'], 123)
        self.assertEqual(plan['environment']['CUDA_VISIBLE_DEVICES'], '2,3')

    def test_probe_resume_plan_keeps_200_step_schedule_with_stop_at_75(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / 'global_step_50'
            for arm in ('fixed-magnitude', 'top20-matched-disagree-mask',
                        'top20-matched-agree-mask', 'top20-matched-random-mask'):
                argv = ['opd', 'probe', '--experiment', 'math-7b-rl400', '--preset', arm,
                        '--rank-by', 'historical_shift', '--resume-from', str(parent),
                        '--stop-at', '75', '--run-name', arm, '--dry-run']
                with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()) as out:
                    cli.main()
                plan = json.loads(out.getvalue())
                self.assertEqual(plan['hydra']['trainer.total_training_steps'], 200)
                self.assertEqual(plan['hydra']['trainer.resume_from_path'], str(parent.resolve()))
                self.assertFalse(plan['hydra']['trainer.del_local_ckpt_after_load'])
                self.assertEqual(plan['setting']['stop_at'], 75)
                self.assertEqual(plan['setting']['base_policy'], 'reasoning_student')
                with self.assertRaisesRegex(ValueError, 'data.pt'):
                    preflight(plan)

    def test_probe_and_passk_dry_run_paths(self):
        plan = self.command('probe', '--experiment', 'math-7b', '--preset', 'top20-mask',
                            '--run-name', 'targeted', '--dry-run')
        self.assertEqual(plan['setting']['probe']['reference_teacher'], 'math_teacher')
        self.assertEqual(plan['setting']['probe']['eligible'], 'disagreement')
        self.assertEqual(plan['setting']['probe']['sign_operation'], 'mask')
        self.assertEqual(plan['setting']['probe']['magnitude_operation'], 'equalize')

        for preset, expected_eligible in (
            ('top20-matched-disagree-mask', 'disagreement'),
            ('top20-matched-random-mask', 'nonzero_both'),
            ('top20-matched-agree-mask', 'agreement'),
        ):
            matched = self.command('probe', '--experiment', 'math-7b', '--preset', preset, '--dry-run')
            self.assertEqual(matched['setting']['probe']['match'], 'within_selection_polarity')
            self.assertEqual(matched['setting']['probe']['eligible'], expected_eligible)
            self.assertEqual(matched['setting']['probe']['sign_operation'], 'mask')

        early_ref = self.command('probe', '--experiment', 'math-7b', '--reference-teacher', 'math_teacher_step400',
                                 '--preset', 'top20-mask', '--dry-run')
        self.assertEqual(early_ref['setting']['second_teacher'], 'math_teacher_step400')
        self.assertNotIn('actor_rollout_ref.model.base_model_path', early_ref['hydra'])

        rl_shift = self.command('probe', '--experiment', 'math-7b-rl400', '--preset', 'top20-rl-shift-mask', '--dry-run')
        self.assertEqual(rl_shift['setting']['student'], 'math_teacher_step400')
        self.assertEqual(rl_shift['setting']['teacher'], 'strong_teacher')
        self.assertEqual(rl_shift['setting']['second_teacher'], 'math_teacher_step400')
        self.assertEqual(rl_shift['setting']['base_policy'], 'reasoning_student')
        self.assertEqual(rl_shift['hydra']['actor_rollout_ref.model.base_model_path'],
                         rl_shift['setting']['paths']['base_policy'])

        rl400_unmasked = self.command('probe', '--experiment', 'math-7b-rl400', '--preset', 'fixed-magnitude', '--dry-run')
        self.assertNotIn('base_policy', rl400_unmasked['setting'])
        self.assertNotIn('actor_rollout_ref.model.base_model_path', rl400_unmasked['hydra'])

        fixed = self.command('probe', '--experiment', 'math-sign-swap', '--objective', 'student_topk16',
                             '--preset', 'fixed-magnitude', '--magnitude-scale', '0.4',
                             '--save-frequency', '20', '--run-name', 'mag-0.4', '--dry-run')
        self.assertEqual(fixed['setting']['probe']['magnitude_scale'], 0.4)
        self.assertEqual(fixed['hydra']['trainer.save_freq'], 20)
        self.assertIsNone(fixed['setting']['probe']['selection'])

        temp = self.command('train', '--experiment', 'math-sign-swap', '--objective', 'student_topk16',
                            '--teacher-temperature', '1.2', '--dry-run')
        self.assertEqual(temp['hydra']['actor_rollout_ref.rollout.teacher_temperature'], 1.2)

        olmo_eval = self.command('evaluate', '--domain', 'if', '--model-key', 'olmo2_student', '--dry-run')
        self.assertEqual(olmo_eval['effective_max_tokens'], 1024)
        self.assertEqual(olmo_eval['protocol']['max_model_len'], 4096)

        bottom = self.command('probe', '--experiment', 'math-justrl', '--selection', 'bottom_mag',
                              '--ratio', '0.2', '--sign-operation', 'flip', '--dry-run')
        self.assertEqual(bottom['setting']['probe']['selection'], 'bottom_mag')
        self.assertEqual(bottom['setting']['probe']['sign_operation'], 'flip')

        evaluation = self.command('evaluate', '--domain', 'math', '--experiment', 'math-7b',
                                  '--run-name', 'targeted', '--step', '200', '--math-pass-k', '--dry-run')
        self.assertEqual(evaluation['protocol']['samples'], 256)
        self.assertIn('/targeted/evaluation/step-200/full-passk-seed0', evaluation['output'])

    def test_smoke_evaluation_honors_short_response_and_context_limits(self):
        for domain in ("math", "code", "tool", "if"):
            with self.subTest(domain=domain):
                plan = self.command("evaluate", "--model", "/abs/model", "--domain", domain,
                                    "--smoke", "--max-tokens", "48", "--max-model-len", "128", "--dry-run")
                self.assertEqual(plan["effective_max_tokens"], 48)
                self.assertEqual(plan["protocol"]["max_model_len"], 128)

    def test_evaluation_checks_the_token_ids_it_submits(self):
        from opd.eval.runner import generate
        from opd.eval import tool

        engine = Mock()
        engine.get_tokenizer.return_value.encode.return_value = [0, 4, 5]
        engine.get_tokenizer.return_value.apply_chat_template.return_value = "prompt"
        sample = SimpleNamespace(outputs=[SimpleNamespace(text="answer", finish_reason="stop")])
        engine.generate.return_value = [sample]
        vllm = SimpleNamespace(LLM=Mock(return_value=engine), SamplingParams=SimpleNamespace)
        protocol = dict(max_response_tokens=2, max_model_len=5, samples=1, temperature=.7, top_p=1.)
        inputs = [{"prompt_token_ids": [0, 4, 5]}]
        with patch.dict(sys.modules, vllm=vllm):
            generate(self.work, lambda _: ["prompt"], protocol, seed=0)
            self.assertEqual(engine.generate.call_args.args[0], inputs)
            self.assertEqual(vllm.LLM.call_args.kwargs["max_model_len"], 5)
            with self.assertRaisesRegex(ValueError, "prompt exceeds"):
                generate(self.work, lambda _: ["prompt"], {**protocol, "max_model_len": 4}, seed=0)
            args = SimpleNamespace(model="model", upstream_root=self.work, out=self.work / "tool",
                                   samples=1, max_tokens=2, max_model_len=5, temperature=.7,
                                   top_p=1., seed=0, batch_size=2)
            row = dict(subset="simple", key="a", messages=[], ground_truth="answer")
            scorer = Mock(parser_stack_overflows=0)
            scorer.compute_score.return_value = {"score": 1., "format_score": 1.}
            with patch.object(tool, "load_items", return_value=([row], {"simple": ["a"]})), \
                 patch.object(tool, "load_scorer", return_value=scorer):
                self.assertEqual(tool.run(args)["n_generations"], 1)
            self.assertEqual(engine.generate.call_args.args[0], inputs)
            self.assertEqual(engine.generate.call_args.args[1].max_tokens, 2)
            self.assertEqual(vllm.LLM.call_args.kwargs["max_model_len"], 5)

    def test_environment_path_overrides_and_relative_path_rejection(self):
        with patch.dict(os.environ, OPD_CHECKPOINT_ROOT=str(self.work / 'weights')):
            self.assertEqual(workspace_paths()['checkpoints'], self.work / 'weights')
        with patch.dict(os.environ, OPD_WORK_ROOT='relative'):
            with self.assertRaisesRegex(ValueError, 'absolute path'):
                workspace_paths()

    def test_offline_backend_source_comes_from_env_and_allows_an_explicit_override(self):
        cached = self.work / 'cached-upstream'
        explicit = self.work / 'other-upstream'
        with patch.dict(os.environ, OPD_BACKEND_SOURCE=str(cached)), \
             patch.object(sys, 'argv', ['opd', 'backend']), \
             patch('opd.training.backend.prepare') as prepare, patch('builtins.print'):
            cli.main()
        self.assertEqual(prepare.call_args.args, (self.work / 'runtime', cached))
        with patch.dict(os.environ, OPD_BACKEND_SOURCE=str(cached)), \
             patch.object(sys, 'argv', ['opd', 'backend', '--source', str(explicit)]), \
             patch('opd.training.backend.prepare') as prepare, patch('builtins.print'):
            cli.main()
        self.assertEqual(prepare.call_args.args[1], explicit)

    def test_export_and_evaluation_resolve_the_same_training_run(self):
        with patch.object(sys, 'argv', ['opd', 'export', '--experiment', 'tool-default', '--smoke', '--step', '2']), \
             patch('opd.training.checkpoint.export') as export:
            cli.main()
        args = export.call_args.args[0]
        self.assertEqual(args.actor, self.work / 'checkpoints/tool-default/smoke-s42/global_step_2/actor')
        plan = self.command('evaluate', '--domain', 'tool', '--experiment', 'tool-default',
                            '--smoke', '--step', '2', '--dry-run')
        self.assertEqual(plan['model'], str(args.output))
        self.assertEqual(plan['gpus'], '3')
        self.assertTrue(plan['output'].startswith(str(self.work / 'runs/tool-default/smoke-s42/evaluation/step-2')))

    def test_model_keys_use_the_configured_local_model_map(self):
        mapping = self.work / 'models.json'
        mapping.write_text(json.dumps({'reasoning_student': str(self.work / 'local-student')}))
        with patch.dict(os.environ, OPD_MODEL_MAP=str(mapping)):
            plan = self.command('evaluate', '--domain', 'math', '--model-key', 'reasoning_student', '--dry-run')
        self.assertEqual(plan['model'], str(self.work / 'local-student'))
        self.assertEqual(plan['mode'], 'full')

    def test_rerun_label_and_seed_select_the_same_export(self):
        train = self.command('train', '--experiment', 'code-default', '--seed', '123',
                             '--smoke', '--run-name', 'attempt2', '--dry-run')
        evaluation = self.command('evaluate', '--domain', 'code', '--experiment', 'code-default',
                                  '--step', '2', '--train-seed', '123', '--smoke', '--run-name', 'attempt2', '--dry-run')
        self.assertIn('/attempt2/', evaluation['model'])
        self.assertEqual(str(Path(train['output']) / 'evaluation/step-2/smoke-seed0'), evaluation['output'])

    def test_mismatched_domain_missing_step_and_unsafe_label_are_rejected(self):
        commands = [
            ['evaluate', '--domain', 'math', '--experiment', 'code-default', '--step', '2', '--dry-run'],
            ['evaluate', '--domain', 'math', '--experiment', 'math-justrl', '--dry-run'],
            ['export', '--experiment', 'math-justrl'],
            ['train', '--experiment', 'math-justrl', '--run-name', '../other', '--dry-run'],
        ]
        for args in commands:
            result = subprocess.run(['bash', str(self.entrypoint), *args],
                                    cwd=self.work, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, result.stderr)

    def test_missing_configured_interpreter_does_not_fall_back(self):
        (self.entrypoint.parents[1] / '.env').write_text('OPD_PYTHON=/missing/python\n')
        result = subprocess.run(['bash', str(self.entrypoint), 'list'],
                                cwd=self.work, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('OPD_PYTHON is not executable', result.stderr)

    def test_cli_test_command_adds_prepared_backend_to_pythonpath(self):
        runtime = self.work / 'runtime'
        (runtime / 'verl').mkdir(parents=True)
        (runtime / '.opd-backend.json').write_text('{}')
        with patch.object(sys, 'argv', ['opd', 'test']), patch('subprocess.run') as run:
            cli.main()
        self.assertIn(str(runtime / 'verl'), run.call_args.kwargs['env']['PYTHONPATH'].split(os.pathsep))

    def test_environment_check_reports_missing_and_wrong_versions(self):
        with patch('opd.training.environment.version', return_value='0.0'):
            packages, errors = package_errors()
        self.assertEqual(len(errors), len(packages))
        self.assertTrue(any('torch: expected 2.7.0, found 0.0' == error for error in errors))

    def test_incomplete_local_model_identifies_the_role_and_missing_tokenizer(self):
        model = self.work / 'local-model'
        model.mkdir()
        (model / 'config.json').write_text('{}')
        (model / 'tokenizer_config.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, r'incomplete student model.*missing tokenizer.json'):
            require_model_metadata(model, 'student')
        (model / 'tokenizer.json').write_text('{}')
        require_model_metadata(model, 'student')

    def test_raw_snapshot_uses_the_pinned_hub_sdk_and_reuses_valid_files(self):
        hub = ModuleType('huggingface_hub')
        target = self.work / 'raw/files/train.json'
        entry = {'path': 'train.json', 'bytes': 2, 'hub_lfs_sha256': hashlib.sha256(b'[]').hexdigest()}
        contract = {'repo': 'example/data', 'revision': 'fixed-revision'}
        calls = []
        def download(**kwargs):
            calls.append(kwargs)
            target.parent.mkdir(parents=True)
            target.write_bytes(b'[]')
        hub.hf_hub_download = download
        with patch.dict(sys.modules, huggingface_hub=hub):
            result = _download_one('code', contract, self.work / 'raw', entry)
            replay = _download_one('code', contract, self.work / 'raw', entry)
        self.assertEqual(result, replay)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['revision'], 'fixed-revision')
        self.assertEqual(calls[0]['local_dir'], self.work / 'raw/files')

    def test_raw_download_error_does_not_expose_hub_tokens_or_urls(self):
        hub = ModuleType('huggingface_hub')
        token = 'hf_' + 'x' * 24
        def fail(**kwargs):
            raise RuntimeError('HTTPError https://example.com/file?token=' + token)
        hub.hf_hub_download = fail
        with patch.dict(sys.modules, huggingface_hub=hub):
            with self.assertRaises(ValueError) as caught:
                _download_one('code', {'repo': 'example/data', 'revision': 'fixed'},
                              self.work / 'raw', {'path': 'train.json'})
        self.assertNotIn(token, str(caught.exception))
        self.assertNotIn('https://', str(caught.exception))

    def test_verify_model_shards_accepts_pytorch_bin_weights(self):
        from opd.config import verify_model_shards
        model = self.work / 'olmo2-bin'
        model.mkdir()
        for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
            (model / name).write_text('{}')
        with self.assertRaisesRegex(ValueError, 'no model weights for student'):
            verify_model_shards(model, 'student')
        (model / 'pytorch_model.bin').write_bytes(b'weights')
        self.assertEqual(verify_model_shards(model, 'student'), ['pytorch_model.bin'])

    def test_runtime_identity_and_vllm_v1_opt_in_overrides(self):
        from opd.training.train import runtime_identity
        with patch('opd.training.train.version', return_value='9.9.9'):
            with self.assertRaisesRegex(ValueError, 'version differs'):
                runtime_identity()
            with patch.dict(os.environ, {'OPD_ALLOW_UNPINNED_RUNTIME': '1'}):
                report = runtime_identity()
                self.assertIs(report['pinned'], False)
                self.assertIn('torch', report['mismatches'])
        with patch.dict(os.environ, {'VLLM_USE_V1': '1'}):
            plan = self.command('train', '--experiment', 'math-justrl', '--smoke', '--dry-run')
            self.assertEqual(plan['environment']['VLLM_USE_V1'], '1')


if __name__ == '__main__':
    unittest.main()
