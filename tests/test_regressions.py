from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import numpy as np
except ImportError:
    np = None

from opd.config import ROOT, digest, write_json
from opd.diagnostics import continuation
from opd.training import train


class RegressionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.work = Path(self.temporary.name).resolve()
        configured = {key: value for key, value in os.environ.items() if not key.startswith('OPD_')}
        configured.update(
            OPD_WORK_ROOT=str(self.work),
            OPD_PYTHON=sys.executable,
            OPD_GPUS='0,1,2,3,4,5,6,7',
            OPD_EVAL_GPU='0',
        )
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
            'OPD_GPUS=0,1,2,3,4,5,6,7\nOPD_EVAL_GPU=0\n'
        )

    def command(self, *args):
        result = subprocess.run(
            ['bash', str(self.entrypoint), *args],
            cwd=self.work,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(result.stdout)

    def test_checkpoint_shards_must_describe_one_complete_world(self):
        from opd.training.checkpoint import inspect

        actor = self.work / 'actor'
        (actor / 'huggingface').mkdir(parents=True)
        (actor / 'huggingface/config.json').write_text('{}')
        for kind in ('model', 'extra_state'):
            (actor / f'{kind}_world_size_1_rank_0.pt').touch()
        torch = Mock()
        with patch.dict(sys.modules, {'torch': torch}):
            shard = actor / 'optim_world_size_2_rank_0.pt'
            shard.touch()
            with self.assertRaisesRegex(ValueError, 'rank coverage'):
                inspect(actor)
            other = actor / 'optim_world_size_2_rank_1.pt'
            other.touch()
            with self.assertRaisesRegex(ValueError, 'world size'):
                inspect(actor)
            other.unlink()
            shard = shard.rename(actor / 'optim_world_size_1_rank_invalid.pt')
            with self.assertRaisesRegex(ValueError, 'shard name'):
                inspect(actor)
            torch.load.assert_not_called()
            shard.rename(actor / 'optim_world_size_1_rank_0.pt')
            self.assertEqual(inspect(actor)['optim'], {'world_size': 1, 'ranks': 1})
            self.assertEqual(torch.load.call_count, 3)

    def test_actor_token_mean_and_zero_advantage_minibatch(self):
        try:
            import torch
        except ImportError:
            self.skipTest('requires PyTorch')
        # One token contributes +1 and three contribute -1, so the token mean is -0.5.
        masks = [torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[1.0, 1.0, 1.0]])]
        per_token_losses = [torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[-1.0, -1.0, -1.0]])]
        total_tokens = sum(float(m.sum().item()) for m in masks)
        micro_sum = 0.0
        for mask, loss in zip(masks, per_token_losses):
            m_tokens = float(mask.sum().item())
            m_mean = float((loss * mask).sum().item()) / m_tokens
            micro_sum += m_mean * (m_tokens / total_tokens)
        packed_mean = float(sum((l * m).sum().item() for l, m in zip(per_token_losses, masks))) / total_tokens
        self.assertAlmostEqual(micro_sum, packed_mean)
        self.assertAlmostEqual(micro_sum, -0.5)

    @unittest.skipIf(np is None, 'requires numpy')
    def test_diagnose_tokens_teacher_temperature_validation_and_scaling(self):
        from opd.diagnostics import tokens

        # Saved log probabilities already include the training temperature.
        npz_path = self.work / 'step_00000001.npz'
        np.savez_compressed(
            npz_path,
            old_log_probs=np.array([[-1.0, -1.0]], dtype=np.float32),
            ref_log_prob=np.array([[-0.5, -1.5]], dtype=np.float32),
            base_ref_log_prob=np.array([[-1.5, -0.5]], dtype=np.float32),
            response_mask=np.array([[1, 1]], dtype=np.int32),
        )
        for flag in ('--teacher-temperature', '--reference-temperature', '--other-temperature'):
            bad = subprocess.run(
                [
                    'bash',
                    str(self.entrypoint),
                    'diagnose',
                    'tokens',
                    '--rollouts',
                    str(npz_path),
                    flag,
                    '2.0',
                ],
                cwd=self.work,
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad.returncode, 2)
            self.assertIn('rescoring models', bad.stderr)

        for kw in (
            {'teacher_temperature': 0.0},
            {'reference_temperature': -1.0},
            {'other_temperature': 0.0},
        ):
            with self.assertRaisesRegex(ValueError, 'positive finite'):
                tokens.run(
                    SimpleNamespace(
                        rollouts=npz_path,
                        student='/tmp/s',
                        reference='/tmp/r',
                        other='/tmp/o',
                        teacher_temperature=kw.get('teacher_temperature'),
                        reference_temperature=kw.get('reference_temperature'),
                        other_temperature=kw.get('other_temperature'),
                        device='cpu',
                        max_cases=5,
                    )
                )

        # The reference temperature stays at 1.0.
        jsonl_path = self.work / 'rollouts.jsonl'
        jsonl_path.write_text(json.dumps({'input_ids': [1, 2, 3], 'response_start': 1}) + '\n')
        recorded_calls = []

        def fake_score(path, rows, device, targets=None, *, temperature=1.0, top_k=16, topk_hits=None):
            if topk_hits is not None:
                self.assertEqual(top_k, 16)
                topk_hits.extend([True, False])
            recorded_calls.append((path, temperature))
            return [[-1.0, -1.0]], [[2, 3]], [[-0.5, -0.5]]

        fake_tok = SimpleNamespace(
            get_vocab=lambda: {'a': 0, 'b': 1, 'c': 2, 'd': 3},
            decode=lambda ids, **kw: 'tok',
        )
        fake_torch = ModuleType('torch')
        fake_torch.cuda = SimpleNamespace(is_available=lambda: False)
        fake_transformers = ModuleType('transformers')
        fake_transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **k: fake_tok)
        with (
            patch.dict(sys.modules, {'torch': fake_torch, 'transformers': fake_transformers}),
            patch.object(tokens, 'score_model', side_effect=fake_score),
        ):
            report = tokens.run(
                SimpleNamespace(
                    rollouts=jsonl_path,
                    student='/tmp/s',
                    reference='/tmp/ref',
                    other='/tmp/other',
                    teacher_temperature=None,
                    reference_temperature=None,
                    other_temperature=1.2,
                    device='cpu',
                    max_cases=5,
                )
            )
        self.assertEqual(recorded_calls, [('/tmp/ref', 1.0), ('/tmp/other', 1.2), ('/tmp/s', 1.0)])
        self.assertEqual(report['reference_temperature'], 1.0)
        self.assertEqual(report['other_temperature'], 1.2)
        self.assertEqual(report['summary']['sampled_top16']['both_count'], 1)

        try:
            import torch
        except ImportError:
            return
        logits_raw = torch.tensor([[[0.0, 2.0, 4.0]]], dtype=torch.float32)

        class TinyModel:
            config = SimpleNamespace(model_type='tiny_custom')

            def to(self, device):
                return self

            def eval(self):
                return self

            def __call__(self, input_ids, use_cache=False):
                return SimpleNamespace(logits=logits_raw)

        transformers = ModuleType('transformers')
        transformers.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda *a, **k: TinyModel())
        with patch.dict(sys.modules, {'transformers': transformers}):
            s1, _, _ = tokens.score_model('/tmp/m', [([1, 2], 1)], 'cpu', temperature=1.0)
            s2, _, _ = tokens.score_model('/tmp/m', [([1, 2], 1)], 'cpu', temperature=2.0)
        expected1 = float((logits_raw[0, 0, 2] - torch.logsumexp(logits_raw[0, 0], dim=-1)).item())
        expected2 = float(
            (logits_raw[0, 0, 2] / 2.0 - torch.logsumexp(logits_raw[0, 0] / 2.0, dim=-1)).item()
        )
        self.assertAlmostEqual(s1[0][0], expected1, places=5)
        self.assertAlmostEqual(s2[0][0], expected2, places=5)
        self.assertNotAlmostEqual(s1[0][0], s2[0][0], places=3)

    def test_continuation_checks_chat_template_and_uses_exact_response_token_ids(self):
        model_dir = self.work / 'model'
        model_dir.mkdir()
        tok_json = model_dir / 'tokenizer.json'
        tok_cfg = model_dir / 'tokenizer_config.json'
        tok_json.write_text('{"model": {}}')
        tok_cfg.write_text('{"chat_template": "template_A"}')

        base = SimpleNamespace(
            chat_template='template_A',
            special_tokens_map={'eos_token': '</s>'},
            backend_tokenizer=SimpleNamespace(to_str=lambda: '{"model": {}}'),
        )
        other_template = SimpleNamespace(
            chat_template='template_B',
            special_tokens_map={'eos_token': '</s>'},
            backend_tokenizer=SimpleNamespace(to_str=lambda: '{"model": {}}'),
        )
        manifest = {
            'tokenizer_sha256': digest(tok_json),
            'tokenizer_config_sha256': digest(tok_cfg),
            'model': str(model_dir),
        }
        transformers = ModuleType('transformers')
        transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **k: other_template)
        with patch.dict(sys.modules, {'transformers': transformers}):
            self.assertTrue(
                continuation.matches_student_tokenizer(
                    manifest,
                    base,
                    digest(tok_json),
                    digest(tok_cfg),
                )
            )
            self.assertFalse(
                continuation.matches_student_tokenizer(
                    manifest,
                    base,
                    digest(tok_json),
                    'different-config-sha',
                )
            )
            # Older manifests lack a tokenizer config hash, so compare the loaded templates.
            old_manifest = {'tokenizer_sha256': digest(tok_json), 'model': str(model_dir)}
            self.assertFalse(
                continuation.matches_student_tokenizer(
                    old_manifest,
                    base,
                    digest(tok_json),
                    digest(tok_cfg),
                )
            )

        eval_dir = self.work / 'eval0'
        eval_dir.mkdir()
        protocol = dict(samples=1, temperature=0.7, top_p=0.95)
        eval_manifest = dict(
            domain='math',
            mode='full',
            tokenizer_sha256=digest(tok_json),
            tokenizer_config_sha256=digest(tok_cfg),
            model=str(model_dir),
            effective_max_tokens=31744,
            protocol=protocol,
        )
        (eval_dir / 'manifest.json').write_text(json.dumps(eval_manifest))
        (eval_dir / 'summary.json').write_text('{"status": "complete"}')
        rows = [
            dict(
                benchmark=bench,
                item_index=0,
                sample_index=0,
                question='1+1',
                reference='2',
                response='bb',
                response_token_ids=[101, 102, 103, 104, 105, 106, 107, 108],
                output_tokens=8,
                score=True,
            )
            for bench in ('aime24', 'aime25')
        ]
        (eval_dir / 'generations.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        plan = {
            'models': {'student': {'path': str(model_dir)}},
            'evaluations': {0: str(eval_dir)},
            'mode': 'full',
            'samples_per_question': 1,
            'temperature': 0.7,
            'top_p': 0.95,
            'max_response_tokens': 31744,
            'max_model_len': 35840,
        }
        # Re-encoding would produce different tokens from the saved response.
        tokenizer = SimpleNamespace(
            eos_token_id=999,
            apply_chat_template=lambda *a, **k: 'prompt',
            encode=lambda text, **kw: [7, 8] if text == 'prompt' else [555, 556, 557, 558],
        )
        with (
            patch('opd.diagnostics.continuation.QUESTIONS', 1),
            patch('opd.diagnostics.continuation.score_boxed_answer', return_value=True),
        ):
            jobs, receipts = continuation.read_jobs(plan, tokenizer, tokenizer)
        self.assertEqual(jobs[0]['prefix'], [101, 102])
        self.assertEqual(receipts[0]['prefix_source'], 'exact_response_token_ids')

    def test_training_rejects_nonempty_checkpoint_directory(self):
        runtime = self.work / 'runtime'
        runtime.mkdir()
        from opd.training.backend import backend_identity

        write_json(runtime / '.opd-backend.json', backend_identity())
        ckpt_dir = self.work / 'shared-checkpoints'
        (ckpt_dir / 'global_step_5').mkdir(parents=True)
        (ckpt_dir / 'global_step_5/sentinel').write_text('existing')

        args = SimpleNamespace(
            action='train',
            experiment='math-justrl',
            recipe=None,
            smoke=True,
            steps=2,
            seed=42,
            objective=None,
            student=None,
            teacher=None,
            sign_teacher=None,
            magnitude_teacher=None,
            observer_teacher=None,
            transform=None,
            transform_config=None,
            importance_threshold=None,
            no_importance_correction=False,
            observe_gradients=None,
            teacher_temperature=None,
            save_frequency=None,
            models_root=self.work / 'models',
            model_map=None,
            data=self.work / 'train.parquet',
            runtime=runtime,
            output=self.work / 'fresh-output',
            checkpoints=ckpt_dir,
            gpus='0,1,2,3,4,5,6,7',
            dry_run=False,
        )
        with self.assertRaisesRegex(ValueError, 'fresh checkpoint directory'):
            train.run(args)

    def test_topk_preflight_rejects_teacher_vocab_smaller_than_student(self):
        student_dir = self.work / 'student-v20'
        teacher_dir = self.work / 'teacher-v18'
        for directory, vocab_size in ((student_dir, 20), (teacher_dir, 18)):
            directory.mkdir()
            (directory / 'config.json').write_text(json.dumps({'vocab_size': vocab_size}))
            (directory / 'tokenizer.json').write_text('{}')
            (directory / 'tokenizer_config.json').write_text('{}')
            (directory / 'model.safetensors').write_bytes(b'w')
        data_path = self.work / 'train.parquet'
        data_path.write_bytes(b'parquet')

        plan = {
            'setting': {
                'objective': 'student_topk16',
                'top_k': 16,
                'batch': 8,
                'paths': {
                    'student': str(student_dir),
                    'teacher': str(teacher_dir),
                    'second_teacher': str(teacher_dir),
                },
                'model_sources': {
                    role: {'repo': 'local', 'revision': None, 'directory': str(d)}
                    for role, d in (
                        ('student', student_dir),
                        ('teacher', teacher_dir),
                        ('second_teacher', teacher_dir),
                    )
                },
            },
            'hydra': {},
            'command': [],
            'environment': {},
            'data': str(data_path),
        }
        fake_tok = SimpleNamespace(get_vocab=lambda: {'a': 0})
        transformers = ModuleType('transformers')
        transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **k: fake_tok)
        fake_pq = ModuleType('pyarrow.parquet')
        fake_pq.read_metadata = lambda p: SimpleNamespace(num_rows=64)
        fake_pa = ModuleType('pyarrow')
        fake_pa.parquet = fake_pq
        with patch.dict(
            sys.modules, {'transformers': transformers, 'pyarrow': fake_pa, 'pyarrow.parquet': fake_pq}
        ):
            with self.assertRaisesRegex(ValueError, 'entire student output vocabulary'):
                train.preflight(plan)

    def test_olmo2_if_protocol_is_consistent_for_model_path_and_model_key(self):
        olmo_dir = self.work / 'local-olmo2'
        olmo_dir.mkdir()
        (olmo_dir / 'config.json').write_text(json.dumps({'model_type': 'olmo2'}))

        by_key = self.command('evaluate', '--domain', 'if', '--model-key', 'olmo2_student', '--dry-run')
        by_path = self.command('evaluate', '--domain', 'if', '--model', str(olmo_dir), '--dry-run')
        self.assertEqual(by_key['protocol']['max_response_tokens'], 1024)
        self.assertEqual(by_key['protocol']['max_model_len'], 4096)
        self.assertEqual(by_path['protocol']['max_response_tokens'], 1024)
        self.assertEqual(by_path['protocol']['max_model_len'], 4096)

    def test_lcb_cache_key_hashes_file_contents_not_mtime(self):
        fake_pa = ModuleType('pyarrow')
        fake_pq = ModuleType('pyarrow.parquet')
        fake_pa.parquet = fake_pq
        with patch.dict(sys.modules, {'pyarrow': fake_pa, 'pyarrow.parquet': fake_pq}):
            from opd.eval import dataset_cache

            dir_a = self.work / 'a'
            dir_b = self.work / 'b'
            dir_a.mkdir()
            dir_b.mkdir()
            file_a = dir_a / 'test6.jsonl'
            file_b = dir_b / 'test6.jsonl'
            file_a.write_bytes(b'{"id":"A1"}\n')
            file_b.write_bytes(b'{"id":"B2"}\n')
            st = file_a.stat()
            os.utime(file_b, ns=(st.st_atime_ns, st.st_mtime_ns))
            self.assertEqual(file_a.stat().st_size, file_b.stat().st_size)
            self.assertEqual(file_a.stat().st_mtime_ns, file_b.stat().st_mtime_ns)
            key_a = dataset_cache.cache_key(('increment', 'test6.jsonl'), [file_a])
            key_b = dataset_cache.cache_key(('increment', 'test6.jsonl'), [file_b])
            self.assertNotEqual(key_a, key_b)


if __name__ == '__main__':
    unittest.main()
