from __future__ import annotations
import hashlib
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from opd.config import ROOT, digest, load, write_json
from opd.data import prepare
from opd.data.snapshots import inventory_hash

SHA256_RE = re.compile(r'^[0-9a-f]{64}$')


def _create_complete_model(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'config.json').write_text('{"vocab_size": 100}\n')
    (directory / 'tokenizer.json').write_text('{}\n')
    (directory / 'tokenizer_config.json').write_text('{}\n')
    (directory / 'model.safetensors').write_bytes(b'weights')


class UnifiedAssetRegistryTests(unittest.TestCase):
    def test_unified_assets_registry_pins_all_models_training_and_evaluation(self):
        self.assertFalse((ROOT / 'configs/evaluation_assets.json').exists())
        assets = load('assets.json')
        raw = load('raw_sources.json')['domains']
        eval_protocols = load('evaluation.json')['domains']

        self.assertEqual(set(assets['training']), {'math', 'code', 'if', 'tool'})
        self.assertEqual(set(assets['evaluation']), {'math', 'code', 'if', 'tool'})

        # Every model referenced by training specs must exist in models registry.
        for domain, spec in assets['training'].items():
            self.assertIn(spec['student'], assets['models'], domain)
            self.assertIn(spec['teacher'], assets['models'], domain)
            self.assertRegex(spec['revision'], r'^[0-9a-f]{40}$', domain)
        self.assertRegex(assets['training']['math']['sha256'], SHA256_RE)
        self.assertEqual(assets['training']['math']['expected_rows'], 17917)

        # Cross-domain raw snapshots match assets.json['training'] and valid inventory hashes.
        self.assertEqual(set(raw), {'code', 'if', 'tool'})
        for domain, contract in raw.items():
            self.assertEqual(contract['repo'], assets['training'][domain]['repo'])
            self.assertEqual(contract['revision'], assets['training'][domain]['revision'])
            self.assertEqual(contract['inventory_sha256'], inventory_hash(contract['files']))

        # Every evaluation source file across all four domains has a pinned 64-hex SHA-256.
        for bench, spec in assets['evaluation']['math'].items():
            self.assertRegex(spec['sha256'], SHA256_RE, bench)
            self.assertGreater(spec['expected_rows'], 0, bench)
        self.assertEqual(set(assets['evaluation']['math']), set(eval_protocols['math']['benchmark']))

        for domain in ('code', 'if', 'tool'):
            spec = assets['evaluation'][domain]
            self.assertRegex(spec['revision'], r'^[0-9a-f]{40}$', domain)
            self.assertEqual(set(spec['sha256']), set(spec['files']), domain)
            for filename, expected_sha in spec['sha256'].items():
                self.assertRegex(expected_sha, SHA256_RE, f'{domain}/{filename}')
        self.assertEqual(eval_protocols['code']['expected_items'], 175)


class UnifiedPreparePipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def test_prepare_models_validates_reuses_and_rejects_mismatched_receipt(self):
        hub = ModuleType('huggingface_hub')
        calls = []

        def fake_snapshot(*, repo_id, revision, local_dir):
            calls.append((repo_id, revision))
            _create_complete_model(Path(local_dir))

        hub.snapshot_download = fake_snapshot
        args = SimpleNamespace(roles=' reasoning_student , math_teacher ', root=self.root)
        with patch.dict(sys.modules, huggingface_hub=hub):
            first = prepare.models(args)
            second = prepare.models(args)

        self.assertEqual(len(calls), 2)
        self.assertFalse(first['reasoning_student']['reused'])
        self.assertTrue(second['reasoning_student']['reused'])
        self.assertTrue(second['math_teacher']['reused'])

        # Unknown role fails closed.
        with self.assertRaisesRegex(ValueError, 'unknown model key'):
            prepare.models(SimpleNamespace(roles='missing_model', root=self.root))

        # Tampered opd-source.json fails closed instead of silently overwriting.
        receipt = self.root / load('assets.json')['models']['reasoning_student']['directory'] / 'opd-source.json'
        write_json(receipt, {'repo': 'other/repo', 'revision': '0' * 40})
        with self.assertRaisesRegex(ValueError, 'different model/revision'):
            prepare.models(SimpleNamespace(roles='reasoning_student', root=self.root))

    def test_prepare_training_unifies_snapshot_download_for_code_if_and_tool(self):
        for domain in ('code', 'if', 'tool'):
            with self.subTest(domain=domain):
                fake_receipt = self.root / f'{domain}.snapshot.receipt.json'
                args = SimpleNamespace(domain=domain, root=self.root, limit=0,
                                       source_file=None, source_manifest=None)
                with patch('opd.data.snapshots.download', return_value={'receipt': str(fake_receipt)}) as dl, \
                     patch('opd.data.assets.prepare', return_value={'domain': domain, 'rows': 10}) as prep:
                    result = prepare.training(args)
                dl.assert_called_once_with(domain, self.root)
                self.assertEqual(prep.call_args.kwargs['source_manifest'], fake_receipt)
                self.assertEqual(result['domain'], domain)

    def test_prepare_training_math_is_atomic_verified_and_idempotent(self):
        payload = b'fake-parquet-payload'
        payload_sha = hashlib.sha256(payload).hexdigest()
        source = self.root / 'dapo.parquet'
        source.write_bytes(payload)

        fake_config = load('assets.json')
        fake_config['training']['math'] = {
            **fake_config['training']['math'],
            'sha256': payload_sha,
            'expected_rows': 17917,
        }
        fake_pq = ModuleType('pyarrow.parquet')
        fake_pq.read_metadata = lambda path: SimpleNamespace(num_rows=17917)
        fake_pa = ModuleType('pyarrow')
        fake_pa.parquet = fake_pq

        args = SimpleNamespace(domain='math', root=self.root / 'assets', limit=0,
                               source_file=source, source_manifest=None)
        with patch.dict(sys.modules, {'pyarrow': fake_pa, 'pyarrow.parquet': fake_pq}), \
             patch.object(prepare, 'load', return_value=fake_config):
            first = prepare.training(args)
            second = prepare.training(args)

        self.assertEqual(first['sha256'], payload_sha)
        self.assertEqual(first['rows'], 17917)
        self.assertTrue(second['reused'])

        # Mismatched payload does not leave corrupt target behind.
        bad = self.root / 'bad.parquet'
        bad.write_bytes(b'tampered')
        bad_root = self.root / 'bad-assets'
        bad_args = SimpleNamespace(domain='math', root=bad_root, limit=0,
                                   source_file=bad, source_manifest=None)
        with patch.dict(sys.modules, {'pyarrow': fake_pa, 'pyarrow.parquet': fake_pq}), \
             patch.object(prepare, 'load', return_value=fake_config):
            with self.assertRaisesRegex(ValueError, 'pinned SHA-256'):
                prepare.training(bad_args)
        self.assertFalse((bad_root / 'datasets/math/train.parquet').exists())

    def test_prepare_evaluation_enforces_sha256_and_reuses_verified_receipt(self):
        raw_bytes = b'{"question_id":"q1"}\n'
        raw_sha = hashlib.sha256(raw_bytes).hexdigest()
        assets = load('assets.json')
        assets['evaluation']['code'] = {
            'repo': 'livecodebench/code_generation_lite',
            'revision': '0fe84c3912ea0c4d4a78037083943e8f0c4dd505',
            'files': ['test6.jsonl'],
            'sha256': {'test6.jsonl': raw_sha},
        }
        eval_cfg = load('evaluation.json')

        def fake_load(name):
            return assets if name == 'assets.json' else eval_cfg

        downloaded = self.root / 'hub_test6.jsonl'
        downloaded.write_bytes(raw_bytes)
        hub = ModuleType('huggingface_hub')
        calls = []

        def fake_hf_download(**kwargs):
            calls.append(kwargs)
            return str(downloaded)

        hub.hf_hub_download = fake_hf_download
        args = SimpleNamespace(domain='code', root=self.root / 'assets', source_root=self.root / 'sources')
        with patch.dict(sys.modules, huggingface_hub=hub), patch.object(prepare, 'load', side_effect=fake_load):
            first = prepare.evaluation(args)
            second = prepare.evaluation(args)

        self.assertEqual(len(calls), 1)
        self.assertEqual(first['outputs']['test6.jsonl'], raw_sha)
        self.assertTrue(second['reused'])
        self.assertEqual(digest(self.root / 'assets/eval/code/test6.jsonl'), raw_sha)

        # IF/Tool fails with a clear message before downloading when sources are missing.
        with patch.object(prepare, 'load', side_effect=fake_load):
            with self.assertRaisesRegex(ValueError, 'scripts/opd.sh sources'):
                prepare.evaluation(SimpleNamespace(domain='tool', root=self.root / 'assets',
                                                   source_root=self.root / 'empty-sources'))

    def test_prepare_all_domains_dispatches_in_canonical_order(self):
        seen_train = []
        seen_eval = []
        seen_snap = []
        with patch.object(prepare, '_prepare_domain_training',
                          side_effect=lambda cfg, d, root, **kw: seen_train.append(d) or {'domain': d}):
            res = prepare.training(SimpleNamespace(domain='all', root=self.root, limit=0,
                                                   source_file=None, source_manifest=None))
        self.assertEqual(seen_train, ['math', 'code', 'if', 'tool'])
        self.assertEqual(list(res), ['math', 'code', 'if', 'tool'])

        with patch.object(prepare, '_prepare_domain_evaluation',
                          side_effect=lambda d, *a: seen_eval.append(d) or {'domain': d}):
            res = prepare.evaluation(SimpleNamespace(domain='all', root=self.root, source_root=self.root))
        self.assertEqual(seen_eval, ['math', 'code', 'if', 'tool'])
        self.assertEqual(list(res), ['math', 'code', 'if', 'tool'])

        with patch('opd.data.snapshots.download',
                   side_effect=lambda d, root: seen_snap.append(d) or {'domain': d}):
            res = prepare.snapshot(SimpleNamespace(domain='all', root=self.root))
        self.assertEqual(seen_snap, ['code', 'if', 'tool'])
        self.assertEqual(list(res), ['code', 'if', 'tool'])


if __name__ == '__main__':
    unittest.main()
