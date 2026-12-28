import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from opd.cli import main
from opd.config import resolve
from opd.data.custom import prepare_training, rows
from opd.eval.runner import run_custom
from opd.objectives.full_vocabulary import vocabulary_loss
from opd.objectives.topk import student_topk_advantages
from opd.objectives.transforms import transform_candidates


SCALE = {"name": "examples.custom_transform:soft_negative_scaling", "params": {"neg_scale": 0.2}}


class ExtensionTests(unittest.TestCase):
    def test_custom_top_k(self):
        for k in (1, 7, 16, 64, 256):
            setting = resolve("math-7b", top_k=k)
            self.assertEqual(setting["top_k"], k)
        recipe = dict(top_k=7, student="my-student")
        self.assertEqual(resolve(recipe=recipe, model_keys={"my-student"})["top_k"], 7)
        for k in (0, True, -1, 1.5, None):
            with self.assertRaises(ValueError):
                resolve("math-7b", objective="student_topk", top_k=k)
        with self.assertRaises(ValueError):
            resolve("math-7b", objective="full_vocabulary", top_k=8)
        for k in (16, 64):
            self.assertEqual(resolve("math-7b", objective=f"student_topk{k}")["top_k"], k)

    def test_recipe_transform_is_importable_from_worker_pythonpath(self):
        root = Path(__file__).resolve().parents[1]
        template = root / 'configs/templates/byos.json'
        with tempfile.TemporaryDirectory() as tmp:
            plugin = Path(tmp) / 'my_analysis.py'
            plugin.write_text('def measure(rollout): return rollout.raw_advantages()\n')
            argv = ['opd', 'train', '--recipe', str(template),
                    '--transform', 'my_analysis:measure', '--dry-run']
            with patch.dict(os.environ, PYTHONPATH=os.path.relpath(tmp)), patch.object(sys, 'argv', argv), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                main()
            plan = json.loads(out.getvalue())
            path = plan['hydra']['ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH']
            self.assertEqual(path, plan['environment']['PYTHONPATH'])
            subprocess.run([sys.executable, '-c', 'from my_analysis import measure'],
                           cwd=root, env={**os.environ, 'PYTHONPATH': path}, check=True)

    def test_topk_transform_scales_negative_advantages(self):
        student = torch.tensor([[-19., -3., -1.]])
        teacher = torch.tensor([[-30., -2., -5.]])
        setting = resolve("math-7b", top_k=3, transform=SCALE)
        gap, result = transform_candidates(setting, student, teacher, None, 1, ids=torch.arange(3)[None])
        expected = torch.tensor([[-2.2, 1., -0.8]])
        torch.testing.assert_close(gap, expected)
        self.assertEqual(result.audit["loss_denominator_token_count"], 1)
        self.assertEqual(result.audit["valid_candidate_count"], 3)
        setting["transform"]["params"]["neg_scale"] = 1.
        gap, _ = transform_candidates(setting, student, teacher, None, 1)
        torch.testing.assert_close(gap * student.softmax(-1),
                                   student_topk_advantages(student[None], teacher[None])[0])

    def test_full_vocabulary_transform_matches_reference_loss_and_gradient(self):
        setting = resolve("math-7b", objective="full_vocabulary", transform=SCALE)
        student = torch.randn(6, 9, requires_grad=True)
        teacher = torch.randn(6, 12)
        valid = torch.tensor([True, False, True, True, True, True])
        def plugin(p, t, ref):
            return transform_candidates(setting, p, t, ref, 1)[0]
        loss = vocabulary_loss(student, teacher, teacher, valid, chunk=2, transform=plugin)
        p = student.log_softmax(-1)
        gap = teacher.log_softmax(-1)[:, :9] - p.detach()
        expected = -(p.exp() * torch.where(gap < 0, 0.2 * gap, gap)).sum(-1) * valid
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(torch.autograd.grad(loss.sum(), student)[0],
                                   torch.autograd.grad(expected.sum(), student)[0])

    def test_custom_prompts_and_answer_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'input.jsonl'
            data.write_text(json.dumps(dict(prompt="Sum?", answer="2")) + '\n')
            args = SimpleNamespace(source_file=data, root=root, adapter=None, limit=0, data=data,
                                   scorer=None, smoke=True, model=root, seed=0, output=root)
            target = prepare_training(args)
            self.assertEqual(list(rows(Path(target["path"])))[0]["prompt"][0]["content"], "Sum?")
            outputs = [SimpleNamespace(outputs=[SimpleNamespace(text=' 2 ', finish_reason='stop')])]
            with patch('opd.eval.runner.generate', return_value=(outputs, None)):
                self.assertEqual(run_custom(args, {})["mean_score"], 1.)
            data.write_text('{}\n')
            with self.assertRaises(ValueError):
                list(rows(data))
