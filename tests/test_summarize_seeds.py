import json
from pathlib import Path
import tempfile
import unittest

from opd.config import resolve
from opd.eval.summarize_seeds import summarize


class SeedSummaryTests(unittest.TestCase):
    def runs(self, experiment):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        roots = []
        for seed in (42, 43, 44):
            root = Path(tmp.name) / str(seed)
            root.mkdir()
            roots.append(root)
            config = resolve(experiment, seed=seed)
            (root / 'resolved.json').write_text(json.dumps(config))
            for step in range(200, config['steps'] + 1, 20):
                folder = root / 'evaluation' / f'step-{step}' / 'full-seed0'
                folder.mkdir(parents=True)
                results = ({'macro_avg@16': seed} if config['domain'] == 'math' else
                           {'headline': {'row_weighted_avg@8': seed + (step - 200) / 20}})
                report = dict(domain=config['domain'], experiment=experiment, status='complete',
                              mode='full', seed=0, step=step, protocol={}, results=results)
                (folder / 'summary.json').write_text(json.dumps(report))
        return roots

    def test_math_step_200_mean_and_std(self):
        result = summarize(self.runs('math-7b'))['step_200']
        self.assertEqual((result['mean'], result['sample_sd']), (43, 1))

    def test_tool_window(self):
        roots = self.runs('tool-default')
        result = summarize(roots)
        self.assertEqual(result['step_300']['mean'], 48)
        self.assertEqual(result['steps_200_300']['mean'], 45.5)
        self.assertEqual(result['steps_200_300']['sample_sd'], 1)
        with self.assertRaises(ValueError):
            summarize([roots[0], roots[0], roots[2]])
        with self.assertRaises(ValueError):
            summarize([*roots[:2], self.runs('tool-strong')[2]])
        (roots[0] / 'evaluation/step-220/full-seed0/summary.json').unlink()
        with self.assertRaises(FileNotFoundError):
            summarize(roots)
