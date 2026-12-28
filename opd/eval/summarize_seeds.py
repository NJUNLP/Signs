"""Summarize Table 1 or BFCL v3 from three run directories."""
import argparse
import json
from pathlib import Path
from statistics import fmean, stdev


def summarize(roots):
    scores = {}
    training = protocol = None
    for root in roots:
        config = json.loads((root / 'resolved.json').read_text())
        domain = config['domain']
        seed = config['seed']
        if domain not in ('math', 'tool') or seed in scores:
            raise ValueError(f'Unsupported domain or duplicate training seed in {root}')
        settings = dict(config['formal_protocol'])
        if settings.pop('seed') != seed or (training is not None and settings != training):
            raise ValueError(f'Inconsistent training settings in {root}')
        training = settings
        steps = [200] if domain == 'math' else range(200, 301, 20)
        scores[seed] = []
        for step in steps:
            path = root / 'evaluation' / f'step-{step}' / 'full-seed0' / 'summary.json'
            report = json.loads(path.read_text())
            expected = dict(status='complete', mode='full', domain=domain, step=step,
                            experiment=config['experiment'], seed=0)
            if any(report.get(k) != v for k, v in expected.items()):
                raise ValueError(f'Incomplete or mismatched evaluation in {path}')
            if protocol is not None and protocol != report['protocol']:
                raise ValueError(f'Inconsistent evaluation protocol in {path}')
            protocol = report['protocol']
            results = report['results']
            value = (results['macro_avg@16'] if domain == 'math'
                     else results['headline']['row_weighted_avg@8'])
            if not 0 <= value <= 100:
                raise ValueError(f'Invalid score in {path}')
            scores[seed].append(value)
    if set(scores) != {42, 43, 44}:
        raise ValueError('Expected training seeds 42, 43 and 44')

    def stats(values):
        return dict(by_seed=values, mean=fmean(values.values()), sample_sd=stdev(values.values()))

    output = {f'step_{steps[-1]}': stats({s: xs[-1] for s, xs in scores.items()})}
    if domain == 'tool':
        output['steps_200_300'] = stats({s: fmean(xs) for s, xs in scores.items()})
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs=3)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.runs), indent=2))
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
