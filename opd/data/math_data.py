from __future__ import annotations
import json,re
from pathlib import Path
from ..config import load
EXPECTED_ROWS = {
    bench: spec['expected_rows']
    for bench, spec in load('assets.json')['evaluation']['math'].items()
}
INSTRUCTION_RE = re.compile('\\s*Please reason step by step, and put your final answer within\\s+\\\\boxed\\{\\}\\.?\\s*$')
BOX_RE = re.compile('^\\\\boxed\\{(.+)\\}$')

def read_json(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise ValueError(f'{path} must contain a JSON list')
    return data

def read_parquet(path: Path) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()

def prompt_text(row: dict) -> str:
    prompt = row.get('problem', row.get('prompt', ''))
    if isinstance(prompt, list):
        prompt = prompt[0].get('content', '') if prompt else ''
    return INSTRUCTION_RE.sub('', str(prompt)).strip()

def answer_text(row: dict) -> str:
    answer = row.get('answer')
    if answer is None and isinstance(row.get('reward_model'), dict):
        answer = row['reward_model'].get('ground_truth')
    if answer is None:
        return ''
    answer = str(answer).strip()
    m = BOX_RE.match(answer)
    return (m.group(1) if m else answer).strip()

def normalize_rows(rows: list[dict], bench: str) -> list[dict]:
    out = []
    for (i, row) in enumerate(rows):
        problem = prompt_text(row)
        answer = answer_text(row)
        if not problem or not answer:
            raise ValueError(f'{bench}[{i}] missing problem or answer')
        out.append({'problem': problem, 'answer': answer})
    expected = EXPECTED_ROWS[bench]
    if len(out) != expected:
        raise ValueError(f'{bench} expected {expected} rows, got {len(out)}')
    return out

def load_source(path: Path) -> list[dict]:
    if path.suffix == '.json':
        return read_json(path)
    if path.suffix == '.parquet':
        return read_parquet(path)
    raise ValueError(f'unsupported source type: {path}')
