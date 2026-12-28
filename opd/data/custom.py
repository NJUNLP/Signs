"""Shared input contract for user-provided training and evaluation rows."""
import json
from itertools import islice

from ..config import digest, load_callable


def rows(path, adapter=None, limit=0):
    if not path or not path.is_file() or path.suffix not in ('.jsonl', '.parquet'):
        raise ValueError('provide a JSONL or Parquet file')
    convert = load_callable(adapter) if adapter else dict
    with path.open('rb') as stream:
        if path.suffix == '.parquet':
            import pyarrow.parquet as pq
            records = (row for batch in pq.ParquetFile(stream).iter_batches() for row in batch.to_pylist())
        else:
            records = (json.loads(line) for line in stream if line.strip())
        for i, record in enumerate(islice(records, limit or None)):
            row = convert(record)
            prompt = row.get('prompt') if isinstance(row, dict) else None
            if isinstance(prompt, str):
                prompt = [{'role': 'user', 'content': prompt}]
            if not isinstance(prompt, list) or not prompt or not all(
                isinstance(m, dict) and m.get('role') and isinstance(m.get('content'), str)
                and m['content'].strip() for m in prompt
            ):
                raise ValueError(f'row {i} requires a nonempty prompt string or chat messages')
            yield {**row, 'prompt': prompt}


def prepare_training(args):
    import pyarrow as pa
    import pyarrow.parquet as pq

    target = args.root / 'datasets/custom/train.parquet'
    if target.exists():
        raise ValueError('use a fresh --root for custom training data')
    data = [dict(prompt=r['prompt'], data_source=r.get('data_source', 'custom'),
                 reward_model=dict(style='rule', ground_truth=str(r.get('answer', ''))),
                 extra_info=dict(index=i))
            for i, r in enumerate(rows(args.source_file, args.adapter, args.limit))]
    if not data:
        raise ValueError('empty training dataset')
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(data), target)
    return dict(path=str(target), rows=len(data), source_sha256=digest(args.source_file), adapter=args.adapter)
