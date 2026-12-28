"""Prepare the pinned Code, Multi-IF and Tool Use training prompts on CPU."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unicodedata
from ..config import digest, write_json as save_json
PARQUET_BATCH_ROWS = 256
PREPARE_BATCH_CHARS = 4 * 1024 * 1024
CODE_COLUMNS = ['id', 'title', 'description', 'input_format', 'output_format', 'interaction_format', 'note', 'examples', 'input_mode']
FC_SYSTEM_PROMPT_TEMPLATE = 'You are a function calling assistant. You have access to the following tools:\n\n{tools_json}\n\nFor the user request, decide which tool(s) to call. Respond ONLY with a JSON list of function calls in the format: [{{"name": "func_name", "arguments": {{"arg_name": value, ...}}}}, ...]. If no tool is suitable, respond with an empty list [].'

def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split())

def fingerprint(text):
    return hashlib.sha256(normalize(text).encode()).hexdigest()

def first_user_prompt(row):
    """Take only pre-answer messages: supervised answers never become OPD input."""
    messages = row.get('messages', row.get('conversations', row.get('conversation')))
    if isinstance(messages, str):
        messages = json.loads(messages)
    if messages is None:
        for key in ('prompt', 'query', 'instruction'):
            if isinstance(row.get(key), str) and row[key].strip():
                return [{'role': 'user', 'content': row[key]}]
        raise ValueError('IF source requires messages/conversations or a string prompt/query/instruction')
    if not isinstance(messages, list):
        raise ValueError('IF conversations must be a list')
    result = []
    for message in messages:
        role = message.get('role', message.get('from'))
        role = {'human': 'user', 'gpt': 'assistant'}.get(role, role)
        content = message.get('content', message.get('value'))
        if role not in ('system', 'user') or not isinstance(content, str):
            raise ValueError('IF source does not begin with optional system then user')
        result.append({'role': role, 'content': content})
        if role == 'user':
            return result
    raise ValueError('IF source has no user message')

def convert_row(domain, row, index):
    extra = {'index': str(row.get('id', index)), 'split': 'train'}
    ground_truth = ''
    if domain == 'code':
        description = row.get('description')
        if not isinstance(description, str) or not description.strip():
            raise ValueError('Codeforces description is missing')
        if row.get('interaction_format') or row.get('input_mode') not in (None, 'stdio'):
            raise ValueError('interactive/non-stdio Codeforces task is not supported')
        parts = [row.get('title', ''), description]
        for (key, title) in (('input_format', 'Input'), ('output_format', 'Output'), ('note', 'Note')):
            if row.get(key):
                parts.append(f'{title}\n{row[key]}')
        for sample in row.get('examples') or []:
            parts.append(f"Example input\n{sample['input']}\nExample output\n{sample['output']}")
        question = '\n\n'.join(parts)
        content = 'You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.\n\nQuestion: ' + question + '\n\nRead the inputs from stdin, solve the problem, and write the answer to stdout. Enclose your code within delimiters as follows.\n```python\n# YOUR CODE HERE\n```'
        prompt = [{'role': 'user', 'content': content}]
        (ability, source) = ('code', 'opd_codeforces')
    elif domain == 'if':
        prompt = first_user_prompt(row)
        (ability, source) = ('instruction_following', 'opd_ultradata_if')
    elif domain == 'tool':
        query = row.get('query')
        (tools, answers) = (row.get('tools'), row.get('answers'))
        tools = json.loads(tools) if isinstance(tools, str) else tools
        answers = json.loads(answers) if isinstance(answers, str) else answers
        if not isinstance(query, str) or not query.strip() or (not isinstance(tools, list)) or (not tools):
            raise ValueError('xLAM query/tools are missing')
        if not isinstance(answers, list) or any((not isinstance(t, dict) for t in tools)):
            raise ValueError('xLAM tools/answers have an invalid JSON schema')
        prompt = [{'role': 'system', 'content': FC_SYSTEM_PROMPT_TEMPLATE.format(tools_json=json.dumps(tools, indent=2, ensure_ascii=False))}, {'role': 'user', 'content': query}]
        ground_truth = json.dumps(answers, ensure_ascii=False)
        extra.update(n_tools=len(tools), n_calls=len(answers))
        (ability, source) = ('function_calling', 'xlam')
    else:
        raise ValueError(f'unknown domain: {domain}')
    extra['prompt_sha256'] = fingerprint('\n'.join((m['content'] for m in prompt)))
    return {'prompt': prompt, 'data_source': source, 'ability': ability, 'reward_model': {'ground_truth': ground_truth, 'style': 'rule'}, 'extra_info': extra}

def exclusion_hashes(root, spec):
    filename, = spec['files']
    path = root / 'eval/if/source' / filename
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo_id=spec['repo'], filename=filename,
                                    repo_type='dataset', revision=spec['revision']))
    if digest(path) != spec['sha256'][filename]:
        raise ValueError('Multi-IF exclusion CSV digest mismatch')
    hashes = set()
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            for turn in range(1, 4):
                text = row[f'turn_{turn}_prompt']
                if text.strip():
                    hashes.add(fingerprint(json.loads(text)['content']))
    return hashes

def json_array_rows(path):
    """Decode a JSON record array incrementally, retaining at most one record."""
    decoder = json.JSONDecoder()
    with Path(path).open() as stream:
        (buffer, eof) = ('', False)

        def advance():
            nonlocal buffer, eof
            chunk = stream.read(64 * 1024)
            buffer += chunk
            eof = not chunk

        def whitespace():
            nonlocal buffer
            buffer = buffer.lstrip()
            while not buffer and (not eof):
                advance()
                buffer = buffer.lstrip()
        whitespace()
        if not buffer.startswith('['):
            raise ValueError('local JSON source must be a list of records')
        buffer = buffer[1:]
        first = True
        while True:
            whitespace()
            if buffer.startswith(']'):
                buffer = buffer[1:]
                whitespace()
                if buffer:
                    raise ValueError('unexpected content after JSON source array')
                return
            if not first:
                if not buffer.startswith(','):
                    raise ValueError('JSON source array requires a comma or closing bracket')
                buffer = buffer[1:]
                whitespace()
            while True:
                try:
                    (value, end) = decoder.raw_decode(buffer)
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise
                    advance()
            if not isinstance(value, dict):
                raise ValueError('local JSON source must contain record objects')
            buffer = buffer[end:]
            yield value
            first = False

def source_rows(spec, source=None):
    if source:
        path = Path(source)
        if path.suffix == '.parquet':
            import pyarrow.parquet as pq
            parquet = pq.ParquetFile(path)
            columns = [name for name in CODE_COLUMNS if name in parquet.schema_arrow.names] if spec['repo'] == 'open-r1/codeforces' else None
            for batch in parquet.iter_batches(batch_size=PARQUET_BATCH_ROWS, columns=columns):
                yield from batch.to_pylist()
        elif path.suffix == '.jsonl':
            with path.open() as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
        else:
            yield from json_array_rows(path)
    else:
        from datasets import load_dataset
        yield from load_dataset(spec['repo'], spec['config'], split=spec['split'],
                                revision=spec['revision'], streaming=True)

def training_schema():
    import pyarrow as pa
    return pa.schema([('prompt', pa.list_(pa.struct([('role', pa.string()), ('content', pa.string())]))), ('data_source', pa.string()), ('ability', pa.string()), ('reward_model', pa.struct([('ground_truth', pa.string()), ('style', pa.string())])), ('extra_info', pa.struct([('index', pa.string()), ('split', pa.string()), ('prompt_sha256', pa.string()), ('n_tools', pa.int64()), ('n_calls', pa.int64())]))])

def parquet_row_count(path):
    """Read every output batch without materializing the complete dataset."""
    import pyarrow.parquet as pq
    return sum((batch.num_rows for batch in pq.ParquetFile(path).iter_batches(batch_size=PARQUET_BATCH_ROWS)))

def prepare(config, domain, root, limit=0, source=None, source_manifest=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError('limit must be a nonnegative integer')
    root = Path(root)
    if domain not in ('code', 'if', 'tool'):
        raise ValueError(f'unknown cross-domain training dataset: {domain}')
    spec = config['training'][domain]
    if source is not None and source_manifest is not None:
        raise ValueError('source-file and source-manifest are mutually exclusive')
    manifest = None
    manifest_sha = None
    if source_manifest is not None:
        from .snapshots import RECEIPT, verify_snapshot
        source_manifest = Path(source_manifest)
        if source_manifest.is_dir():
            source_manifest = source_manifest / RECEIPT
        manifest = verify_snapshot(source_manifest, spec=spec)
        if manifest.get('domain') != domain:
            raise ValueError('source manifest domain differs from the requested domain')
        manifest_sha = digest(source_manifest)
    path = root / 'datasets' / domain / 'train.parquet'
    receipt_path = path.with_suffix('.receipt.json')
    source_sha = digest(source) if source else None
    exclusion_spec = config['evaluation']['if'] if domain == 'if' else None
    exclusion_sha = exclusion_spec['sha256'][exclusion_spec['files'][0]] if exclusion_spec else None
    if path.exists() or receipt_path.exists():
        if not path.is_file() or not receipt_path.is_file():
            raise ValueError('existing training asset has no complete file/receipt pair; use a fresh asset root')
        saved = json.loads(receipt_path.read_text())
        expected = {'domain': domain, 'source': spec, 'limit': limit, 'source_file_sha256': source_sha, 'source_verified_pinned': source is None, 'source_manifest_sha256': manifest_sha, 'multiif_exclusion_sha256': exclusion_sha}
        if any((saved.get(key) != value for (key, value) in expected.items())):
            raise ValueError('existing training asset selection/source differs; use a fresh asset root')
        if digest(path) != saved.get('sha256') or parquet_row_count(path) != saved.get('rows'):
            raise ValueError('existing training asset failed digest/row-count verification; use a fresh asset root')
        return dict(saved, reused=True)
    excluded = exclusion_hashes(root, exclusion_spec) if exclusion_spec else set()
    path.parent.mkdir(parents=True, exist_ok=True)
    (rejected, overlap, scanned, duplicates, accepted) = (0, 0, 0, 0, 0)
    source_exhausted = False
    schema = training_schema()

    def selected_rows():
        if manifest is None:
            yield from source_rows(spec, source)
        else:
            for filename in manifest['training_files']:
                yield from source_rows(spec, Path(source_manifest).parent / 'files' / filename)
    with tempfile.TemporaryDirectory(prefix='.prepare-', dir=path.parent) as temporary:
        tmp = Path(temporary) / 'train.parquet'
        seen = sqlite3.connect(str(Path(temporary) / 'seen.sqlite'))
        try:
            seen.execute('PRAGMA cache_size=-8192')
            seen.execute('CREATE TABLE prompts (sha256 TEXT PRIMARY KEY) WITHOUT ROWID')
            with pq.ParquetWriter(tmp, schema, compression='snappy') as writer:
                (batch, batch_chars) = ([], 0)
                for (index, raw) in enumerate(selected_rows()):
                    scanned += 1
                    try:
                        row = convert_row(domain, raw, index)
                    except (ValueError, KeyError, TypeError):
                        rejected += 1
                        continue
                    if any((fingerprint(m['content']) in excluded for m in row['prompt'] if m['role'] == 'user')):
                        overlap += 1
                        continue
                    inserted = seen.execute('INSERT OR IGNORE INTO prompts VALUES (?)', (row['extra_info']['prompt_sha256'],)).rowcount
                    if not inserted:
                        duplicates += 1
                        continue
                    batch.append(row)
                    accepted += 1
                    batch_chars += sum((len(message['content']) for message in row['prompt']))
                    batch_chars += len(row['reward_model']['ground_truth'])
                    if len(batch) >= PARQUET_BATCH_ROWS or batch_chars >= PREPARE_BATCH_CHARS:
                        writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                        (batch, batch_chars) = ([], 0)
                        seen.commit()
                    if limit and accepted >= limit:
                        break
                else:
                    source_exhausted = True
                if batch:
                    writer.write_table(pa.Table.from_pylist(batch, schema=schema))
            if not accepted:
                raise ValueError(f'no valid {domain} rows prepared; scanned={scanned}, schema_rejected={rejected}')
            if parquet_row_count(tmp) != accepted:
                raise ValueError('parquet readback row count mismatch')
            tmp.replace(path)
        finally:
            seen.close()
    receipt = {'schema_version': 2, 'domain': domain, 'rows': accepted, 'scanned': scanned, 'schema_rejected': rejected, 'multiif_exact_overlaps_excluded': overlap, 'duplicate_prompts_excluded': duplicates, 'source_exhausted': source_exhausted, 'full_selected_split': limit == 0 and source_exhausted and (source is None), 'limit': limit, 'selection': 'first valid distinct prompts in pinned source order', 'source': spec, 'source_verified_pinned': source is None, 'source_file_sha256': source_sha, 'source_manifest_sha256': manifest_sha, 'multiif_exclusion_sha256': exclusion_sha, 'source_note': 'User-supplied local source identity is unverified against Hub revision' if source else 'Verified complete commit-pinned local snapshot, selected training split' if manifest else 'Hub commit-pinned streaming read', 'sha256': digest(path), 'reward_note': 'Distillation-only training prompts; no ground-truth task reward is used.'}
    save_json(receipt_path, receipt)
    return receipt
