"""Download models and datasets and check their revisions or hashes."""
from __future__ import annotations
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from ..config import digest, load, verify_model_shards, write_json

ALL_DOMAINS = ('math', 'code', 'if', 'tool')
SNAPSHOT_DOMAINS = ('code', 'if', 'tool')
SHA256_RE = re.compile(r'^[0-9a-f]{64}$')


def _require_sha256(value: str | None, label: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise ValueError(f'missing or invalid pinned SHA-256 for {label}')
    return value


def _write_text_atomic(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=target.parent,
                                     prefix=f'.{target.name}.', delete=False) as handle:
        temp = Path(handle.name)
        handle.write(text)
    try:
        temp.replace(target)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def _stage_verified(target: Path, populate, expected_sha: str, label: str, *, validate=None) -> str:
    expected = _require_sha256(expected_sha, label)
    if target.is_file() and digest(target) == expected:
        if validate is not None:
            validate(target)
        return expected
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f'.{target.name}.', delete=False) as handle:
        temp = Path(handle.name)
    try:
        populate(temp)
        if digest(temp) != expected:
            raise ValueError(f'{label} digest differs from the pinned SHA-256')
        if validate is not None:
            validate(temp)
        temp.replace(target)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return expected


def models(args) -> dict:
    registry = load('assets.json')['models']
    if args.roles is not None:
        keys = [part.strip() for part in args.roles.split(',') if part.strip()]
        if not keys:
            raise ValueError('empty --roles list')
        unknown = [key for key in keys if key not in registry]
        if unknown:
            raise ValueError(f'unknown model key(s): {", ".join(unknown)}; valid keys: {", ".join(registry)}')
    else:
        keys = list(registry)
    root = Path(args.root)
    results = {}
    for key in keys:
        spec = registry[key]
        target = root / spec['directory']
        receipt = target / 'opd-source.json'
        if receipt.is_file():
            saved = json.loads(receipt.read_text())
            if saved.get('repo') != spec['repo'] or saved.get('revision') != spec['revision']:
                raise ValueError(
                    f'existing {key} directory at {target} has a different model/revision; use a fresh models root'
                )
            verify_model_shards(target, key)
            results[key] = {'directory': str(target), 'repo': spec['repo'],
                            'revision': spec['revision'], 'reused': True}
            continue
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=spec['repo'], revision=spec['revision'], local_dir=target)
        verify_model_shards(target, key)
        write_json(receipt, spec)
        results[key] = {'directory': str(target), 'repo': spec['repo'],
                        'revision': spec['revision'], 'reused': False}
    return results


def snapshot(args) -> dict:
    from .snapshots import download
    if args.domain == 'math':
        raise ValueError('Math uses its pinned prepared parquet; run: prepare training --domain math')
    if args.domain == 'all':
        return {domain: download(domain, args.root) for domain in SNAPSHOT_DOMAINS}
    return download(args.domain, args.root)


def _prepare_math_training(config: dict, root: Path, *, source_file=None, source_manifest=None, limit: int = 0) -> dict:
    if source_manifest:
        raise ValueError('Math accepts its pinned parquet through --source-file')
    if limit:
        raise ValueError('Math uses the frozen complete DAPO parquet; --limit is not supported for math')
    import pyarrow.parquet as pq
    spec = config['training']['math']
    expected_sha = _require_sha256(spec.get('sha256'), 'training/math')
    expected_rows = spec['expected_rows']
    target = root / 'datasets/math/train.parquet'
    receipt_path = target.with_suffix('.receipt.json')
    if target.exists() or receipt_path.exists():
        if not target.is_file() or not receipt_path.is_file():
            raise ValueError('existing Math training asset has no complete file/receipt pair; use a fresh asset root')
        saved = json.loads(receipt_path.read_text())
        if (saved.get('domain') != 'math' or saved.get('source') != spec or
                saved.get('sha256') != expected_sha or saved.get('rows') != expected_rows or
                digest(target) != expected_sha or pq.read_metadata(target).num_rows != expected_rows):
            raise ValueError('existing Math training asset differs or failed verification; use a fresh asset root')
        return {**saved, 'reused': True}

    def verify_rows(path: Path) -> None:
        if pq.read_metadata(path).num_rows != expected_rows:
            raise ValueError('Math training row count differs from the pinned DAPO parquet')

    if source_file:
        populate = lambda dest: shutil.copyfile(source_file, dest)
    else:
        populate = lambda dest: urllib.request.urlretrieve(spec['url'], dest)
    _stage_verified(target, populate, expected_sha, 'training/math', validate=verify_rows)
    receipt = {
        'schema_version': 2,
        'domain': 'math',
        'rows': expected_rows,
        'sha256': expected_sha,
        'source': spec,
        'source_verified_pinned': True,
        'source_file_sha256': expected_sha if source_file else None,
        'reward_note': 'Distillation-only training prompts; no ground-truth task reward is used.',
    }
    write_json(receipt_path, receipt)
    return receipt


def _prepare_domain_training(config: dict, domain: str, root: Path, *, limit: int = 0,
                             source_file=None, source_manifest=None) -> dict:
    if domain == 'math':
        return _prepare_math_training(config, root, source_file=source_file,
                                      source_manifest=source_manifest, limit=limit)
    from .assets import prepare
    manifest = source_manifest
    if source_file is None and manifest is None:
        from .snapshots import download
        manifest = Path(download(domain, root)['receipt'])
    return prepare(config, domain, root, limit=limit, source=source_file, source_manifest=manifest)


def training(args) -> dict:
    config = load('assets.json')
    root = Path(args.root)
    if args.domain == 'custom':
        from .custom import prepare_training
        return prepare_training(args)
    if args.domain == 'all':
        if args.source_file is not None or args.source_manifest is not None:
            raise ValueError('--source-file and --source-manifest require a single --domain')
        return {
            domain: _prepare_domain_training(config, domain, root, limit=args.limit)
            for domain in ALL_DOMAINS
        }
    return _prepare_domain_training(
        config, args.domain, root, limit=args.limit,
        source_file=args.source_file, source_manifest=args.source_manifest,
    )


def _expected_eval_outputs(domain: str, data: Path, spec: dict, protocols: dict) -> list[Path]:
    if domain == 'math':
        return [data / bench / 'test.jsonl' for bench in spec]
    if domain == 'code':
        return [data / 'test6.jsonl']
    if domain == 'if':
        return [data / 'eval_3turn.parquet']
    return [data / subset / 'test.parquet' for subset in protocols['tool']['subsets']]


def _prepare_domain_evaluation(domain: str, root: Path, source_root: Path | None,
                               eval_registry: dict, eval_protocols: dict) -> dict:
    spec = eval_registry[domain]
    data = root / 'eval' / domain
    receipt_path = data / 'assets_receipt.json'
    expected_outputs = _expected_eval_outputs(domain, data, spec, eval_protocols)
    if receipt_path.exists():
        if not receipt_path.is_file():
            raise ValueError(f'invalid {domain} evaluation receipt; use a fresh asset root')
        saved = json.loads(receipt_path.read_text())
        saved_outputs = saved.get('outputs')
        if (saved.get('schema_version') == 2 and saved.get('domain') == domain and
                saved.get('source') == spec and isinstance(saved_outputs, dict) and
                all(p.is_file() and saved_outputs.get(str(p.relative_to(data))) == digest(p)
                    for p in expected_outputs)):
            return {**saved, 'reused': True}
        raise ValueError(f'existing {domain} evaluation assets are incomplete or differ; use a fresh asset root')

    if domain == 'math':
        from .math_data import load_source, normalize_rows
        benchmarks = {}
        for bench, source in spec.items():
            local = data / 'source' / source['file']
            source_sha = _stage_verified(
                local,
                lambda dest, url=source['url']: urllib.request.urlretrieve(url, dest),
                source.get('sha256'),
                f'evaluation/math/{bench}',
            )
            rows = normalize_rows(load_source(local), bench)
            target = data / bench / 'test.jsonl'
            _write_text_atomic(target, ''.join(json.dumps(row) + '\n' for row in rows))
            benchmarks[bench] = {
                'source': source,
                'source_sha256': source_sha,
                'normalized_sha256': digest(target),
                'rows': len(rows),
            }
        outputs = {str(p.relative_to(data)): digest(p) for p in expected_outputs}
        receipt = {'schema_version': 2, 'domain': 'math', 'source': spec,
                   'benchmarks': benchmarks, 'outputs': outputs}
        write_json(receipt_path, receipt)
        return receipt

    prep_script = None
    if domain in ('if', 'tool'):
        if source_root is None:
            raise ValueError('prepare evaluation sources first with: bash scripts/opd.sh sources')
        upstream = Path(source_root) / 'One-Shot-OPD'
        script_name = 'prepare_multiif_eval.py' if domain == 'if' else 'prepare_bfcl_eval.py'
        prep_script = upstream / 'data/prep' / script_name
        if not prep_script.is_file():
            raise ValueError(
                f'missing pinned evaluation prep script {prep_script}; '
                'run: bash scripts/opd.sh sources'
            )

    sha_map = spec.get('sha256') or {}
    for filename in spec['files']:
        _require_sha256(sha_map.get(filename), f'evaluation/{domain}/{filename}')

    from huggingface_hub import hf_hub_download
    for filename in spec['files']:
        target = data / (filename if domain == 'code' else 'source/' + filename)

        def fetch(dest: Path, fname=filename) -> None:
            fetched = Path(hf_hub_download(
                repo_id=spec['repo'], repo_type='dataset', revision=spec['revision'], filename=fname,
            ))
            shutil.copyfile(fetched, dest)

        _stage_verified(target, fetch, sha_map[filename], f'evaluation/{domain}/{filename}')

    if domain == 'if':
        subprocess.run([sys.executable, str(prep_script),
                        '--src', str(data / 'source/multiIF_20241018.csv'),
                        '--out', str(data / 'eval_3turn.parquet')], check=True)
    elif domain == 'tool':
        subprocess.run([sys.executable, str(prep_script),
                        '--src', str(data / 'source'),
                        '--out-dir', str(data)], check=True)

    missing = [str(p.relative_to(data)) for p in expected_outputs if not p.is_file()]
    if missing:
        raise ValueError(f'{domain} evaluation preparation missed expected output(s): {", ".join(missing)}')
    outputs = {str(p.relative_to(data)): digest(p) for p in expected_outputs}
    receipt = {'schema_version': 2, 'domain': domain, 'source': spec, 'outputs': outputs}
    write_json(receipt_path, receipt)
    return receipt


def evaluation(args) -> dict:
    eval_registry = load('assets.json')['evaluation']
    eval_protocols = load('evaluation.json')['domains']
    root = Path(args.root)
    source_root = getattr(args, 'source_root', None)
    if args.domain == 'all':
        return {
            domain: _prepare_domain_evaluation(domain, root, source_root, eval_registry, eval_protocols)
            for domain in ALL_DOMAINS
        }
    return _prepare_domain_evaluation(args.domain, root, source_root, eval_registry, eval_protocols)
