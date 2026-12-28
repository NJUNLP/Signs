"""Download and verify training data for code, instruction following, and tool use."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil
from ..config import ROOT as REPO, digest, write_json
RAW_CONFIG = REPO / 'configs/raw_sources.json'
ASSET_CONFIG = REPO / 'configs/assets.json'
RECEIPT = 'snapshot.receipt.json'

def inventory_hash(files: list[dict]) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def payload_path(root: Path, name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts or relative.as_posix() != name:
        raise ValueError('unsafe raw snapshot filename')
    result = root / 'files' / relative
    if result.is_symlink() or root.resolve() not in result.resolve().parents:
        raise ValueError('raw snapshot file escapes its root')
    return result

def verify_file(path: Path, entry: dict) -> str:
    if not path.is_file() or path.stat().st_size != entry['bytes']:
        raise ValueError(f"missing or wrong-sized source file: {entry['path']}")
    sha = digest(path)
    if entry.get('hub_lfs_sha256'):
        if sha != entry['hub_lfs_sha256']:
            raise ValueError(f"Hub LFS SHA256 mismatch: {entry['path']}")
    else:
        blob = hashlib.sha1(f"blob {entry['bytes']}\x00".encode())
        with path.open('rb') as stream:
            for block in iter(lambda : stream.read(1024 * 1024), b''):
                blob.update(block)
        if blob.hexdigest() != entry.get('hub_blob_id'):
            raise ValueError(f"Hub Git blob mismatch: {entry['path']}")
    return sha

def verify_snapshot(path: Path, spec: dict | None=None) -> dict:
    path = Path(path)
    receipt_path = path / RECEIPT if path.is_dir() else path
    root = receipt_path.parent
    data = json.loads(receipt_path.read_text())
    domain = data.get('domain')
    assets = json.loads(ASSET_CONFIG.read_text())
    contract = json.loads(RAW_CONFIG.read_text())['domains'].get(domain)
    expected_source = assets['training'].get(domain)
    if spec is not None and spec != expected_source:
        raise ValueError('raw snapshot domain differs from the requested pinned source')
    if data.get('schema_version') != 1 or data.get('kind') != 'opd_raw_snapshot' or data.get('complete') is not True or (not contract) or (data.get('source') != expected_source):
        raise ValueError('raw snapshot is incomplete or has a different pinned source')
    for key in ('repo', 'revision', 'scope', 'training_files', 'splits', 'inventory_sha256'):
        if data.get(key) != contract[key]:
            raise ValueError(f'raw snapshot {key} differs from the frozen full configuration')
    if contract['inventory_sha256'] != inventory_hash(contract['files']):
        raise ValueError('frozen raw inventory checksum mismatch')
    if len(data.get('files', [])) != len(contract['files']):
        raise ValueError('raw snapshot is missing source files')
    for (actual, expected) in zip(data['files'], contract['files']):
        if {key: actual.get(key) for key in expected} != expected:
            raise ValueError('raw file list differs from the frozen full configuration')
        sha = verify_file(payload_path(root, expected['path']), expected)
        if actual.get('sha256') != sha:
            raise ValueError(f"raw snapshot receipt hash mismatch: {expected['path']}")
    return data

def safe_error(text: str) -> str:
    text = re.sub('https?://[^\\s\\"<>]+', '[URL]', text)
    text = re.sub('hf_[A-Za-z0-9]{15,}', '[REDACTED]', text)
    lines = [line for line in text.splitlines() if 'Error' in line or 'error' in line]
    return (lines[-1] if lines else 'Hugging Face CLI download failed')[:700]

def _download_one(domain: str, contract: dict, root: Path, entry: dict) -> dict:
    target = payload_path(root, entry['path'])
    if target.exists():
        sha = verify_file(target, entry)
        return {**entry, 'sha256': sha}
    from huggingface_hub import hf_hub_download
    try:
        hf_hub_download(repo_id=contract['repo'], filename=entry['path'], repo_type='dataset',
                        revision=contract['revision'], local_dir=root / 'files')
    except Exception as exc:
        raise ValueError(f"{domain}/{entry['path']}: {safe_error(str(exc))}") from None
    return {**entry, 'sha256': verify_file(target, entry)}

def download(domain: str, asset_root: Path, workers: int=4) -> dict:
    contract = json.loads(RAW_CONFIG.read_text())['domains'][domain]
    source = json.loads(ASSET_CONFIG.read_text())['training'][domain]
    if source['repo'] != contract['repo'] or source['revision'] != contract['revision']:
        raise ValueError('raw source contract differs from training source')
    root = asset_root.resolve() / 'raw' / domain
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.download.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('another process is downloading this raw domain') from exc
        if (root / RECEIPT).is_file():
            return {'status': 'raw_snapshot_verified', 'receipt': str(root / RECEIPT), 'snapshot': verify_snapshot(root, source), 'reused': True}
        missing_bytes = sum((item['bytes'] for item in contract['files'] if not payload_path(root, item['path']).exists()))
        if shutil.disk_usage(root).free < missing_bytes + 1024 ** 3:
            raise ValueError('insufficient local disk space for complete source configuration')
        print(f"OPD_RAW_DOWNLOAD domain={domain} files={len(contract['files'])} bytes={sum((f['bytes'] for f in contract['files']))}", flush=True)
        records = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(_download_one, domain, contract, root, item): item for item in contract['files']}
            try:
                for future in as_completed(pending):
                    item = future.result()
                    records[item['path']] = item
                    print(f"OPD_RAW_FILE_VERIFIED domain={domain} completed={len(records)}/{len(pending)} file={item['path']}", flush=True)
            except BaseException:
                for future in pending:
                    future.cancel()
                raise
        data = {'schema_version': 1, 'kind': 'opd_raw_snapshot', 'domain': domain, 'source': source, 'complete': True, **{key: contract[key] for key in ('repo', 'revision', 'scope', 'splits', 'training_files', 'inventory_sha256')}, 'files': [records[item['path']] for item in contract['files']]}
        write_json(root / RECEIPT, data)
        return {'status': 'raw_snapshot_verified', 'receipt': str(root / RECEIPT), 'snapshot': data, 'reused': False}
