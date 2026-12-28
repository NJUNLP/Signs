"""Prepare the pinned evaluation runner and bundled Multi-IF checkers."""
from __future__ import annotations
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from ..config import ROOT as REPO, digest, write_json
PROTOCOL_PATH = REPO / 'configs/evaluation.json'
OPENCOMPASS_REVISION = '8522274b4e295690a2a2a31fc538716ba78423e0'
OPENCOMPASS_FILES = ('instructions_util.py', 'instructions.py', 'instructions_registry.py', 'evaluation_main.py')
CHECKER_BUNDLE = REPO / 'third_party/multiif'

def materialize_sources(root: Path) -> dict:
    """Fetch the fixed public evaluator and materialize its pinned checkers."""
    protocol = json.loads(PROTOCOL_PATH.read_text())
    upstream = protocol['upstream']
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    receipt_path = root / 'sources.json'
    fetch_url = upstream['repository']
    target = root / 'One-Shot-OPD'
    revision = upstream['revision']
    if target.exists():
        head = subprocess.check_output(['git', '-C', str(target), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = subprocess.check_output(['git', '-C', str(target), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()
        if head != revision or dirty:
            raise ValueError('Existing upstream checkout differs from the pinned clean revision; choose a new source root')
    else:
        staging = Path(tempfile.mkdtemp(prefix='.opd-source-', dir=root))
        try:
            subprocess.run(['git', 'init', '--quiet', str(staging)], check=True)
            subprocess.run(['git', '-C', str(staging), 'fetch', '--quiet', '--depth', '1', fetch_url, revision], check=True)
            subprocess.run(['git', '-C', str(staging), 'checkout', '--quiet', '--detach', 'FETCH_HEAD'], check=True)
            head = subprocess.check_output(['git', '-C', str(staging), 'rev-parse', 'HEAD'], text=True).strip()
            if head != revision:
                raise ValueError('Upstream source revision mismatch')
            staging.rename(target)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    compass = root / 'opencompass'
    source_dir = compass / 'opencompass/datasets/MultiIF'
    source_dir.mkdir(parents=True, exist_ok=True)
    bundle = json.loads((CHECKER_BUNDLE / 'manifest.json').read_text())
    if bundle['upstream_revision'] != OPENCOMPASS_REVISION or set(bundle['files']) != set(OPENCOMPASS_FILES):
        raise ValueError('Bundled Multi-IF checker identity differs from the fixed protocol')
    hashes = {}
    for name in OPENCOMPASS_FILES:
        relative = 'opencompass/datasets/MultiIF/' + name
        dest = source_dir / name
        source = CHECKER_BUNDLE / name
        expected = bundle['files'][name]
        if digest(source) != expected:
            raise ValueError(f'Bundled checker checksum mismatch: {name}')
        if dest.exists():
            if digest(dest) != expected:
                raise ValueError(f'Unverified existing checker file: {dest}; choose a new source root')
        else:
            compile(source.read_bytes(), str(dest), 'exec')
            with tempfile.NamedTemporaryFile(dir=dest.parent, prefix='.checker-', delete=False) as handle:
                temp = Path(handle.name)
                handle.write(source.read_bytes())
            temp.replace(dest)
        hashes[relative] = digest(dest)
    license_source = CHECKER_BUNDLE / 'LICENSE'
    license_target = compass / 'LICENSE'
    license_hash = bundle['license']['sha256']
    if digest(license_source) != license_hash:
        raise ValueError('Bundled checker license checksum mismatch')
    if license_target.exists() and digest(license_target) != license_hash:
        raise ValueError('Existing checker license differs from the fixed bundle')
    if not license_target.exists():
        shutil.copyfile(license_source, license_target)
    receipt = {'status': 'source_ready', 'upstream_revision': revision, 'upstream_repository': upstream['repository'], 'upstream_fetch_url': fetch_url, 'upstream_root': str(target), 'opencompass_root': str(compass), 'opencompass_revision': OPENCOMPASS_REVISION, 'opencompass_files': hashes, 'opencompass_transport': 'bundled_pinned_files', 'opencompass_license_sha256': license_hash}
    write_json(receipt_path, receipt)
    return receipt
