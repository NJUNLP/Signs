"""Prepare the pinned external training backend and its minimal OPD adapter."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import subprocess
from ..config import ROOT

COMMIT = "37371a4c31ad7947746200d234161769191f4748"
URL = "https://github.com/RUCBM/G-OPD.git"


def backend_identity():
    return {"upstream": COMMIT, "adapter": 8}


def prepare(destination: Path, source: Path | None = None) -> Path:
    destination = destination.resolve()
    receipt = destination / ".opd-backend.json"
    if receipt.exists():
        identity = json.loads(receipt.read_text())
        if identity != backend_identity():
            raise ValueError("backend identity differs; use a fresh runtime directory")
        return destination / "verl"
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("refusing to overwrite a nonempty runtime directory")
    if source is not None:
        source = source.resolve()
        actual = (source / "SOURCE_VERSION").read_text().strip() if (source / "SOURCE_VERSION").is_file() else subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if actual != COMMIT:
            raise ValueError("source is not the pinned public backend")
        if (source / ".git").exists() and subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
            raise ValueError("source backend contains local modifications")
        shutil.copytree(source, destination, ignore=shutil.ignore_patterns(".git"), dirs_exist_ok=True)
    else:
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", URL, str(destination)], check=True)
        subprocess.run(["git", "-C", str(destination), "checkout", "--detach", COMMIT], check=True)
    package = destination / "verl/verl"
    # The pinned trainer consumes the entropy metric and then drops its tensor.
    # Keep the same per-token values through the complete-rollout actor boundary.
    driver = package / "trainer/ppo/ray_trainer.py"
    source_text = driver.read_text()
    drop_entropy = '                            old_log_prob.batch.pop("entropys")\n'
    if source_text.count(drop_entropy) != 1:
        raise ValueError("pinned backend entropy handling differs")
    driver.write_text(source_text.replace(drop_entropy, ""))
    worker = package / "workers/fsdp_workers.py"
    module = ast.parse(worker.read_text())
    replacement = ast.parse((ROOT / "third_party/fsdp_methods.py.txt").read_text())
    methods = {node.name: node for node in replacement.body if isinstance(node, ast.FunctionDef)}
    cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "ActorRolloutRefWorker")
    found = {node.name for node in cls.body if isinstance(node, ast.FunctionDef)}
    if not set(methods).issubset(found):
        raise ValueError("pinned backend no longer exposes the expected worker methods")
    cls.body = [methods.get(node.name, node) if isinstance(node, ast.FunctionDef) else node for node in cls.body]
    init_model = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "init_model")
    init_model.body.extend(ast.parse(
        'from opd.training.actor import training_setting\n'
        'if self._is_ref and training_setting().get("objective") == "full_vocabulary":\n'
        '    from opd.objectives.full_vocabulary import register_reference\n'
        '    register_reference(self)\n'
    ).body)
    ast.fix_missing_locations(module)
    updated = ast.unparse(module) + "\n"
    compile(updated, str(worker), "exec")
    worker.write_text(updated)
    rollout_config = package / "workers/config/rollout.py"
    config_ast = ast.parse(rollout_config.read_text())
    config_class = next(n for n in config_ast.body if isinstance(n, ast.ClassDef) and n.name == "RolloutConfig")
    names = {n.target.id for n in config_class.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    for declaration in ("seed: int = 0", "log_prob_top_k: int = 0", "teacher_temperature: float = 1.0"):
        field = ast.parse(declaration).body[0]
        if field.target.id not in names:
            config_class.body.append(field)
    ast.fix_missing_locations(config_ast)
    rollout_config.write_text(ast.unparse(config_ast) + "\n")
    actor = package / "workers/actor/dp_actor.py"
    actor.write_text('"""OPD-only actor adapter; upstream license is retained by this runtime."""\nfrom opd.training.actor import OPDActor as DataParallelPPOActor\n')
    actor_init = package / "workers/actor/__init__.py"
    actor_init.write_text(actor_init.read_text().replace(
        'from .dp_actor import DataParallelPPOActor',
        'def __getattr__(name):\n    if name == "DataParallelPPOActor":\n        from .dp_actor import DataParallelPPOActor\n        return DataParallelPPOActor\n    raise AttributeError(name)'))
    receipt.write_text(json.dumps(backend_identity(), indent=2) + "\n")
    return destination / "verl"
