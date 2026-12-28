"""Resolve the public experiment registry without importing GPU libraries."""
from __future__ import annotations
import copy
import hashlib
import importlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from .probe import ProbeSpec

ROOT = Path(__file__).resolve().parents[1]
OBJECTIVES = ("sampled_token_k1", "student_topk", "student_topk16", "student_topk64", "full_vocabulary")


def load_callable(name):
    module, sep, attr = name.partition(":")
    if not sep or not module or not attr.isidentifier():
        raise ValueError(f"expected module:function, got {name!r}")
    fn = getattr(importlib.import_module(module), attr, None)
    if not callable(fn):
        raise ValueError(f"{name!r} is not callable")
    return fn


def digest(path: Path | str) -> str:
    """Compute a streaming SHA-256 hex digest for a file."""
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path | str, value) -> None:
    """Atomically write formatted JSON to path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n'
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=target.parent,
                                     prefix=f'.{target.name}.', delete=False) as handle:
        temp = Path(handle.name)
        handle.write(payload)
    try:
        temp.replace(target)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def require_model_metadata(directory: Path | str, role: str) -> None:
    """Require config and tokenizer metadata files in a local model directory."""
    directory = Path(directory)
    missing = [name for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json')
               if not (directory / name).is_file()]
    if missing:
        raise ValueError(
            f'incomplete {role} model at {directory}: missing {", ".join(missing)}. '
            'Use a complete Hugging Face model snapshot and check OPD_MODELS_ROOT/OPD_MODEL_MAP in .env'
        )


def verify_model_shards(directory: Path | str, role: str) -> list[str]:
    """Verify required metadata and weight shard files for a local model snapshot."""
    directory = Path(directory)
    require_model_metadata(directory, role)
    shards: set[str] = set()
    for index in directory.glob('*.index.json'):
        shards.update(json.loads(index.read_text()).get('weight_map', {}).values())
    if not shards:
        shards = {p.name for p in directory.glob('*.safetensors')}
    if not shards:
        shards = {p.name for p in directory.glob('pytorch_model*.bin')}
    if not shards:
        raise ValueError(f'no model weights for {role}')
    for name in shards:
        if Path(name).is_absolute() or '..' in Path(name).parts or not (directory / name).is_file():
            raise ValueError(f'incomplete or unsafe model shard for {role}')
    return sorted(shards)


def workspace_paths():
    """Resolve machine-local paths exported by scripts/opd.sh from .env."""
    def path(name, default):
        value = Path(os.environ.get(name) or default).expanduser()
        if not value.is_absolute():
            raise ValueError(f'{name} must be an absolute path')
        return value
    work = path('OPD_WORK_ROOT', ROOT / 'output')
    return {
        'models': path('OPD_MODELS_ROOT', work / 'models'),
        'assets': path('OPD_ASSET_ROOT', work / 'assets'),
        'runtime': path('OPD_RUNTIME_ROOT', work / 'runtime'),
        'sources': path('OPD_SOURCE_ROOT', work / 'evaluation-sources'),
        'evidence': path('OPD_EVIDENCE_ROOT', work / 'runs'),
        'checkpoints': path('OPD_CHECKPOINT_ROOT', work / 'checkpoints'),
        'exports': path('OPD_EXPORT_ROOT', work / 'exports'),
    }


def run_paths(experiment, *, smoke=False, seed=42, run_name=None):
    """Keep matching training, checkpoint, export and evaluation paths together."""
    if type(seed) is not int or seed < 0:
        raise ValueError('training seed must be nonnegative')
    name = run_name or f'{"smoke" if smoke else "full"}-s{seed}'
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
        raise ValueError('run-name must be a single name using letters, numbers, dot, dash or underscore')
    paths = workspace_paths()
    return {key: paths[key] / experiment / name for key in ('evidence', 'checkpoints', 'exports')}


def load(name):
    return json.loads((ROOT / 'configs' / name).read_text())


TOP_K = {"student_topk16": 16, "student_topk64": 64}
RUN_NAME_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')


def load_mapping_file(path: Path | str) -> dict:
    """Load a JSON (or YAML, when PyYAML is installed) mapping file."""
    target = Path(path).expanduser()
    text = target.read_text(encoding='utf-8')
    if target.suffix.lower() in ('.yaml', '.yml'):
        try:
            import yaml
        except ImportError as exc:
            raise ValueError('YAML config files require PyYAML; install pyyaml or use JSON') from exc
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f'{target} must contain a top-level mapping/object')
    return data


def _apply_probe_defaults(setting, options):
    # Code and IF retain the original magnitudes in the cross-domain probes.
    if setting["custom_recipe"] or setting["objective"] != "sampled_token_k1":
        return
    if setting["experiment"] not in ("code-default", "code-strong", "if-default", "if-strong"):
        return
    if options.get("preset") in (
        "top20-mask", "random20-mask", "top20-replace", "random20-replace",
        "top20-flip-rest", "random20-flip-rest",
    ) and options.get("magnitude_scale") is None and options.get("magnitude_operation") is None:
        options["magnitude_operation"] = "original"


def _validate_probe_reference_models(spec: ProbeSpec, student: str, reference: str, base_policy: str | None) -> None:
    if spec.requires_base_policy:
        if base_policy is None:
            raise ValueError("probe rank_by='historical_shift' requires a frozen base policy (pass --base-policy)")
        if reference == base_policy:
            raise ValueError("probe rank_by='historical_shift' requires distinct reference_teacher and base_policy")
        return
    uses_ref_gap = (
        spec.requires_distinct_teachers
        or (spec.uses_position_selection and spec.rank_by == "reference" and (
            spec.selection in ("top_mag", "bottom_mag") or spec.match in ("top_mag", "bottom_mag")
        ))
    )
    if uses_ref_gap and student == reference:
        raise ValueError(
            "student and reference_teacher are identical; pass --rank-by historical_shift with --base-policy "
            "(or use --preset top20-rl-shift-mask)"
        )


def _validate_model_ref(value: str, models: dict, label: str) -> str:
    if isinstance(value, str) and value in models:
        return value
    if isinstance(value, str) and value.strip() and Path(value).expanduser().is_absolute():
        return value
    raise ValueError(
        f'{label} must be a model key in configs/assets.json or an absolute local model path (got {value!r})'
    )


def recipe_fields(recipe):
    if isinstance(recipe, (str, Path)):
        path = Path(recipe).expanduser().resolve()
        fields = load_mapping_file(path)
        name = fields.pop("name", path.stem)
        base_dir = path.parent
    elif isinstance(recipe, dict):
        fields = copy.deepcopy(recipe)
        name = fields.pop("name", "custom")
        base_dir = Path.cwd()
    else:
        raise ValueError("recipe must be a file path or mapping")
    if not isinstance(name, str) or not RUN_NAME_RE.fullmatch(name):
        raise ValueError("recipe name must use letters, numbers, dot, dash or underscore")
    return name, fields, base_dir


def run_identity(name, recipe):
    """Locate a trained run even if training used CLI overrides to its recipe."""
    if recipe is None:
        return resolve(name)
    name, fields, _ = recipe_fields(recipe)
    registry = load("experiments.json")
    profile = registry["profiles"].get(fields.get("profile", "math"))
    if profile is None:
        raise ValueError("unknown recipe profile")
    return {"experiment": name, "seed": fields.get("seed", registry["defaults"]["seed"]),
            "domain": fields.get("domain", profile.get("domain", "custom"))}


def resolve(
    name: str | None = None,
    *,
    recipe: Path | dict | None = None,
    smoke=False,
    steps=None,
    seed=None,
    objective=None,
    top_k=None,
    model_keys=(),
    student=None,
    teacher=None,
    sign_teacher=None,
    magnitude_teacher=None,
    observer_teacher=None,
    base_policy=None,
    probe=None,
    transform=None,
    importance_threshold=None,
    disable_importance_correction=False,
    observe_gradients=None,
    teacher_temperature=None,
    save_frequency=None,
):
    from .objectives.transforms import resolve_transform_spec
    registry = load("experiments.json")
    if (name is None) == (recipe is None):
        raise ValueError("specify exactly one of a registered experiment name or a custom recipe")

    is_custom_recipe = recipe is not None
    recipe_data = None
    explicit_base_policy = base_policy is not None
    if is_custom_recipe:
        recipe_name, item, base_dir = recipe_fields(recipe)
        profile_name = item.pop("profile", "math")
        if profile_name not in registry["profiles"]:
            raise ValueError(f"unknown recipe profile {profile_name!r}; expected one of {sorted(registry['profiles'])}")
        raw_data = item.pop("data", None)
        if raw_data is not None:
            data_path = Path(raw_data).expanduser()
            recipe_data = str((data_path if data_path.is_absolute() else base_dir / data_path).resolve())
        recipe_probe = item.pop("probe", None)
        recipe_transform = item.pop("transform", None)
        if probe is None and transform is None and recipe_probe is not None and recipe_transform is not None:
            raise ValueError("recipe cannot specify both probe and transform")
        recipe_observer = item.pop("observer_teacher", None)
        recipe_base_policy = item.pop("base_policy", None)
        recipe_is_threshold = item.pop("importance_threshold", None)
        recipe_disable_is = item.pop("disable_importance_correction", False)
        if not isinstance(recipe_disable_is, bool):
            raise ValueError("disable_importance_correction must be a boolean")
        recipe_sign = item.pop("sign_teacher", None)
        recipe_magnitude = item.pop("magnitude_teacher", None)
        cli_coefficient_sources = sign_teacher is not None or magnitude_teacher is not None
        if sign_teacher is None:
            sign_teacher = recipe_sign
        if magnitude_teacher is None:
            magnitude_teacher = recipe_magnitude
        recipe_coordinates = item.pop("observe_gradients", None)
        if observe_gradients is None:
            observe_gradients = recipe_coordinates
        if probe is None and transform is None:
            probe = recipe_probe
        elif isinstance(probe, dict) and isinstance(recipe_probe, dict):
            probe = {**recipe_probe, **probe}
        if transform is None and probe is None:
            transform = recipe_transform
        if observer_teacher is None and probe is None and not cli_coefficient_sources:
            observer_teacher = recipe_observer
        elif probe is not None and recipe_observer is not None:
            item.setdefault("reference_teacher", recipe_observer)
        if base_policy is None:
            base_policy = recipe_base_policy
            explicit_base_policy = explicit_base_policy or (recipe_base_policy is not None)
        if importance_threshold is None and not disable_importance_correction:
            importance_threshold = recipe_is_threshold
            disable_importance_correction = recipe_disable_is
        result = {**registry["defaults"], **registry["profiles"][profile_name], **item}
        result.setdefault("domain", "custom")
        result["experiment"] = recipe_name
        result["custom_recipe"] = True
        if recipe_data is not None:
            result["recipe_data"] = recipe_data
    else:
        if name not in registry["experiments"]:
            raise ValueError(f"unknown experiment {name!r}")
        item = registry["experiments"][name].copy()
        result = {**registry["defaults"], **registry["profiles"][item.pop("profile")], **item}
        result["experiment"] = name
        result["custom_recipe"] = False

    if student is not None:
        result["student"] = student
    if teacher is not None:
        result["teacher"] = teacher
    if seed is not None:
        result["seed"] = seed
    if isinstance(result["seed"], bool) or not isinstance(result["seed"], int) or result["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if teacher_temperature is not None:
        result["teacher_temperature"] = teacher_temperature
    tt = result["teacher_temperature"]
    if isinstance(tt, bool) or not isinstance(tt, (int, float)) or not math.isfinite(tt) or tt <= 0:
        raise ValueError("teacher_temperature must be a positive finite number")
    result["teacher_temperature"] = float(tt)
    if save_frequency is not None:
        result["save_frequency"] = save_frequency
    sf = result["save_frequency"]
    if isinstance(sf, bool) or not isinstance(sf, int) or sf < 1:
        raise ValueError("save_frequency must be a positive integer")
    for field_name in ("batch", "mini_batch", "rollout_n", "steps"):
        val = result[field_name]
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"{field_name} must be a positive integer")
    if result["batch"] % result["mini_batch"] != 0:
        raise ValueError("batch must be divisible by mini_batch")
    recipe_k = result.pop("top_k", None)
    if recipe_k is not None and "objective" not in item:
        result["objective"] = "student_topk"
    if top_k is not None and objective is None:
        objective = "student_topk"
    elif top_k is None and objective in (None, "student_topk"):
        top_k = recipe_k
    if objective is not None:
        result["objective"] = objective
    if result["objective"] not in OBJECTIVES:
        raise ValueError(f"unknown objective {result['objective']!r}")
    if result["objective"] == "full_vocabulary" and result["teacher_temperature"] != 1.0:
        raise ValueError("teacher_temperature scaling is supported for sampled-token and Top-K OPD")
    models = set(load("assets.json")["models"]).union(model_keys)
    _validate_model_ref(result["student"], models, "student")
    default = _validate_model_ref(result["teacher"], models, "teacher")
    reference = _validate_model_ref(result.pop("reference_teacher", default), models, "reference_teacher")
    default_base_policy = result.pop("base_policy", None)
    if base_policy is None:
        base_policy = default_base_policy
    if base_policy is not None:
        base_policy = _validate_model_ref(base_policy, models, "base_policy")
    sign = _validate_model_ref(sign_teacher or default, models, "sign_teacher")
    magnitude = _validate_model_ref(magnitude_teacher or default, models, "magnitude_teacher")
    if observer_teacher is not None:
        observer_teacher = _validate_model_ref(observer_teacher, models, "observer_teacher")

    result.update(
        teacher=sign,
        second_teacher=magnitude,
        coefficient_sources={"sign_model": sign, "magnitude_model": magnitude},
    )
    if observer_teacher is not None:
        if result["objective"] == "full_vocabulary" and transform is None:
            raise ValueError("full-vocabulary observation requires a transform")
        if probe is not None:
            raise ValueError("use --reference-teacher instead of --observer-teacher with probe")
        if sign != magnitude:
            raise ValueError("--observer-teacher cannot be combined with distinct --sign-teacher and --magnitude-teacher")
        result["second_teacher"] = observer_teacher
        result["observer_teacher"] = observer_teacher
        result["coefficient_sources"]["observer_model"] = observer_teacher

    fixed_k = TOP_K.get(result["objective"])
    if result["objective"] == "student_topk" or top_k is not None:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("student_topk requires a positive integer top_k")
        if result["objective"] != "student_topk" and fixed_k != top_k:
            raise ValueError("top_k conflicts with objective")
    result["top_k"] = fixed_k or top_k or 0
    if result.get("observe_topk_overlap") and (
            result["top_k"] != 64 or probe is not None or
            transform is not None or sign != default or magnitude != default):
        raise ValueError("the DeepCoder overlap recipe uses the fixed Top-64 objective and teacher")
    if probe is not None and transform is not None:
        raise ValueError("use either probe or --transform, not both simultaneously")
    if probe is not None and (sign_teacher is not None or magnitude_teacher is not None):
        raise ValueError("use probed_teacher and reference_teacher to select probe sources")

    requires_base_policy = False
    if probe is not None:
        if isinstance(probe, ProbeSpec):
            spec = probe
            probed_teacher = default
            reference_teacher = probed_teacher if result["top_k"] != 0 else reference
            preset_name = None
        else:
            raw = dict(probe)
            probed_teacher = raw.pop("probed_teacher", None) or default
            reference_teacher = raw.pop("reference_teacher", None) or (
                probed_teacher if result["top_k"] != 0 else reference
            )
            preset_name = raw.get("preset")
            _apply_probe_defaults(result, raw)
            spec = ProbeSpec.from_dict(raw)
        _validate_model_ref(probed_teacher, models, "probed_teacher")
        _validate_model_ref(reference_teacher, models, "reference_teacher")
        if result["objective"] == "full_vocabulary":
            raise ValueError("use train for full-vocabulary cross-teacher sign swapping")
        if result["top_k"] != 0:
            operation = spec.sign_operation
            equalize_ok = operation == "keep" and spec.magnitude_operation == "equalize"
            original_ok = spec.magnitude_operation == "original" and spec.magnitude_scale == 1.0
            if (not (equalize_ok or original_ok) or
                    spec.requires_base_policy or
                    operation not in ("keep", "flip", "pos_only", "neg_only") or
                    (operation == "flip" and (spec.selection != "random" or
                                              spec.match is not None or
                                              spec.eligible not in ("all", "active"))) or
                    (operation != "flip" and (spec.selection is not None or spec.match is not None))):
                raise ValueError(
                    "Top-K probe supports magnitude equalization, random position flipping, and candidate sign filtering"
                )
            if probed_teacher != reference_teacher:
                raise ValueError("Top-K probe interventions use a single teacher")
        elif probed_teacher == reference_teacher and spec.requires_distinct_teachers:
            raise ValueError(
                "probe disagreement/agreement/replace requires distinct probed and reference teachers "
                "(pass --reference-teacher)"
            )
        if result["top_k"] == 0:
            _validate_probe_reference_models(spec, result["student"], reference_teacher, base_policy)
        if spec.requires_base_policy:
            requires_base_policy = True
        options = {**spec.to_dict(), "probed_teacher": probed_teacher, "reference_teacher": reference_teacher}
        if preset_name is not None:
            options["preset"] = preset_name
        result.update(probe=options, teacher=probed_teacher, second_teacher=reference_teacher)
        result["coefficient_sources"] = {
            "probed_model": result["teacher"], "reference_model": result["second_teacher"],
        }

    if transform is not None:
        resolved_transform = resolve_transform_spec(transform)
        if result["objective"] != "sampled_token_k1" and resolved_transform["name"] == "probe":
            raise ValueError("use the probe command for Top-K probes")
        if ":" in resolved_transform["name"] and sign != magnitude:
            raise ValueError("use observer_teacher for a plugin's second teacher")
        if resolved_transform["name"] == "standard" and sign != magnitude:
            raise ValueError("standard transform uses one training teacher; use sign_swap for distinct sources")
        if resolved_transform["name"] == "probe":
            _apply_probe_defaults(result, resolved_transform["params"])
            spec = ProbeSpec.from_dict(resolved_transform["params"])
            if spec.requires_distinct_teachers and result["second_teacher"] == result["teacher"]:
                raise ValueError("probe disagreement/agreement/replace requires distinct teachers")
            _validate_probe_reference_models(spec, result["student"], result["second_teacher"], base_policy)
            if spec.requires_base_policy:
                requires_base_policy = True
        if resolved_transform["name"] == "sign_swap" and result["second_teacher"] == result["teacher"]:
            raise ValueError("sign_swap transform requires a distinct second teacher via --observer-teacher or --magnitude-teacher")
        if resolved_transform["name"] == "sign_swap":
            result["coefficient_sources"]["magnitude_model"] = result["second_teacher"]
        result["transform"] = resolved_transform
        result["coefficient_sources"]["transform"] = resolved_transform["name"]

    if requires_base_policy or (explicit_base_policy and base_policy is not None):
        if result["objective"] != "sampled_token_k1":
            raise ValueError("--base-policy is supported only for --objective sampled_token_k1")
        result["base_policy"] = base_policy
        result["coefficient_sources"]["base_policy_model"] = base_policy

    if result["objective"] == "full_vocabulary" or (
        not is_custom_recipe and result["domain"] == "math" and result["top_k"] == 16
    ):
        # Math Top-16 and full-vocabulary runs use one optimizer update per rollout batch.
        result["mini_batch"] = result["batch"]
    if observe_gradients is not None:
        if type(observe_gradients) is not int or observe_gradients < 1:
            raise ValueError("observe_gradients requires a positive coordinate count")
        if result["objective"] != "sampled_token_k1":
            raise ValueError("gradient observation supports sampled-token OPD")
        if not is_custom_recipe and name == "math-sign-swap":
            # The gradient study uses four updates per step, the main swaps one.
            result["mini_batch"] = registry["profiles"]["math"]["mini_batch"]
        result.update(observe_gradients=observe_gradients, dynamic_batch=False)
    result["log_prob_floor"] = -10.0 if result["objective"] == "sampled_token_k1" else None
    result["advantage_clip"] = [-10.0, 10.0] if result["log_prob_floor"] is not None else None

    if importance_threshold is not None and disable_importance_correction:
        raise ValueError("cannot set both --importance-threshold and --no-importance-correction")
    if disable_importance_correction:
        result["importance_threshold"] = None
    elif importance_threshold is not None:
        if (isinstance(importance_threshold, bool) or
                not isinstance(importance_threshold, (int, float)) or
                not math.isfinite(importance_threshold) or importance_threshold <= 0):
            raise ValueError("--importance-threshold must be a positive number")
        if result["objective"] != "sampled_token_k1":
            raise ValueError("--importance-threshold applies only to --objective sampled_token_k1")
        result["importance_threshold"] = float(importance_threshold)
    else:
        result["importance_threshold"] = 5.0 if (
            result["domain"] != "math" and result["objective"] == "sampled_token_k1"
        ) else None

    if is_custom_recipe and steps is not None and not smoke:
        if steps < 1:
            raise ValueError("steps must be positive")
        result["steps"] = steps
    result['formal_protocol'] = copy.deepcopy(result)
    result['mode'] = 'smoke' if smoke else 'full'
    if steps is not None and not is_custom_recipe and (not smoke or not 1 <= steps <= 5):
        raise ValueError('step overrides are diagnostic only: use --smoke --steps 1..5')
    if smoke:
        if steps is not None and steps < 1:
            raise ValueError('steps must be positive')
        smoke_steps = steps or 2
        result.update(batch=8, mini_batch=8, response_tokens=256, steps=smoke_steps,
                      save_frequency=smoke_steps, compile=False, actor_token_budget=None,
                      rollout_token_budget=None, rollout_context_tokens=None)
    result['actor_updates_per_trainer_step'] = result['batch'] // result['mini_batch']
    result['step_unit'] = 'trainer_global_step'
    return result
