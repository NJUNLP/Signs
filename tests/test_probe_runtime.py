"""Exercise the prepared veRL trainer loop with deterministic CPU worker responses."""
import importlib.util
import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    import numpy as np
except ImportError:
    np = None

from opd.config import resolve
from opd.probe import ProbeSpec, run_probe


@unittest.skipUnless(importlib.util.find_spec("verl"), "requires prepared veRL backend")
class ProbeRuntimeTests(unittest.TestCase):
    def test_token_mean_weights_ranks_by_valid_token_count(self):
        import torch
        from opd.training.actor import mean_tokens_per_rank

        # The two ranks contribute one and three valid tokens, respectively.
        def reduce_count(count):
            count.add_(3)

        with patch.object(torch.distributed, "is_initialized", return_value=True), \
             patch.object(torch.distributed, "get_world_size", return_value=2), \
             patch.object(torch.distributed, "all_reduce", side_effect=reduce_count), \
             patch.object(torch.cuda, "is_available", return_value=False):
            denom = mean_tokens_per_rank(torch.tensor([[1, 0, 0]]))
        self.assertEqual(denom, 2.)
        self.assertEqual((1 / denom - 3 / denom) / 2, -0.5)

    def test_full_vocabulary_worker_uses_only_configured_gradient_sources(self):
        import torch
        from opd.objectives import full_vocabulary as full

        class FixedLogits(torch.nn.Module):
            def __init__(self, row):
                super().__init__()
                self.row = torch.nn.Parameter(torch.tensor(row))

            def forward(self, input_ids, **kwargs):
                return SimpleNamespace(logits=self.row.expand(*input_ids.shape, -1))

        actor = SimpleNamespace(config=SimpleNamespace(ppo_epochs=1, entropy_coeff=0, use_kl_loss=False,
                                                      loss_agg_mode="token-mean"),
                                use_fused_kernels=False, use_ulysses_sp=False, use_remove_padding=True,
                                actor_module=FixedLogits([.1, .2, .4]), device_name="cpu")
        teacher = FixedLogits([.4, .1, .2])
        secondary = FixedLogits([.9, -.2, .1])
        worker = SimpleNamespace(world_size=1, ref_policy=SimpleNamespace(actor_module=teacher),
                                 base_ref_policy=SimpleNamespace(actor_module=secondary))
        inputs = dict(input_ids=torch.tensor([[2, 0, 1]]), attention_mask=torch.ones(1, 3),
                      position_ids=torch.arange(3)[None, :], response_mask=torch.ones(1, 1))
        setting = {"coefficient_sources": {"sign_model": "a", "magnitude_model": "a"},
                   "paths": {"teacher": "a", "second_teacher": "b"}}
        with patch.object(full, "_reference", worker), patch("opd.training.actor.training_setting", return_value=setting):
            loss, _, _ = full.micro_batch_loss(actor, inputs, 1., True)
            logp = actor.actor_module.row.log_softmax(0)
            expected = (logp.exp() * (logp - teacher.row.detach().log_softmax(0))).sum()
            torch.testing.assert_close(torch.autograd.grad(loss, actor.actor_module.row)[0],
                                       torch.autograd.grad(expected, actor.actor_module.row)[0])
            setting["coefficient_sources"]["magnitude_model"] = "b"
            swapped, _, _ = full.micro_batch_loss(actor, inputs, 1., True)
            p = logp.detach().exp()
            gaps = (teacher.row.log_softmax(0) - logp).sign() * (secondary.row.log_softmax(0) - logp).abs()
            expected_gradient = -p * (gaps - (p * gaps).sum())
            torch.testing.assert_close(torch.autograd.grad(swapped, actor.actor_module.row)[0], expected_gradient)
            worker.base_ref_policy = None
            with self.assertRaisesRegex(RuntimeError, "magnitude teacher"):
                full.micro_batch_loss(actor, inputs, 1., True)

    def test_training_probes_on_the_same_rollout(self):
        import torch
        from omegaconf import OmegaConf
        from verl import DataProto
        from verl.trainer import main_ppo
        from verl.trainer.ppo import core_algos, ray_trainer
        from verl.trainer.ppo.ray_trainer import RayPPOTrainer
        from opd.diagnostics.tokens import summarize_rollout_npz
        from opd.training.runtime import install_driver_hooks

        settings = {
            "baseline": resolve("math-7b"),
            "observer": resolve("math-7b", observer_teacher="math_teacher"),
            "standard": resolve("math-7b", transform="standard"),
            "swap": resolve("math-7b", magnitude_teacher="math_teacher"),
            "named_swap": resolve("math-7b", transform="sign_swap", observer_teacher="math_teacher"),
            "topk": resolve("math-deepcoder-top64"),
            "topk_observer": resolve("math-deepcoder-top64", observer_teacher="math_teacher"),
            "entropy": resolve("math-7b", probe={"selection": "top_entropy", "sign_operation": "mask"}),
            "rl_shift": resolve("math-7b-rl400", probe={"preset": "top20-rl-shift-mask"}),
        }
        student = torch.tensor([[-1., -2., -3., -4., -5.]], dtype=torch.bfloat16)
        primary = torch.full_like(student, -.006)
        secondary = torch.full_like(student, -7.25)
        base_policy = torch.tensor([[-1., -2., -3., -4., -0.25]], dtype=torch.bfloat16)
        entropy = torch.tensor([[1., 2., 5., 4., 3.]])
        ids = torch.arange(7).unsqueeze(0)
        output_batch = {"input_ids": ids, "responses": ids[:, 2:], "attention_mask": torch.ones_like(ids)}
        config = OmegaConf.create({
            "algorithm": {"adv_estimator": "opd", "gamma": 1., "lam": 1., "use_kl_in_reward": False},
            "global_profiler": {"steps": None, "profile_continuous_steps": False},
            "actor_rollout_ref": {"actor": {"loss_agg_mode": "token-mean"},
                                  "rollout": {"n": 1, "multi_turn": {"enable": False}}},
            "trainer": {"project_name": "test", "experiment_name": "test", "logger": [],
                        "total_epochs": 1, "critic_warmup": 0, "balance_batch": False,
                        "esi_redundant_time": 0, "save_freq": -1},
            "reward_model": {"launch_reward_fn_async": False}, "data": {},
        })

        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            stack.enter_context(patch.object(RayPPOTrainer, "init_workers", lambda self: None))
            stack.enter_context(patch.object(RayPPOTrainer, "_opd_driver_hooks_installed", False, create=True))
            stack.enter_context(patch.dict(core_algos.ADV_ESTIMATOR_REGISTRY))
            stack.enter_context(patch.object(main_ppo, "need_reference_policy"))
            stack.enter_context(patch.object(ray_trainer, "need_reference_policy"))
            install_driver_hooks()
            weights = {}
            for arm, setting in settings.items():
                with self.subTest(arm=arm):
                    directory = root / arm
                    directory.mkdir()
                    path = directory / "resolved.json"
                    setting["paths"] = {k: setting[k] for k in ("teacher", "second_teacher")}
                    if setting.get("base_policy"):
                        setting["paths"]["base_policy"] = setting["base_policy"]
                    path.write_text(json.dumps(setting))
                    driver = object.__new__(RayPPOTrainer)
                    driver.config = config
                    driver.total_training_steps = 1
                    driver.val_reward_fn = None
                    driver.use_reference_policy = driver.use_ref_retokenization = True
                    driver.use_base_models = arm == "rl_shift"
                    driver.ref_in_actor = driver.async_rollout_mode = False
                    driver.use_critic = driver.use_rm = False
                    driver.use_context_distillation = driver.use_ref_solution_distillation = False
                    driver._load_checkpoint = driver._start_profiling = driver._stop_profiling = Mock()
                    driver.resource_pool_manager = Mock()
                    driver.resource_pool_manager.get_n_gpus.return_value = 1
                    driver.reward_fn = lambda *a, **kw: {"reward_tensor": torch.zeros_like(student)}
                    prompt = ids[:, :2]
                    dataset = [{"input_ids": prompt, "attention_mask": torch.ones_like(prompt),
                                "position_ids": torch.arange(2)[None, :]}]
                    driver.train_dataloader = torch.utils.data.DataLoader(dataset, batch_size=None)
                    actor = driver.actor_rollout_wg = Mock()
                    actor.generate_sequences.return_value = DataProto.from_dict(
                        tensors=dict(output_batch), meta_info={"timing": {}})
                    old = {"old_log_probs": student, "entropys": entropy}
                    first, second = {"ref_log_prob": primary}, {"base_ref_log_prob": secondary}
                    if setting["top_k"]:
                        shape = (1, 5, setting["top_k"])
                        old.update(student_top_k_ids=torch.arange(shape[-1]).expand(shape),
                                   student_top_k_log_probs=student.unsqueeze(-1).expand(shape))
                        first.update(teacher_on_student_log_probs=primary.unsqueeze(-1).expand(shape),
                                     topk_overlap_counts=torch.full((1, 5), 3, dtype=torch.int16))
                        second["secondary_on_student_log_probs"] = secondary.unsqueeze(-1).expand(shape)
                    actor.compute_log_prob.return_value = DataProto.from_dict(tensors=old)
                    actor.compute_base_log_prob.return_value = DataProto.from_dict(tensors={"base_log_prob": base_policy})
                    def score(batch):
                        torch.testing.assert_close(batch.batch["input_ids"], ids)
                        self.assertNotIn("ref_input_ids", batch.batch)
                        return DataProto.from_dict(tensors=first)
                    driver.ref_policy_wg = Mock()
                    driver.ref_policy_wg.compute_ref_log_prob.side_effect = score
                    driver.ref_policy_wg.compute_base_ref_log_prob.return_value = DataProto.from_dict(tensors=second)
                    def update(batch):
                        weights[arm] = batch.batch["opd_teacher_advantages"].clone()
                        return SimpleNamespace(meta_info={"metrics": {}})
                    actor.update_actor = update
                    with patch.dict(os.environ, OPD_RESOLVED_CONFIG=str(path), OPD_METADATA_ROOT=str(directory)):
                        driver.init_workers()
                        driver.fit()
                    evidence = directory / "coefficients/step_00000001.npz"
                    if arm != "topk":
                        with np.load(evidence) as arrays:
                            np.testing.assert_array_equal(arrays["entropys"], entropy)
                    if arm in ("observer", "topk_observer"):
                        saved = json.loads(evidence.with_suffix(".json").read_text())
                        replay = summarize_rollout_npz(evidence)["advantage_diagnostics"]
                        self.assertEqual(saved["dual_teacher_diagnostics"], replay)
                        self.assertEqual(replay["comparison"]["disagreement_count"], 5)
                    if arm == "entropy":
                        with np.load(evidence) as arrays:
                            replay = run_probe(arrays["old_log_probs"], arrays["ref_log_prob"],
                                               arrays["base_ref_log_prob"], arrays["response_mask"],
                                               ProbeSpec(selection="top_entropy", sign_operation="mask"),
                                               student_entropy=arrays["entropys"])
                            np.testing.assert_array_equal(replay.coefficients, arrays["opd_teacher_advantages"])
                            np.testing.assert_array_equal(arrays["probe_target"], [[False, False, True, False, False]])
                    if arm == "rl_shift":
                        saved = json.loads(evidence.with_suffix(".json").read_text())
                        replay_diag = summarize_rollout_npz(evidence)["advantage_diagnostics"]
                        self.assertEqual(saved["dual_teacher_diagnostics"], replay_diag)
                        self.assertEqual(replay_diag["rl_shift"]["top20_disagreement_count"], 1)
                        metrics = saved["actor_update_metrics"]
                        self.assertEqual(metrics["rl_shift/disagreement_rate_in_top20"], 1.)
                        self.assertIn("diag/disagreement_rate_in_ref_top20", metrics)
                        actor.compute_base_log_prob.assert_called_once()
                        driver.ref_policy_wg.compute_base_ref_log_prob.assert_called_once()
                        with np.load(evidence) as arrays:
                            self.assertIn("base_log_prob", arrays)
                            replay = run_probe(arrays["old_log_probs"], arrays["ref_log_prob"],
                                               arrays["base_ref_log_prob"], arrays["response_mask"],
                                               ProbeSpec.from_dict({"preset": "top20-rl-shift-mask"}),
                                               base_policy=arrays["base_log_prob"])
                            np.testing.assert_array_equal(replay.coefficients, arrays["opd_teacher_advantages"])
                            np.testing.assert_array_equal(arrays["probe_target"], [[False, False, False, False, True]])
            torch.testing.assert_close(weights["baseline"], weights["observer"], rtol=0, atol=0)
            torch.testing.assert_close(weights["baseline"], weights["standard"], rtol=0, atol=0)
            torch.testing.assert_close(weights["swap"], weights["named_swap"], rtol=0, atol=0)
            torch.testing.assert_close(weights["topk"], weights["topk_observer"], rtol=0, atol=0)
