import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None

try:
    import torch
except ImportError:
    torch = None

from opd.eval.math import aggregate_counts, pass_at_k
from opd.probe import (
    PROBE_PRESETS,
    ProbeSpec,
    apply_intervention,
    apply_probe,
    eligible_mask,
    run_probe,
    select_positions,
)


class ProbeSpecTests(unittest.TestCase):
    def test_all_named_presets_build_valid_specs(self):
        for name in PROBE_PRESETS:
            spec = ProbeSpec.from_dict({'preset': name})
            self.assertIsInstance(spec, ProbeSpec)

    def test_spec_rejects_invalid_fields_and_combinations(self):
        bad_specs = (
            {'eligible': 'disagree'},
            {'rank_by': 'student'},
            {'selection': 'middle_mag'},
            {'sign_operation': 'zero'},
            {'sign_operation': 'reverse'},
            {'sign_operation': 'protect'},
            {'magnitude_scale': 0.0, 'magnitude_operation': 'equalize'},
            {'magnitude_scale': -0.4, 'magnitude_operation': 'equalize'},
            {'magnitude_scale': 0.4, 'magnitude_operation': 'original'},
            {'match': 'top_mag', 'selection': 'top_mag'},
            {'match': 'random', 'selection': 'random'},
            {'match': 'within_selection_polarity', 'selection': 'random', 'eligible': 'disagreement'},
            {'match': 'within_selection_polarity', 'selection': 'top_mag', 'eligible': 'all'},
            {'match': 'within_selection_polarity', 'selection': 'top_mag', 'eligible': 'disagreement',
             'sign_operation': 'flip_rest'},
            {'preset': 'nonexistent'},
            {'unknown_field': 1},
        )
        for data in bad_specs:
            with self.subTest(data=data), self.assertRaises(ValueError):
                ProbeSpec.from_dict(data)

    def test_global_sign_operations_default_to_unset_positional_fields(self):
        for operation in ('keep', 'pos_only', 'neg_only'):
            spec = ProbeSpec.from_dict({'sign_operation': operation})
            self.assertFalse(spec.uses_position_selection)
            self.assertIsNone(spec.selection)
            self.assertIsNone(spec.ratio)


@unittest.skipIf(np is None, 'requires NumPy')
class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.valid = np.array([[True] * 10 + [False]])
        self.student = np.full((1, 11), -7.0)
        self.teacher = self.student + np.array([[1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 99]])
        self.reference = self.student + np.array([[-1, 1, -1, 1, -1, 1, -1, 1, -6, 6, 99]])

    def probe(self, operation, **options):
        return apply_probe(self.student, self.teacher, self.reference, self.valid, **{
            'selection': 'top_mag', 'ratio': .2, 'magnitude_operation': 'equalize',
            'sign_operation': operation, **options,
        })

    def test_mask_and_replacement_use_same_target_and_full_denominator(self):
        masked, mask, audit = self.probe('mask', eligible='disagreement')
        replace, replaced, _ = self.probe('replace', eligible='disagreement')
        np.testing.assert_equal(mask, replaced)
        np.testing.assert_equal(np.flatnonzero(mask), [8, 9])
        np.testing.assert_equal(masked[mask], [0, 0])
        np.testing.assert_equal(replace[mask], [-1, 1])
        self.assertEqual(audit['loss_denominator_token_count'], 10)
        self.assertEqual(audit['masked_token_count'], 2)
        self.assertEqual(masked[0, -1], 0)

    def test_matched_random_preserves_polarity_budgets_and_replays(self):
        _, _, targeted = self.probe('replace', eligible='disagreement')
        arguments = {'eligible': 'disagreement', 'selection': 'random', 'match': 'top_mag'}
        _, mask, random = self.probe('replace', **arguments)
        _, again, _ = self.probe('replace', **arguments)
        np.testing.assert_equal(mask, again)
        for key in ('positive_target_count', 'negative_target_count', 'changed_token_count'):
            self.assertEqual(random[key], targeted[key])

    def test_flip_rest_targets_only_complement_and_polarity_retains_magnitude(self):
        values, target, _ = self.probe('flip_rest')
        self.assertEqual(target.sum(), 8)
        np.testing.assert_equal(values[0, 8:], [1, -1, 0])
        values, _, _ = self.probe('pos_only', magnitude_operation='original')
        np.testing.assert_equal(values[0, :4], [1, 0, 1, 0])

    def test_raw_ranking_and_native_magnitude_have_distinct_contracts(self):
        student = [[-12, -7, -7, -7, -7]]
        probed = [[-14, -6, -4, -8, -9]]
        reference = [[-1, -8, -8, -8, -8]]
        opts = dict(selection='top_mag', sign_operation='replace', ratio=.2, eligible='disagreement')
        original, target, _ = apply_probe(student, probed, reference, [[1] * 5], magnitude_operation='original', **opts)
        equalized, _, _ = apply_probe(student, probed, reference, [[1] * 5], magnitude_operation='equalize', **opts)
        self.assertTrue(target[0, 0])
        self.assertEqual(original[0, 0], 0)
        self.assertEqual(equalized[0, 0], 1)

    def test_random_flip_budget_uses_active_positions(self):
        values, _, report = self.probe('flip', selection='random', eligible='active', ratio=.4)
        self.assertEqual(report['changed_token_count'], 4)
        np.testing.assert_equal(np.abs(values[self.valid]), np.ones(10))

    def test_fixed_magnitude_scale_sweeps_c_and_preserves_zeros(self):
        student = np.array([[-5.0, -5.0, -5.0, -5.0]])
        teacher = np.array([[-4.0, -6.0, -5.0, -2.0]])
        valid = np.array([[True, True, True, False]])
        spec = ProbeSpec.from_dict({'preset': 'fixed-magnitude', 'magnitude_scale': 0.4})
        result = run_probe(student, teacher, teacher, valid, spec)
        np.testing.assert_allclose(result.coefficients, [[0.4, -0.4, 0.0, 0.0]], atol=1e-6)
        self.assertEqual(result.audit['magnitude_scale'], 0.4)
        self.assertEqual(result.audit['target_token_count'], 0)
        self.assertEqual(result.audit['loss_denominator_token_count'], 3)

    def test_bottom_mag_selects_smallest_gaps_and_matches_two_phase_api(self):
        student = np.zeros((1, 5), dtype=np.float32)
        teacher = np.array([[1.0, 2.0, -3.0, 4.0, -5.0]], dtype=np.float32)
        reference = np.array([[0.1, 0.5, 2.0, 3.0, 4.0]], dtype=np.float32)
        valid = np.ones((1, 5), dtype=bool)
        spec = ProbeSpec(selection='bottom_mag', sign_operation='flip',
                         magnitude_operation='equalize', magnitude_scale=0.8, ratio=0.2)
        result = run_probe(student, teacher, reference, valid, spec)
        np.testing.assert_equal(np.flatnonzero(result.selected), [0])
        np.testing.assert_allclose(result.coefficients, [[-0.8, 0.8, -0.8, 0.8, -0.8]], atol=1e-6)

        base_sign = np.sign(teacher[valid] - student[valid])
        ref_sign = np.sign(reference[valid] - student[valid])
        native = teacher[valid] - student[valid]
        candidates = eligible_mask(base_sign, ref_sign, native,
                                   eligible=spec.eligible, magnitude_operation=spec.magnitude_operation)
        selected, _, _ = select_positions(np.abs(reference[valid] - student[valid]), base_sign, candidates, spec)
        _, final, target = apply_intervention(base_sign, ref_sign, native, selected, candidates, spec)
        np.testing.assert_equal(selected, result.selected[valid])
        np.testing.assert_equal(target, result.target[valid])
        np.testing.assert_allclose(final, result.coefficients[valid])

    def test_matched_masks_preserve_polarity_counts_and_replay_by_seed(self):
        old = np.full((1, 100), -4.)
        sign = np.repeat([1, -1, 0], [10, 9, 81])[None, :]
        ref = np.repeat([1, -1, 1, -1, 0], [7, 3, 5, 5, 80])[None, :]

        def draw(arm, seed):
            spec = ProbeSpec.from_dict({"preset": f"top20-matched-{arm}-mask"})
            return run_probe(old, old + sign, old + ref, old != 0, spec, seed=seed)

        for seed in (42, 43, 44):
            streams = set()
            for arm, relation in (("agree", 1), ("disagree", -1), ("random", None)):
                result = draw(arm, seed)
                streams.add(result.audit["derived_seed"])
                mask = result.target
                np.testing.assert_array_equal(mask, draw(arm, seed).target)
                self.assertEqual(sorted(sign[mask]), [-1] * 4 + [1] * 3)
                if relation:
                    self.assertTrue(np.all((sign * ref)[mask] == relation))
                np.testing.assert_array_equal(result.coefficients, np.where(mask, 0, sign))
            self.assertEqual(len(streams), 3)

        positive = draw("random", 42).target[:, :10]
        sign[:, 10:] = 0
        np.testing.assert_array_equal(positive, draw("random", 42).target[:, :10])

    def test_within_top20_matched_budget_three_arms_match_polarity_counts_and_disjoint_support(self):
        n = 50
        student = np.zeros((1, n + 1), dtype=np.float32)
        valid = np.array([[True] * n + [False]])
        ref_gaps = np.linspace(0.01, 0.5, n, dtype=np.float32)
        teacher_gaps = np.ones(n, dtype=np.float32)
        ref_gaps[40:50] = np.array([-5, -6, -7, 8, 9, 10, -11, -12, -13, 14], dtype=np.float32)
        teacher_gaps[40:50] = np.array([1, 1, 1, 1, 1, -1, -1, -1, -1, 0], dtype=np.float32)
        teacher = np.zeros((1, n + 1), dtype=np.float32)
        reference = np.zeros((1, n + 1), dtype=np.float32)
        teacher[0, :n] = teacher_gaps
        reference[0, :n] = ref_gaps

        arms = {}
        for preset in ('top20-matched-disagree-mask', 'top20-matched-random-mask', 'top20-matched-agree-mask'):
            spec = ProbeSpec.from_dict({'preset': preset})
            arms[preset] = run_probe(student, teacher, reference, valid, spec, seed=42, step=1, batch_identity='b1')

        for name, res in arms.items():
            with self.subTest(arm=name):
                self.assertEqual(res.audit['positive_target_count'], 2)
                self.assertEqual(res.audit['negative_target_count'], 1)
                self.assertEqual(res.audit['target_token_count'], 3)
                self.assertEqual(res.audit['masked_token_count'], 3)
                self.assertEqual(res.audit['loss_denominator_token_count'], n)
                self.assertEqual(res.audit['polarity_budgets']['1']['matched_budget'], 2)
                self.assertEqual(res.audit['polarity_budgets']['-1']['matched_budget'], 1)
                masked_ids = np.flatnonzero(res.target[0])
                self.assertTrue(((masked_ids >= 40) & (masked_ids <= 48)).all())
                np.testing.assert_equal(res.coefficients[res.target], np.zeros(3, dtype=np.float32))
                self.assertEqual(res.coefficients[0, -1], 0.0)

        disagree_mask = arms['top20-matched-disagree-mask'].target[0]
        agree_mask = arms['top20-matched-agree-mask'].target[0]
        self.assertFalse((disagree_mask & agree_mask).any())
        self.assertTrue(set(np.flatnonzero(disagree_mask)).issubset({40, 41, 42, 45}))
        self.assertTrue(set(np.flatnonzero(agree_mask)).issubset({43, 44, 46, 47, 48}))

        replay = run_probe(student, teacher, reference, valid,
                           ProbeSpec.from_dict({'preset': 'top20-matched-random-mask'}),
                           seed=42, step=1, batch_identity='b1')
        np.testing.assert_array_equal(replay.target, arms['top20-matched-random-mask'].target)

    def test_historical_rl_shift_warm_start_is_nondegenerate_and_exact(self):
        pi_rl = np.array([[-0.2, -0.8, -0.3, -1.5, -0.4, -0.9, -0.5, -1.2, -0.6, -0.7]], dtype=np.float32)
        student = pi_rl.copy()
        pi0 = np.array([[-1.2, -0.1, -0.35, -1.45, -0.42, -0.88, -0.51, -1.19, -0.61, -0.71]], dtype=np.float32)
        sevenb = pi_rl + np.array([[-0.5, +0.4, +0.2, -0.3, +0.1, -0.2, +0.3, -0.1, +0.2, -0.2]], dtype=np.float32)
        valid = np.ones(student.shape, dtype=bool)
        spec = ProbeSpec.from_dict({'preset': 'top20-rl-shift-mask'})

        with self.assertRaisesRegex(ValueError, 'base_policy'):
            run_probe(student, sevenb, pi_rl, valid, spec)

        res = run_probe(student, sevenb, pi_rl, valid, spec, base_policy=pi0)
        expected = np.sign(sevenb - student).astype(np.float32)
        expected[0, 0] = 0.0
        expected[0, 1] = 0.0
        np.testing.assert_array_equal(res.coefficients, expected)
        np.testing.assert_array_equal(np.flatnonzero(res.target[0]), [0, 1])
        self.assertEqual(res.audit['masked_token_count'], 2)
        self.assertEqual(res.audit['loss_denominator_token_count'], 10)

    def test_rl_shift_diagnostics_replay_after_student_moves(self):
        from opd.diagnostics.tokens import summarize_rollout_npz

        checkpoint = np.full((1, 6), -3.0)
        base = np.array([[-1., -3., -3., -3., -3., -20.]])
        teacher = np.full_like(base, -2.)
        valid = np.array([[1, 1, 1, 1, 1, 0]], dtype=bool)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'step.npz'
            for first, expected in ((-3., 1), (-1., 0)):
                student = checkpoint.copy()
                student[0, 0] = first
                student[0, 3] = -7.
                np.savez(path, old_log_probs=student, base_ref_log_prob=checkpoint,
                         ref_log_prob=teacher, base_log_prob=base, response_mask=valid)
                report = summarize_rollout_npz(path)['advantage_diagnostics']['rl_shift']
                self.assertEqual(report['top20_token_count'], 1)
                self.assertEqual(report['top20_disagreement_count'], expected)
                self.assertEqual(report['disagreement_rate_in_top20'], float(expected))

    def test_uncertainty_selectors_and_polarity_disagreement_filters(self):
        student = np.array([[-5.0, -1.0, -4.0, -2.0, -3.0]], dtype=np.float32)
        teacher = student + np.array([[1.0, -1.0, 2.0, -2.0, 1.0]], dtype=np.float32)
        reference = student + np.array([[-1.0, 1.0, -2.0, 2.0, 1.0]], dtype=np.float32)
        entropy = np.array([[0.1, 2.5, 0.3, 0.2, 0.4]], dtype=np.float32)
        valid = np.ones((1, 5), dtype=bool)

        ent_res = run_probe(student, teacher, reference, valid,
                            ProbeSpec(selection='top_entropy', sign_operation='flip',
                                      magnitude_operation='equalize', ratio=0.2),
                            student_entropy=entropy)
        np.testing.assert_equal(np.flatnonzero(ent_res.selected), [1])
        with self.assertRaises(ValueError):
            run_probe(student, teacher, reference, valid,
                      ProbeSpec(selection='top_entropy', sign_operation='flip',
                                magnitude_operation='equalize', ratio=0.2))

        lowp_res = run_probe(student, teacher, reference, valid,
                             ProbeSpec(selection='lowest_prob', sign_operation='flip',
                                       magnitude_operation='equalize', ratio=0.2))
        np.testing.assert_equal(np.flatnonzero(lowp_res.selected), [0])

        pos_rep = run_probe(student, teacher, reference, valid,
                            ProbeSpec(selection='top_mag', ratio=1.0, eligible='positive_disagreement',
                                      sign_operation='replace', magnitude_operation='equalize'))
        np.testing.assert_equal(np.flatnonzero(pos_rep.target), [0, 2])
        np.testing.assert_allclose(pos_rep.coefficients, [[-1.0, -1.0, -1.0, -1.0, 1.0]])

        neg_rep = run_probe(student, teacher, reference, valid,
                            ProbeSpec(selection='top_mag', ratio=1.0, eligible='negative_disagreement',
                                      sign_operation='replace', magnitude_operation='equalize'))
        np.testing.assert_equal(np.flatnonzero(neg_rep.target), [1, 3])
        np.testing.assert_allclose(neg_rep.coefficients, [[1.0, 1.0, 1.0, 1.0, 1.0]])


@unittest.skipIf(np is None, 'requires NumPy')
class SelectionOverlapTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.valid = np.array([[True] * 5 + [False]] * 2)
        self.student = np.full(self.valid.shape, -7., dtype=np.float32)
        self.probed = np.full_like(self.student, 99.)
        self.reference = np.full_like(self.student, 99.)
        self.probed[self.valid] = -7 + np.array([.1, .2, .3, .4, .5, .6, .7, 1., 3., -4.])
        self.reference[self.valid] = -7 + np.array([.1, .2, .3, .4, .5, .6, .7, 5., -4., -1.])
        self.arrays = dict(
            responses=np.arange(self.valid.size).reshape(self.valid.shape),
            response_mask=self.valid, old_log_probs=self.student,
            ref_log_prob=self.probed, base_ref_log_prob=self.reference,
        )

    def save(self, name, arrays):
        path = self.directory / name
        np.savez_compressed(path, **arrays)
        return path

    def test_top20_and_mask_targets_match_training_and_pool_counts(self):
        from opd.diagnostics.profile import summarize_overlap

        first = self.save('partial.npz', self.arrays)
        second = self.save('identical.npz', {**self.arrays, 'base_ref_log_prob': self.probed})
        report = summarize_overlap([[first], [second]])
        self.assertEqual(report['valid_token_count'], 20)
        self.assertEqual(report['top20']['jaccard'], 3 / 5)
        self.assertEqual(report['top20']['overlap'], 3 / 4)
        self.assertEqual(report['per_batch'][0]['top20']['jaccard'], 1 / 3)
        self.assertEqual(report['per_batch'][0]['top20']['overlap'], .5)
        self.assertIsNone(report['per_batch'][1]['mask_targets']['jaccard'])
        self.assertEqual(report['mask_targets']['overlap'], 1.)
        targets = []
        for ranking in ('probed', 'reference'):
            _, target, audit = apply_probe(
                self.student, self.probed, self.reference, self.valid,
                selection='top_mag', sign_operation='mask', magnitude_operation='equalize',
                ratio=.2, rank_by=ranking, eligible='disagreement',
            )
            targets.append(target)
            self.assertEqual(audit['selected_token_count'], 2)
            self.assertEqual(audit['target_token_count'], 1)
        self.assertEqual(int((targets[0] & targets[1]).sum()),
                         report['mask_targets']['intersection_token_count'])

    def test_shards_use_one_complete_batch_and_preserve_tie_order(self):
        from opd.diagnostics.profile import summarize_overlap

        tied = {**self.arrays, 'ref_log_prob': self.student + 1,
                'base_ref_log_prob': self.student - 1}
        tied['base_ref_log_prob'][0] = self.student[0] - 5
        whole = self.save('whole.npz', tied)
        shards = [self.save(f'rank-{rank}.npz', {
            **{key: values[rank:rank + 1] for key, values in tied.items()},
            'rank': rank, 'world_size': 2,
        }) for rank in range(2)]
        complete, sharded = (summarize_overlap(batches) for batches in ([[whole]], [shards]))
        for name in ('top20', 'mask_targets'):
            self.assertEqual(complete[name], sharded[name])
            self.assertEqual(complete[name]['probed_token_count'], 2)
            self.assertEqual(complete[name]['overlap'], 0.)

    def test_overlap_cli_reads_saved_arrays_without_a_tokenizer(self):
        path = self.save('rollout.npz', {key: value for key, value in self.arrays.items() if key != 'responses'})
        command = [sys.executable, '-m', 'opd.cli', 'diagnose', 'probe-profile', '--rollouts', str(path)]
        result = subprocess.run([*command, '--overlap-only'],
                                capture_output=True, text=True, check=True)
        report = json.loads(result.stdout)
        self.assertEqual(report['top20']['jaccard'], 1 / 3)
        self.assertEqual(report['mask_targets']['overlap'], 1.)
        missing_tokenizer = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(missing_tokenizer.returncode, 2)
        self.assertIn('--tokenizer or --overlap-only', missing_tokenizer.stderr)


@unittest.skipIf(torch is None, 'requires PyTorch')
class ObjectiveTests(unittest.TestCase):
    def test_full_vocabulary_matches_rkl_and_detached_swap_gradients(self):
        from opd.objectives.full_vocabulary import vocabulary_loss

        student = torch.tensor([[1., -0.5, .4], [.2, .4, .8]], dtype=torch.float64, requires_grad=True)
        sign = torch.tensor([[0., .1, 1., -.5], [0., .4, .5, .1]], dtype=torch.float64)
        mag = -sign
        mask = torch.tensor([True, False])
        for magnitude in (sign, mag):
            actual = vocabulary_loss(student, sign, magnitude, mask, chunk=1).sum()
            lp = student.log_softmax(-1)
            gap = sign.log_softmax(-1)[:, :3] - lp
            if magnitude is not sign:
                gap = (gap.sign() * (magnitude.log_softmax(-1)[:, :3] - lp).abs()).detach()
            expected = -(lp.exp() * gap).sum(-1)[mask].sum()
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual, student)[0],
                                       torch.autograd.grad(expected, student)[0])

    def test_topk_source_magnitude_and_polarity(self):
        from opd.objectives.topk import student_topk_advantages

        student = torch.tensor([[[-2., -1.]]])
        sign = torch.tensor([[[-1., -2.]]])
        mag = torch.tensor([[[-4., -5.]]])
        prob = student.softmax(-1)
        torch.testing.assert_close(student_topk_advantages(student, sign, mag), prob * torch.tensor([2., -4.]))
        torch.testing.assert_close(student_topk_advantages(student, sign, sign_operation='neg_only'),
                                   prob * torch.tensor([0., -1.]))


class DiagnosticTests(unittest.TestCase):
    @unittest.skipIf(torch is None, 'requires PyTorch')
    def test_top64_overlap_is_weighted_by_valid_response_positions(self):
        from opd.objectives.topk import summarize_topk_overlap, topk_intersection_counts

        student = torch.arange(64).expand(2, 3, -1)
        teacher = student + torch.tensor([[0, 32, 64], [64, 96, 0]]).unsqueeze(-1)
        counts = topk_intersection_counts(student, teacher)
        torch.testing.assert_close(counts, torch.tensor([[64, 32, 0], [0, 0, 64]], dtype=torch.int16))
        mask = torch.tensor([[True, True, False], [True, False, False]])
        audit = summarize_topk_overlap(counts, mask, top_k=64, training_step=1)
        self.assertEqual(audit['policy_step'], 0)
        self.assertEqual(audit['intersection_count'], 96)
        self.assertEqual(audit['overlap_ratio'], .5)

    @unittest.skipIf(np is None, 'requires NumPy')
    def test_gradient_metrics_handle_zero_norms(self):
        from opd.diagnostics.gradients import summarize_gram

        result = summarize_gram([[1., -1., 0.], [-1., 1., 0.], [0., 0., 0.]])
        self.assertEqual(result['pairwise_gradient_similarity'], -1.)
        self.assertEqual(result['conflict_rate'], 1.)
        self.assertAlmostEqual(result['conflict_rate_all_pairs'], 1 / 3)
        self.assertIsNone(summarize_gram([[1., 0.], [0., 0.]])['conflict_rate'])
        self.assertEqual(result['valid_cosine_pairs'], 1)

    @unittest.skipIf(np is None, 'requires NumPy')
    def test_same_teacher_top1_reports_both_denominators(self):
        from opd.diagnostics.tokens import summarize_signs

        zeros = np.zeros(5)
        ref_sampled = np.array([-1., 1., -2., 1., -5.])
        other_sampled = np.array([1., -1., 1., 1., 1.])
        result, opposing, _ = summarize_signs(
            zeros, ref_sampled, np.zeros(5), np.array([0, 0, 1, 1, 1]),
            (zeros, np.ones(5), np.array([-1., 1., -1., -1., -1.])),
            other_sampled=other_sampled,
        )
        self.assertEqual(result['same_top1_opposite_sign_rate_all_prefixes'], .2)
        self.assertEqual(result['opposite_sign_rate_given_same_top1'], .5)
        self.assertEqual(result['reference_positive_other_negative_count'], 1)
        self.assertEqual(result['reference_negative_other_positive_count'], 0)
        self.assertEqual(result['reference_sampled_negative_rate'], .6)
        self.assertEqual(result['other_sampled_negative_rate'], .2)
        self.assertEqual(result['top20']['scored_prefixes'], 1)
        self.assertEqual(int(opposing.sum()), 1)

    def test_math_passk_weights_problems_and_benchmarks_separately(self):
        self.assertEqual(pass_at_k(256, 1, 256), 1.)
        self.assertEqual(pass_at_k(256, 0, 256), 0.)
        self.assertAlmostEqual(pass_at_k(256, 32, 1), 1 / 8)
        result = aggregate_counts({'a': [0, 256], 'b': [256]}, 256, [1, 256])
        self.assertEqual(result['macro_pass_at_k'], {1: 75., 256: 75.})
