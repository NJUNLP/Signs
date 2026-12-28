import importlib.util
import unittest
try:
    import torch
except ImportError:
    torch=None
HAS_VERL = importlib.util.find_spec('verl') is not None


@unittest.skipIf(torch is None,'requires PyTorch')
class CoefficientTests(unittest.TestCase):
    def inputs(self):
        old=torch.tensor([[-20.,-2.,-3.,-4.]])
        return (old, torch.tensor([[-19.,-1.,-4.,-4.]]), torch.tensor([[-21.,-4.,-2.,-5.]]),
                torch.tensor([[1,1,1,0]]))

    def test_teacher_exchange_and_clamp(self):
        from opd.objectives.sampled import sampled_token_coefficients

        old, teacher_a, teacher_b, mask = self.inputs()
        arms = ((teacher_a, None, [[0, 1, -1, 0]]), (teacher_b, None, [[0, -2, 1, 0]]),
                (teacher_a, teacher_b, [[0, 2, -1, 0]]), (teacher_b, teacher_a, [[0, -1, 1, 0]]))
        for sign, magnitude, wanted in arms:
            coeff, _ = sampled_token_coefficients(old, sign, mask, magnitude_teacher=magnitude)
            torch.testing.assert_close(coeff, torch.tensor(wanted, dtype=torch.float32))

    def test_topk_probe_flip_and_polarity_preserve_frozen_mask(self):
        from opd.objectives.sampled import rollout_batch_sha256
        from opd.probe import ProbeSpec, run_probe_topk

        student = torch.full((2, 6, 2), -2.0)
        teacher = torch.full((2, 6, 2), -1.0)
        teacher[1, 0] = -2.0
        mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0]])
        ids = torch.arange(16).reshape(2, 8)
        identity = rollout_batch_sha256(ids, torch.ones_like(ids))

        spec40 = ProbeSpec.from_dict({'preset': 'random-flip', 'ratio': .4})
        spec50 = ProbeSpec.from_dict({'preset': 'random-flip', 'ratio': .5})
        w40, small, audit = run_probe_topk(student, teacher, mask, spec40, seed=42, step=1, batch_identity=identity)
        _, small_again, _ = run_probe_topk(student, teacher, mask, spec40, seed=42, step=1, batch_identity=identity)
        _, large, _ = run_probe_topk(student, teacher, mask, spec50, seed=42, step=1, batch_identity=identity)

        self.assertEqual(audit['flipped_position_count'], 4)
        self.assertEqual(audit['active_position_count'], 10)
        torch.testing.assert_close(small, small_again)
        self.assertTrue(((small == -1) <= (large == -1)).all())
        self.assertEqual(large[1, 0].item(), 1)
        self.assertEqual(large[1, -1].item(), 1)
        self.assertTrue((w40[small == -1] < 0).all())

        pos_spec = ProbeSpec.from_dict({'preset': 'pos-only'})
        neg_spec = ProbeSpec.from_dict({'preset': 'neg-only'})
        w_pos, s_pos, a_pos = run_probe_topk(student, teacher, mask, pos_spec)
        w_neg, s_neg, a_neg = run_probe_topk(student, teacher, mask, neg_spec)
        self.assertIsNone(s_pos)
        self.assertIsNone(s_neg)
        self.assertEqual(a_pos['masked_candidate_count'], 0)
        self.assertEqual(a_neg['masked_candidate_count'], 20)
        self.assertTrue((w_neg[mask.bool()] == 0).all())
        self.assertTrue((w_pos[mask.bool()] >= 0).all())

        eq_spec = ProbeSpec.from_dict({'preset': 'fixed-magnitude', 'magnitude_scale': 0.4})
        w_eq, s_eq, a_eq = run_probe_topk(student, teacher, mask, eq_spec)
        self.assertIsNone(s_eq)
        self.assertEqual(a_eq['magnitude_operation'], 'equalize')
        self.assertEqual(a_eq['magnitude_scale'], 0.4)
        expected_eq = torch.softmax(student, dim=-1) * (teacher - student).sign() * 0.4
        torch.testing.assert_close(w_eq, expected_eq)

    def test_topk_keeps_fp32_weights_for_bf16_inputs(self):
        from opd.objectives.topk import student_topk_advantages
        student = torch.tensor([[[-1., -2., -3.]]], dtype=torch.bfloat16)
        teacher = torch.tensor([[[-2., -1., -2.]]], dtype=torch.bfloat16)
        actual = student_topk_advantages(student, teacher)
        expected = student.float().softmax(-1) * (teacher.float() - student.float())
        torch.testing.assert_close(actual, expected)

    def test_topk_uses_normalized_student_weights(self):
        from opd.objectives.topk import student_topk_advantages
        s=torch.log(torch.tensor([[[.2,.1]]]))
        t=torch.log(torch.tensor([[[.4,.05]]]))
        actual=student_topk_advantages(s,t)
        expected=torch.softmax(s,dim=-1)*(t-s)
        torch.testing.assert_close(actual,expected)
        self.assertFalse(actual.requires_grad)


if __name__ == '__main__':
    unittest.main()


@unittest.skipIf(torch is None or not HAS_VERL,'requires PyTorch and prepared verl backend')
class TopKReductionTests(unittest.TestCase):
    def test_topk_clip_fraction_and_kl_average_over_valid_candidates(self):
        from opd.objectives.topk import topk_policy_loss
        old = torch.zeros(1, 2, 3)
        current = torch.tensor([[[1., 1., 1.], [9., 9., 9.]]])
        _, clipped, kl, _ = topk_policy_loss(old, current, torch.ones_like(old),
                                             torch.tensor([[1, 0]]), cliprange=.2)
        self.assertAlmostEqual(clipped.item(), 1.)
        self.assertAlmostEqual(kl.item(), -1.)

    def test_topk_sum_uses_token_denominator_and_masked_gradients(self):
        from opd.objectives.topk import topk_policy_loss
        old=torch.zeros(1,3,2)
        current=torch.nn.Parameter(old.clone())
        advantage=torch.tensor([[[1.,2.],[3.,4.],[50.,50.]]])
        mask=torch.tensor([[1,1,0]])
        loss,*_=topk_policy_loss(old,current,advantage,mask,cliprange=.2,loss_agg_mode='token-mean')
        self.assertAlmostEqual(loss.item(),-5.)
        loss.backward()
        torch.testing.assert_close(current.grad,torch.tensor([[[-.5,-1.],[-1.5,-2.],[0.,0.]]]))
