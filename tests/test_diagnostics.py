import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from opd.diagnostics.alignment import matched_groups, projections, run
from opd.diagnostics.tokens import score_model


class AlignmentTests(unittest.TestCase):
    def test_top16_hits_gradient_projections_and_layer_cosine(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(42)
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=8, intermediate_size=16,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)).eval()
        ids = torch.arange(21)
        ref = np.tile([1., 1., -1., -1.], 5)
        ref[-4:] *= 2
        gap = np.tile([1., -1., 1., -1.], 5)
        direction = [torch.randn_like(p) for p in model.parameters()]
        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp)
            hits = []
            score_model(tmp, [(ids.tolist(), 1)], 'cpu', top16_hits=hits)
            path = Path(tmp) / 'batch.npz'
            np.savez(path, input_ids=ids[None].numpy(), attention_mask=np.ones((1, 21)),
                     response_mask=np.ones((1, 20)), old_log_probs=np.zeros((1, 20)),
                     ref_log_prob=gap[None], base_ref_log_prob=ref[None])
            result = projections(model, direction, path, 42)
            with torch.no_grad():
                model.model.layers[0].input_layernorm.weight.add_(1)
            model.save_pretrained(Path(tmp) / 'rl')
            with torch.no_grad():
                model.model.embed_tokens.weight.add_(10)
            model.save_pretrained(Path(tmp) / 'trained')
            cosine = run(SimpleNamespace(student=tmp, rl=Path(tmp) / 'rl', trained=Path(tmp) / 'trained',
                                         rollouts=None, device='cpu'))
            self.assertAlmostEqual(cosine['layer_cosine'], 1.)
            model = Qwen2ForCausalLM.from_pretrained(tmp)
        logits = model(ids[None, :-1]).logits[0]
        self.assertEqual(hits, (logits.argsort(descending=True)[:, :16] == ids[1:, None]).any(1).tolist())
        _, weights = matched_groups(gap, ref, 42)
        self.assertTrue((np.abs(weights).sum(-1) == 2).all())
        logp = logits.log_softmax(-1)[torch.arange(20), ids[1:]]
        grads = torch.autograd.grad((logp * torch.tensor(weights[0, 0])).sum() / 2, model.parameters())
        flat = torch.nn.utils.parameters_to_vector
        expected = flat(grads) @ torch.nn.functional.normalize(flat(direction), dim=0)
        self.assertAlmostEqual(result['projections'][0][0], expected.item(), places=5)
