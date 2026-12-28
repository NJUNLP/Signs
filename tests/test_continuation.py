import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from opd.diagnostics.continuation import build_plan, generate_on_device, matches_student_tokenizer, read_jobs, summarize
from opd.training.train import digest


class ContinuationTests(unittest.TestCase):
    def test_cli_plan_requires_the_four_paper_checkpoints(self):
        args = SimpleNamespace(evaluation=["0=/tmp/eval0"], gpus="0", smoke=False, output=Path("/tmp/out"))
        with self.assertRaisesRegex(ValueError, "steps 0, 40, 100, and 200"):
            build_plan(args, {})
        args.evaluation += [f"{step}=/tmp/eval{step}" for step in (40, 100, 200)]
        plan = build_plan(args, {})
        self.assertEqual(list(plan["evaluations"]), [0, 40, 100, 200])
        self.assertEqual(plan["models"]["teacher"]["repo"], "agentica-org/DeepCoder-14B-Preview")

    def test_equivalent_reserialized_tokenizer_from_checkpoint(self):
        with TemporaryDirectory() as tmp:
            exported = Path(tmp) / "tokenizer.json"
            exported.write_text('{"model": {}}')
            manifest = {"tokenizer_sha256": digest(exported), "model": tmp}
            base = SimpleNamespace(chat_template="chat", special_tokens_map={"eos_token": "end"},
                                   backend_tokenizer=SimpleNamespace(to_str=lambda: '{"model":{}}'))
            copy = SimpleNamespace(**vars(base))
            transformers = ModuleType("transformers")
            transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *args, **kwargs: copy)
            with patch.dict("sys.modules", {"transformers": transformers}):
                self.assertTrue(matches_student_tokenizer(manifest, base, "base hash"))
                copy.chat_template = "different"
                self.assertFalse(matches_student_tokenizer(manifest, base, "base hash"))

    def test_cohort_prefix_budget_and_completion(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tokenizer.json").write_text("{}")
            protocol = dict(samples=2, temperature=.7, top_p=.95)
            manifest = dict(domain="math", mode="full", tokenizer_sha256=digest(root/"tokenizer.json"),
                            effective_max_tokens=31744, protocol=protocol)
            (root / "manifest.json").write_text(json.dumps(manifest))
            (root / "summary.json").write_text('{"status":"complete"}')
            rows = [
                dict(benchmark=bench, item_index=0, sample_index=slot, question="1+1",
                     reference="2", response="frozen student response", score=True)
                for bench in ("aime24", "aime25") for slot in range(2)
            ]
            plan = {
                "models": {"student": {"path": str(root)}}, "evaluations": {0: str(root)},
                "mode": "full", "samples_per_question": 2, "temperature": .7, "top_p": .95,
                "max_response_tokens": 31744, "max_model_len": 35840,
            }
            tokenizer = SimpleNamespace(eos_token_id=99, apply_chat_template=lambda *a, **k: "prompt",
                                        encode=lambda text, **kw: [7, 8] if text == "prompt" else list(range(11, 20)))
            source = root / "generations.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with patch("opd.diagnostics.continuation.QUESTIONS", 1), patch("opd.diagnostics.continuation.score_boxed_answer", return_value=True):
                jobs, receipts = read_jobs(plan, tokenizer, tokenizer)
                self.assertEqual(len(jobs), 4)
                self.assertEqual(jobs[0]["prompt_token_ids"], [7, 8, 11, 12])
                self.assertEqual(jobs[0]["max_tokens"], 31742)
                self.assertEqual(receipts[0]["generations_sha256"], digest(source))
                source.write_text("".join(json.dumps(row) + "\n" for row in rows[:-1]))
                with self.assertRaisesRegex(ValueError, "incomplete or unpaired"):
                    read_jobs(plan, tokenizer, tokenizer)

            vllm = ModuleType("vllm")
            vllm.SamplingParams = SimpleNamespace
            def generate(inputs, params, **kwargs):
                self.assertEqual(params[1].seed, 1)
                return [
                    SimpleNamespace(prompt_token_ids=row["prompt_token_ids"],
                                    outputs=[SimpleNamespace(token_ids=[25], finish_reason="stop")])
                    for row in inputs
                ]
            def decode(ids, **kwargs):
                self.assertEqual(ids, [11, 12, 25])
                return r"\boxed{2}"
            vllm.LLM = lambda **kwargs: SimpleNamespace(
                generate=generate, get_tokenizer=lambda: SimpleNamespace(decode=decode))
            plan["models"]["teacher"] = {"path": str(root)}
            target = root / "shard.jsonl"
            with (patch.dict("sys.modules", {"vllm": vllm}), patch.dict("os.environ"),
                  patch("opd.diagnostics.continuation.score_boxed_answer", return_value=True)):
                generate_on_device("0", jobs, plan, target)
            results = [json.loads(line) for line in target.read_text().splitlines()]
            points = summarize(results, jobs)
            self.assertEqual([point["samples"] for point in points], [2, 2])
            self.assertEqual(points[0]["teacher_continuation_accuracy_percent"], 100)
            with self.assertRaisesRegex(ValueError, "missing continuation"):
                summarize(results[:-1], jobs)
