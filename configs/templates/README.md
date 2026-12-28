# Bring your own OPD experiment

Copy `byos.json` and give the run a unique name. Use registered model keys or absolute paths to local Hugging Face directories. The student and teachers must share token IDs and be supported by the training backend. Keep `observer_teacher` for two-teacher analysis. Omit it for a single teacher.

Set `data` to a Parquet file, relative to the recipe or absolute. For a smoke run provide at least eight prompts that fit the configured prompt budget. For example, write rows like this with PyArrow.

```python
import pyarrow as pa
import pyarrow.parquet as pq

rows = [
    dict(prompt=[dict(role="user", content=f"Calculate {n} squared plus 17. Show your reasoning.")],
         data_source="my_arithmetic", reward_model=dict(style="rule", ground_truth=str(n*n+17)),
         extra_info=dict(index=n))
    for n in range(12, 28)
]
pq.write_table(pa.Table.from_pylist(rows), "train.parquet")
```

After preparing the backend, run the unmodified objective first. Use a fresh run name for each intervention.

```bash
bash scripts/opd.sh train --recipe my.json --smoke --steps 1 --run-name plain
bash scripts/opd.sh train --recipe my.json --smoke --steps 1 --run-name gate \
  --transform examples.custom_transform:disagreement_margin_gate \
  --transform-config '{"min_abs_gap":0.1}'
```

For a measurement that preserves the sampled-token coefficients, save this as `research.py` in your plugin directory. Use a single training teacher with a distinct observer.

```python
from opd.objectives.transforms import TransformResult

def measure(rollout):
    gap = rollout.raw_advantages()
    ref = rollout.reference_advantages()
    conflicts = (gap * ref < 0) & rollout.valid_mask
    return TransformResult(advantages=gap, audit={"my_conflicts": int(conflicts.sum())})
```

```bash
PYTHONPATH=/path/to/plugins bash scripts/opd.sh train --recipe my.json \
  --transform research:measure --smoke --steps 1 --run-name measure
```

The plugin must be importable on all workers. Use trusted Python code. The recipe also accepts `"transform": "research:measure"`.

## Choose the candidate set

Use the same `--transform module:function` and `--transform-config` for all three objectives. A plugin returns finite **unweighted** advantages in an array shaped like `rollout.student`, optionally wrapped in `TransformResult` with a same-shape target mask and JSON audit. Use `rollout.raw_advantages()` to preserve the training teacher's original gaps. Use `rollout.reference_advantages()` to compare a second teacher specified by `observer_teacher`.

| Choice | Array axes | Weighting and scope |
| --- | --- | --- |
| `--objective sampled_token_k1` | batch × response | Sampled tokens, clipped gaps and a padding mask |
| `--top-k 7` | valid response positions × K | Student-selected candidates in `rollout.candidate_ids`. The trainer applies student probabilities normalized over K. |
| `--objective full_vocabulary` | local position chunk × student vocabulary | Column index is the token ID. The actor applies full student probabilities and the centered gradient. |

K is a positive integer up to the student vocabulary size. K=1 selects the student's most likely token. Set `"objective": "student_topk", "top_k": 7` in a recipe or keep the fixed `student_topk16` and `student_topk64` names. A CLI `--top-k` selects the Top-K objective. For teacher overlap diagnostics, `diagnose tokens --top-k 7` with all three models reports `sampled_top7`. The default remains 16.

```bash
bash scripts/opd.sh train --recipe my.json --top-k 7 --smoke --steps 1 --run-name k7 \
  --transform examples.custom_transform:soft_negative_scaling --transform-config '{"neg_scale":0.2}'
bash scripts/opd.sh train --recipe my.json --objective full_vocabulary --smoke --steps 1 --run-name vocab \
  --transform examples.custom_transform:disagreement_margin_gate
```

Inspect `coefficients/step_00000001.json` and the adjacent rollout NPZ. For full vocabulary, plugins run in NumPy on CPU in chunks of up to 128 positions per rank. This adds transfer costs. Compute local statistics and combine counts across the `step_*_rank_*.json` files. A chunk cannot give a global quantile. Dense vocabulary scores and masks are not saved. Always compare rollout identities before comparing interventions.

## Bring new models and datasets

To use local models without editing the registry, create `models.json` with absolute paths on the training machine.

```json
{
  "local_student": "/path/to/student",
  "local_teacher": "/path/to/teacher"
}
```

In `my.json`, set `"student": "local_student"` and `"teacher": "local_teacher"`. Remove `observer_teacher` for this two-model example. For a second teacher, add its alias to the map and set `observer_teacher` to that alias. Keep the map local when sharing a recipe.

Custom training and evaluation accept JSONL or Parquet rows with `prompt` (a string or chat messages) and optional `answer`. Use separate train and held-out files. For other schemas, add functions like these to `research.py` on your Python path.

```python
def adapt(row):
    return {"prompt": row["question"], "answer": row["expected"]}

def score(row, text):
    return float(text.strip().casefold() == str(row["answer"]).strip().casefold())
```

```bash
export PYTHONPATH=/path/to/plugins
bash scripts/opd.sh prepare training --domain custom --root assets \
  --source-file train.jsonl --adapter research:adapt
bash scripts/opd.sh train --recipe my.json --model-map models.json \
  --data assets/datasets/custom/train.parquet --smoke --steps 1 --run-name new-data
bash scripts/opd.sh evaluate --domain custom --model-map models.json --model-key local_student \
  --data heldout.jsonl --adapter research:adapt --scorer research:score --samples 2 --smoke
```

Training preparation writes a fresh Parquet file under the chosen root. Evaluation uses the model's chat template and averages finite scores over all generations. A scorer receives the converted row and the complete decoded response. Without a scorer the default compares the entire stripped response to `answer`. For reasoning models supply a scorer that extracts the final answer. One sample uses greedy decoding, multiple samples use temperature 1. Smoke evaluates up to four rows. Inspect `manifest.json`, `generations.jsonl` and `summary.json`. To evaluate an exported checkpoint replace `--model-key local_student` with `--recipe my.json --run-name new-data --step 1 --smoke` after export.
