<div align="center">
  <h1>A Few Advantage Signs Can Make or Break<br>On-Policy Distillation</h1>
  <p>
    Yanquan Chen<sup>1,2*</sup>, Kangzhi Zhang<sup>1,2*</sup>, Bingxiang He<sup>3*</sup>, Yufei Chen<sup>1,2</sup>, Mingyu Pei<sup>1,2</sup>, Zhangtai Wu<sup>1,2</sup>,<br>
    Ran He<sup>1,2</sup>, Jinrui Jiang<sup>1,2</sup>, Xuanwang Zhang<sup>1,2</sup>, Weihao Chen<sup>1,2</sup>, Zhen Wu<sup>1,2&dagger;</sup>, Xinyu Dai<sup>1,2</sup>
  </p>
  <p>
    <sup>1</sup>National Key Laboratory for Novel Software Technology, Nanjing University, China<br>
    <sup>2</sup>School of Artificial Intelligence, Nanjing University, China &nbsp;&middot;&nbsp; <sup>3</sup>Tsinghua University<br>
    <sub><sup>*</sup>Equal Contribution &nbsp;&middot;&nbsp; <sup>&dagger;</sup>Corresponding Author (<a href="mailto:wuz@nju.edu.cn">wuz@nju.edu.cn</a>)</sub>
  </p>
  <p>
    <a href="https://arxiv.org/abs/2612.44503"><img src="https://img.shields.io/badge/arXiv-2612.44503-A42C25?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="arXiv 2612.44503"></a>&nbsp;&nbsp;
    <a href="https://njunlp.github.io/Signs-OPD/"><img src="https://img.shields.io/badge/Project%20Page-Signs--OPD-2563EB?style=for-the-badge&amp;logo=googlechrome&amp;logoColor=white" alt="Project Page"></a>&nbsp;&nbsp;
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-4B5563?style=for-the-badge" alt="Apache 2.0 License"></a>
  </p>
</div>

<p align="center">
  <a href="#news">News</a> ·
  <a href="#overview">Overview</a> ·
  <a href="#getting-started">Getting Started</a> ·
  <a href="#models-and-data">Models and Data</a> ·
  <a href="#byos-bring-your-own-student-teachers-and-data">BYOS</a> ·
  <a href="#contact">Contact</a> ·
  <a href="#citation">Citation</a>
</p>

## News

- **2026-12** Our preprint is now available on arXiv: [2612.44503](https://arxiv.org/abs/2612.44503).

## Overview

On-policy distillation (OPD) trains a student using dense teacher supervision via token-level advantages.
We find that stronger teachers can yield worse OPD outcomes than weaker ones across domains and model families.
We trace this failure in OPD to a few opposite advantage signs between the teachers.

Specifically, we compare the OPD dynamics between effective and ineffective teachers and decompose their advantages into sign and magnitude during training.
We find that swapping only signs between the two teachers swaps their OPD outcomes.
Yet in most domains, the student still improves when we flip nearly half of the effective teacher's signs at random.
By contrast, further analysis shows that the student can retain nearly all of the OPD gain when we keep only the signs at the 20% of positions with the largest advantage magnitudes from effective teachers and flip the rest.

At these critical positions, the two teachers often assign opposite advantage signs to the same token.
Replacing the ineffective teacher's signs with those of the effective teacher only at critical positions where they disagree closes nearly 90% of the OPD performance gap.
Even simply masking these updates with opposite signs can turn a drop in student performance into a substantial gain with the same teacher.

However, identifying which updates to mask remains difficult without a reference.
We find that the student's own early reinforcement learning (RL) checkpoint provides a useful reference, and starting OPD from it yields further gains when we mask updates that oppose earlier RL at critical positions.
Thus, what a student learns through early RL can also guide how it learns from a stronger teacher in OPD.

<img src="assets/teaser.png" width="100%" alt="On AIME24, R1-Distill-7B scores higher than JustRL-1.5B but yields a worse student. Swapping their advantage signs reverses the outcome.">

**Figure 1 | Why can a stronger teacher yield a worse student?** **(a)** DeepSeek-R1-Distill-Qwen-7B (R1-Distill-7B) scores higher than JustRL-DeepSeek-1.5B (JustRL-1.5B) on AIME24, yet degrades OPD performance while JustRL-1.5B improves it. **(b)** Swapping the two teachers' advantage signs while keeping their magnitudes fixed swaps their OPD outcomes. **(c)** Yet the student still improves when we randomly flip nearly half of JustRL-1.5B's signs. **(d)** The two teachers often disagree on the sign at positions that matter most for OPD. Replacing R1-Distill-7B's signs at these positions with JustRL-1.5B's nearly closes the gap between their OPD outcomes. Moreover, masking these updates with opposite signs (8.75% of tokens at initialization) restores OPD performance.

## Getting Started

### Environment Setup

We use Python 3.10 and a [veRL backend adapted from G-OPD](opd/training/backend.py).
On Linux, copy [`.env.example`](.env.example) to `.env` and set the Python path,
work directory and GPU IDs.

If your environment already includes the [required GPU packages](requirements-gpu.txt),
run the following commands. On a fresh CUDA development image, use
`bash scripts/setup.sh --install-gpu` for the first step.

```bash
bash scripts/setup.sh
bash scripts/opd.sh backend
```

### Swap signs between teachers

In our math experiments, we train R1-Distill-1.5B with Top-16 OPD.
We start from the same student checkpoint in both runs, using JustRL-1.5B
as the teacher in one run and R1-Distill-7B in the other.

```bash
bash scripts/opd.sh prepare models --roles reasoning_student,math_teacher,strong_teacher
bash scripts/opd.sh prepare training --domain math

bash scripts/opd.sh train --experiment math-justrl --objective student_topk16 --save-frequency 20
bash scripts/opd.sh train --experiment math-7b --objective student_topk16 --save-frequency 20
```

In Figure 4c of the paper, we swap advantage signs between the two teachers
while keeping each teacher's original magnitudes. The command below shows
one direction of the swap. We use JustRL-1.5B's signs with R1-Distill-7B's
magnitudes.

```bash
bash scripts/opd.sh train --experiment math-sign-swap --objective student_topk16 --save-frequency 20 \
  --sign-teacher math_teacher --magnitude-teacher strong_teacher
```

### Masking mismatched signs at critical positions

We use sampled-token OPD with R1-Distill-7B as the teacher and JustRL-1.5B
as the reference teacher. We select the 20% of positions where JustRL-1.5B
assigns the largest advantage magnitudes. We call these **critical positions**.

We then set all nonzero advantage magnitudes to one. At critical positions
where the two teachers assign opposite advantage signs to the same sampled
token, we set R1-Distill-7B's advantage to zero (Mask in Figure 8a of the paper).

```bash
bash scripts/opd.sh probe --experiment math-7b --preset top20-mask --run-name top20-mask --save-frequency 25
```

Add `--preview` to any `train` or `probe` command to inspect the plan on CPU
without downloading models. See the [experiment configurations](configs/experiments.json)
and [sign probes](opd/probe.py) for other experiments.

### Evaluation

We sample 16 responses per problem on AIME24, AIME25 and AMC23 and report
the unweighted average of the three benchmark accuracies (Macro Avg@16).
Training saves checkpoints without evaluating them. Prepare the evaluation
data once, then choose either the final scores or the full curves below.

```bash
bash scripts/opd.sh prepare evaluation --domain math
```

#### Final scores

Export and evaluate the two Top-16 baselines at step 200:

```bash
for run in math-justrl math-7b; do
  bash scripts/opd.sh export --experiment "$run" --step 200
  bash scripts/opd.sh evaluate --domain math --experiment "$run" --step 200
done
```

To evaluate the sign swap, use `--experiment math-sign-swap` in both commands.
For masking, use `--experiment math-7b --run-name top20-mask` in both commands.

#### Full training curves

Evaluate the initial student once for step 0. Then export and evaluate every
saved checkpoint through step 200. The three Top-16 runs save every 20 steps
(Figures 3a and 4c), and the masking run saves every 25 steps (Figure 8a).
Keep only the runs you trained.

```bash
bash scripts/opd.sh evaluate --domain math --model-key reasoning_student

evaluate_math_curve() {
  local interval="$1" step
  shift
  for ((step = interval; step <= 200; step += interval)); do
    bash scripts/opd.sh export "$@" --step "$step" || return 1
    bash scripts/opd.sh evaluate --domain math "$@" --step "$step" || return 1
  done
}

evaluate_math_curve 20 --experiment math-justrl
evaluate_math_curve 20 --experiment math-7b
evaluate_math_curve 20 --experiment math-sign-swap
evaluate_math_curve 25 --experiment math-7b --run-name top20-mask
```

For each curve, plot `results["macro_avg@16"]` from each `summary.json`
against the training step. With the default seeds, the files are under
`$OPD_WORK_ROOT/runs/` (or `$OPD_EVIDENCE_ROOT` if set):

- Step 0: `baselines/math/reasoning_student/full-seed0/summary.json`
- Top-16: `<experiment>/full-s42/evaluation/step-<step>/full-seed0/summary.json`
- Masking: `math-7b/top20-mask/evaluation/step-<step>/full-seed0/summary.json`

### Run the tests

After preparing the veRL backend, run the CPU tests from the repository root:

```bash
bash scripts/opd.sh test
```

## Models and Data

| Domain | Training Data | Evaluation Benchmarks |
| :--- | :--- | :--- |
| **Math** | [`DAPO-Math-17K`](https://github.com/thunlp/OPD/blob/4532fd35ccfdde82adc918b265e4c964534e83d1/datasets/dapo-math-17k-processed.parquet) | [`AIME24` / `AIME25`](https://github.com/thunlp/OPD/tree/4532fd35ccfdde82adc918b265e4c964534e83d1/datasets/test_data), [`AMC23`](https://github.com/thunlp/JustRL/blob/cf444e9920b599c865ee6742c88dc162dcabcec2/data/AMC23/test.parquet) |
| **Code generation** | [`Open-R1 Codeforces`](https://huggingface.co/datasets/open-r1/codeforces) | [`LiveCodeBench v6`](https://huggingface.co/datasets/livecodebench/code_generation_lite) |
| **Instruction following** | [`UltraData-SFT-2605`](https://huggingface.co/datasets/openbmb/UltraData-SFT-2605) | [`Multi-IF`](https://huggingface.co/datasets/facebook/Multi-IF) |
| **Tool use** | [`xLAM-function-calling-60K`](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) | [`BFCL v3`](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) |

See [model revisions and dataset sources](configs/assets.json) and
[evaluation settings](configs/evaluation.json) for each domain.

## BYOS: Bring Your Own Student, Teachers, and Data

You can change the models, the training prompts, or both. To reuse an existing
experiment, override only the inputs you want to change with `--student`,
`--teacher`, or `--data`. Models can be local directories (absolute paths)
or keys from [the model registry](configs/assets.json). The student and
teachers must share the same token-to-ID mapping.

### Prepare your own prompts

Use JSONL or Parquet with a `prompt` field containing a string or a list of
chat messages. For example, each line of `prompts.jsonl` can look like this:

```json
{"prompt": "What is the sum of the first 20 positive integers?"}
```

Convert the prompts to training Parquet using a fresh output directory:

```bash
bash scripts/opd.sh prepare training --domain custom --source-file prompts.jsonl --root "$PWD/data/my-task"
```

### Preview a custom run

The following example keeps the sampled-token math training settings and replaces both
models and the dataset. Set the model paths to your local checkpoints and
remove `--preview` to start training.

```bash
bash scripts/opd.sh train --experiment math-7b --run-name my-task \
  --student /path/to/student --teacher /path/to/teacher \
  --data "$PWD/data/my-task/datasets/custom/train.parquet" --preview
```

For a reusable configuration, copy the [JSON template](configs/templates/byos.json)
to `my-task.json` and edit `student`, `teacher`, and `data`. Remove
`observer_teacher` unless you want to score a second teacher on the same rollouts.

```bash
bash scripts/opd.sh train --recipe my-task.json --preview
```

See [custom advantage functions](examples/custom_transform.py) for examples
of scaling negative advantages and masking disagreements between teachers.

## Contact

For code questions, please open a GitHub issue.
For correspondence, contact [Zhen Wu](mailto:wuz@nju.edu.cn).

## Citation

```bibtex
@misc{chen2026advantagesignsmakebreak,
  title         = {A Few Advantage Signs Can Make or Break On-Policy Distillation},
  author        = {Yanquan Chen and Kangzhi Zhang and Bingxiang He and
                   Yufei Chen and Mingyu Pei and Zhangtai Wu and
                   Ran He and Jinrui Jiang and Xuanwang Zhang and
                   Weihao Chen and Zhen Wu and Xinyu Dai},
  year          = {2026},
  eprint        = {2612.44503},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.44503}
}
```

## Acknowledgements and license

We thank the maintainers of [veRL](https://github.com/verl-project/verl),
[G-OPD](https://github.com/RUCBM/G-OPD),
[Rethinking OPD](https://github.com/Thinking-Space/Rethinking-OPD),
[One-Shot-OPD](https://github.com/Thinking-Space/One-Shot-OPD),
[OpenCompass](https://github.com/open-compass/opencompass),
[LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench),
[Multi-IF](https://github.com/facebookresearch/Multi-IF), and
[BFCL](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard).
We also thank the model and dataset authors.

Our code is licensed under [Apache 2.0](LICENSE). [Third-party code](third_party/README.md),
models, and datasets remain subject to their respective licenses.
