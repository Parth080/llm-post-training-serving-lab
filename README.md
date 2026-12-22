# Qwen Post-Training and Serving Lab

How much does post-training improve a 1.7B model’s ability to answer from evidence, use tools, and abstain when information is missing? This lab trains and evaluates Qwen3-1.7B with supervised fine-tuning (SFT), direct preference optimization (DPO), and group relative policy optimization (GRPO). It also compares vLLM and SGLang serving on one NVIDIA T4.

- **Post-training.** Overall pass rate rose from **57.7% to 72.2%** on 7,909 held-out examples. Supervised fine-tuning produced most of the gain.
- **Grounding.** On 1,000 questions with missing evidence, GRPO correctly abstained **88.8%** of the time, compared with **21.7%** for the starting checkpoint. Wrong refusals on answerable questions rose from **1.7% to 13.9%**.
- **Serving.** vLLM and SGLang completed **10,026 measured requests** on a single T4. vLLM had lower median latency in the single-request test. SGLang had higher throughput under concurrent and burst traffic.

## Model results

SFT, DPO, and GRPO are the three selected LoRA adapters. Each had the highest observed overall pass rate among fully evaluated runs of its method. Base Qwen is the original conversational checkpoint evaluated zero-shot.

| Model | Overall pass | Schema valid | Tool-use pass | Math accuracy | MMLU accuracy | Correct abstentions ↑ | Wrong refusals ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen | 57.7% | 93.0% | 61.9% | 68.4% | 57.5% | 21.7% | 1.7% |
| SFT | 71.5% | 97.3% | 72.1% | 63.2% | 61.9% | 84.5% | 9.4% |
| DPO | 72.0% | 97.4% | 72.4% | 66.9% | 62.6% | 88.2% | 14.8% |
| GRPO | **72.2%** | 97.2% | **72.8%** | 64.7% | 62.2% | **88.8%** | 13.9% |

The task mix rewards both answering and abstaining. SFT raised tool-use pass and correct abstentions, with a drop in math accuracy. DPO recovered most of the math loss. GRPO had the most correct abstentions, while all three adapters refused more answerable questions than Base Qwen.

## Methodology

**Data and splits.** Training used xLAM for tool calls, GSM8K train for math, and SQuAD v2 train for passage QA. Related examples stay in the same split. The preparation pipeline removes training and validation prompts that exactly match an evaluation prompt after normalization or share a sequence of 13 words with one. BFCL, GSM8K test, SQuAD v2 dev, and MMLU test are reserved for evaluation. The [data pipeline](src/llm_lab/data/) defines the pinned sources and split rules.

**Output contract.** One JSON object represents an answer, a tool call, or an abstention. The same prompt contract is used across training and evaluation. The verifier checks JSON parsing, schema validity, and task correctness separately. Correctness requires the expected answer, the expected tool and arguments, or an abstention when the passage lacks evidence or no suitable tool is available. Tool calls are scored against references without executing them. The main comparison uses unconstrained generation with thinking disabled. Schema-constrained decoding is measured separately.

**Training.** All three released adapters use rank-16 LoRA on Qwen3-1.7B at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. Training ran in BF16 on an NVIDIA L4. DPO and GRPO each started from a supervised checkpoint.

| Method | Training recipe |
| --- | --- |
| [SFT](configs/sft_large.toml) | Train on verifier-checked JSON replies, applying the loss to the reply tokens. The selected run used 41,209 examples. |
| [DPO](configs/dpo_v2.toml) | Sample four replies per prompt from a supervised checkpoint. Use the verifier to construct 2,323 preference pairs, balance abstention direction by task, and add a supervised loss on chosen replies. |
| [GRPO](configs/grpo_large_false_refusal.toml) | Select prompts where the supervised model’s samples disagree in correctness. Sample four completions per prompt, score format and correctness with a verifier reward, and penalize wrong refusals and unsupported replies. A KL term anchors the policy to the supervised checkpoint. |

**Evaluation.** All models use the same 7,909 held-out items, greedy FP16 decoding on L4, an 8,192-token context, and a 512-token completion limit. The overall rate pools 3,450 BFCL tool-use, 1,319 GSM8K, 2,000 SQuAD v2, and 1,140 MMLU items. Correct abstentions and wrong refusals use the 1,000 unanswerable and 1,000 answerable SQuAD items respectively. Malformed and truncated completions stay in the denominator. The benchmark also informed checkpoint selection. Calibration remains unmeasured because the checkpoints lack comparable confidence scores.

## Experiments and ablations

| Experiment | What changed | Observed result |
| --- | --- | --- |
| Few-shot baseline | Add verified training examples to base-model prompts where demonstrations are available | Math accuracy rose from 68.4% to 70.0%. Tool-use pass fell from 61.9% to 52.8%, and overall pass fell from 57.7% to 54.2%. |
| SFT data scale | Increase the supervised training set from 15,990 to 41,209 examples using the same recipe | Overall pass rose from 70.4% to 71.5%, with a paired 95% interval of +0.3 to +1.7 percentage points for the change. Correct abstentions rose from 80.8% to 84.5%. Math accuracy stayed at 63.2%. |
| Alignment on a larger supervised parent | Repeat DPO and GRPO starting from the larger supervised run | DPO wrong refusals fell from 14.8% to 9.4% and SQuAD pass rose from 79.8% to 81.7%. Its overall pass moved from 72.0% to 71.9%. GRPO overall pass moved from 71.5% to 72.0% before the reward ablation. |
| GRPO reward | Increase the wrong-refusal penalty from 0.20 to 0.35 with the parent, prompts, and seed fixed | Overall pass moved from 72.0% to 72.2%, with a paired 95% interval of −0.10 to +0.51 percentage points. Wrong refusals moved from 13.6% to 13.9%. Correct abstentions rose from 88.0% to 88.8%. |
| LoRA rank | Halve rank from 16 to 8 in the smaller supervised run, with alpha-to-rank scaling held fixed | Adapter weights shrank from 69.8 MB to 34.9 MB. Overall pass moved from 70.4% to 69.9%, with a paired 95% interval of −1.01 to +0.06 percentage points. Correct abstentions fell from 80.8% to 79.1%. |

Intervals use 2,000 paired bootstrap resamples of the same evaluation items. The overall intervals for the GRPO reward and LoRA rank changes span zero.

### DPO over-refusal

The first DPO recipe wrongly refused **46.6%** of answerable SQuAD questions. Abstention appeared on the preferred side of the reading pairs much more often than on the rejected side. The revised recipe balanced abstention direction per task, added a supervised loss on the chosen reply, and increased DPO beta from 0.10 to 0.25. Wrong refusals fell to **14.8%** after the combined changes.

## Serving results

Both engines served the base model and the same six adapters from the original training comparison in FP16. Each engine used the same request manifest with 1,211 distinct evaluation items in 5,013 measured requests. Each workload started after warm-up and a prefix-cache flush. The benchmark matched KV-cache capacity to within 108 tokens. The engines used different attention kernels on the T4.

| Workload and metric | vLLM 0.35.0 | SGLang 1.0.0 |
| --- | ---: | ---: |
| Shared prefix, one concurrent request · median end-to-end latency | **0.75 s** | 0.85 s |
| Quality workload, 32 concurrent requests · successful requests/s | 2.53 | **3.71** |
| Mixed-length burst · successful requests/s | 2.12 | **2.72** |
| Mixed-length burst · p95 end-to-end latency | 73.1 s | **23.1 s** |

Both engines completed the main benchmark with zero request errors, timeouts, or skips. On 399 test items per checkpoint, served outputs agreed with the offline evaluation verdict on 99.5–100% of items. These measurements apply to the tested T4 and workloads.

**Schema-constrained decoding.** The trained adapters already produced valid JSON on all 120 paired prompts, and constraining the output left correctness at 70.0%. On a separate 112-item base-model slice, the constraint increased valid JSON from **95 to 112** and correct replies from **56 to 59** on both engines.

**Native API tool calls.** On vLLM, Base Qwen got **38/48** expected native calls right and adapted checkpoints got **8–23/48**. Many of their calls arrived as JSON in message content, the format used in training. SGLang rejected one follow-up item across all seven checkpoints.

## Run the checks

Python 3.12 and [uv](https://docs.astral.sh/uv/) are used for the local environment.

```sh
uv sync --locked
uv run python -m pytest
```

The tests use synthetic cases defined in Python. Tokenizer checks use the pinned public Qwen tokenizer when it is available. The selected adapters are stored as `sft`, `dpo`, and `grpo` on private Hugging Face alongside the experiment inputs, split manifests, and detailed evaluation and serving records.

For an authorized experiment replay, set `LLM_LAB_HF_REPO` to the artifact repo, authenticate with Hugging Face, and run `uv run python -m llm_lab.artifacts`. The loader restores the pinned input revision and checks the record split digests.

## Code map

| Area | Entry points |
| --- | --- |
| Data preparation and split checks | [prepare_data.py](scripts/prepare_data.py), [data pipeline](src/llm_lab/data/) |
| SFT, DPO, and GRPO | [SFT](scripts/train_sft.py), [DPO](scripts/train_dpo.py), [GRPO](scripts/train_grpo.py), [configs](configs/) |
| Output contract, verification, and evaluation | [contract](src/llm_lab/contract.py), [verifier](src/llm_lab/verify/), [evaluate.py](scripts/evaluate.py) |
| Serving and paired comparisons | [bench_serving.py](scripts/bench_serving.py), [bench_report.py](scripts/bench_report.py), [compare_ablations.py](scripts/compare_ablations.py) |
| Compute runners | [Kaggle](scripts/kaggle/), [Modal](scripts/modal_app.py) |
