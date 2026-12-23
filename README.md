# Qwen Post-Training and Serving Lab

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

How much does post-training improve a 1.7B model's ability to answer from evidence, use tools, and abstain when information is missing? This lab trains and evaluates Qwen3-1.7B with supervised fine-tuning (SFT), direct preference optimization (DPO), and group relative policy optimization (GRPO). It also compares vLLM and SGLang serving on one NVIDIA T4.

- **Post-training.** Overall pass rate rose from **57.7% to 72.2%** on 7,909 held-out examples. Supervised fine-tuning produced most of the gain.
- **Grounding.** On 1,000 questions with missing evidence, GRPO correctly abstained **88.8%** of the time, compared with **21.7%** for base Qwen. Wrong refusals on answerable questions rose from **1.7% to 13.9%**.
- **Serving.** vLLM and SGLang completed **10,026 measured requests** on a single T4. vLLM had lower median latency in the single-request test. SGLang had higher throughput under concurrent and burst traffic.

## Model results

Each row is one LoRA adapter on Qwen3-1.7B, the run with the highest overall pass rate among the fully evaluated runs of its method. Base Qwen is the original conversational checkpoint, evaluated zero-shot with the same prompt.

| Model | Started from | Overall pass | Schema valid | Tool-use pass | Math accuracy | MMLU accuracy | Correct abstentions ↑ | Wrong refusals ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen | n/a | 57.7% | 93.0% | 61.9% | 68.4% | 57.5% | 21.7% | 1.7% |
| SFT | Base Qwen | 71.5% | 97.3% | 72.1% | 63.2% | 61.9% | 84.5% | 9.4% |
| DPO | SFT (16k) | 72.0% | 97.4% | 72.4% | 66.9% | 62.6% | 88.2% | 14.8% |
| GRPO | SFT | **72.2%** | 97.2% | **72.8%** | 64.7% | 62.2% | **88.8%** | 13.9% |

SFT here is the 41k-example run. The selected DPO run started from the earlier 16k-example SFT run. The same DPO recipe on the 41k parent scored 71.9% overall with 9.4% wrong refusals (see [ablations](#experiments-and-ablations)).

The task mix rewards both answering and abstaining. SFT raised tool-use pass and correct abstentions, with a drop in math accuracy. DPO recovered most of the math loss. GRPO had the most correct abstentions, while all three adapters refused more answerable questions than Base Qwen.

**Abstention reasons are not scored.** An abstention earns credit on any item that should be abstained on, whatever reason it gives. If the reason must also match (`insufficient_evidence` for passages, `no_suitable_tool` for tools), overall pass becomes 51.9% (Base), 70.6% (SFT), 70.7% (DPO) and 71.4% (GRPO). The order is unchanged, and the gain over Base grows. `scripts/rescore_predictions.py --strict-abstention-reason` reproduces these numbers from saved predictions.

## Methodology

**Data and splits.** Training used xLAM for tool calls, GSM8K train for math, and SQuAD v2 train for passage QA. Related examples stay in the same split. The preparation pipeline removes training and validation prompts that exactly match an evaluation prompt after normalization or share a sequence of 13 words with one. BFCL, GSM8K test, SQuAD v2 dev, and MMLU test are reserved for evaluation, and the split builder refuses to place their items anywhere else. The [data pipeline](src/llm_lab/data/) defines the pinned sources and split rules, and the build is bit-for-bit reproducible ([below](#rebuild-the-data)).

**Output contract.** One JSON object represents an answer, a tool call, or an abstention. The same prompt contract is used across training and evaluation. The verifier checks JSON parsing, schema validity, and task correctness separately. Correctness requires the expected answer, the expected tool and arguments, or an abstention when the passage lacks evidence or no suitable tool is available. Tool calls are scored against references without executing them. The main comparison uses unconstrained generation with thinking disabled. Schema-constrained decoding is measured separately.

**Training.** All released adapters use rank-16 LoRA on Qwen3-1.7B at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, trained in BF16 on an NVIDIA L4. DPO and GRPO each start from an SFT adapter, and their prompts come from training items that SFT parent never saw.

| Method | Training recipe |
| --- | --- |
| [SFT](configs/sft_large.toml) | Train on verifier-checked JSON replies, applying the loss to the reply tokens. The selected run used 41,209 examples. |
| [DPO](configs/dpo_v2.toml) | Sample four replies per prompt from the SFT checkpoint. Use the verifier to build 2,323 preference pairs, balance abstention direction by task, and add a supervised loss on chosen replies. |
| [GRPO](configs/grpo_large_false_refusal.toml) | Select prompts where the SFT model's samples disagree in correctness. Sample four completions per prompt, score format and correctness with a verifier reward, and penalize wrong refusals and unsupported replies. A KL term anchors the policy to the SFT checkpoint. |

[configs/README.md](configs/README.md) maps every config to the run it produced.

**Evaluation.** All models use the same 7,909 held-out items, greedy FP16 decoding on an L4, an 8,192-token context, and a 512-token completion limit. The overall rate pools 3,450 BFCL tool-use, 1,319 GSM8K, 2,000 SQuAD v2, and 1,140 MMLU items. Correct abstentions and wrong refusals use the 1,000 unanswerable and 1,000 answerable SQuAD items respectively. Malformed and truncated completions stay in the denominator.

## Experiments and ablations

| Experiment | What changed | Observed result |
| --- | --- | --- |
| Few-shot baseline | Add verified training examples to base-model prompts where demonstrations are available | Math accuracy rose from 68.4% to 70.0%. Tool-use pass fell from 61.9% to 52.8%, and overall pass fell from 57.7% to 54.2%. |
| SFT data scale | Increase the supervised training set from 15,990 to 41,209 examples using the same recipe | Overall pass rose from 70.4% to 71.5%, with a paired 95% interval of +0.3 to +1.7 percentage points. Correct abstentions rose from 80.8% to 84.5%. Math accuracy stayed at 63.2%. |
| Alignment on a larger SFT parent | Repeat DPO and GRPO starting from the 41k SFT run | DPO wrong refusals fell from 14.8% to 9.4% and SQuAD pass rose from 79.8% to 81.7%, while overall pass moved from 72.0% to 71.9%. GRPO overall pass moved from 71.5% to 72.0% before the reward ablation. |
| GRPO reward | Increase the wrong-refusal penalty from 0.20 to 0.35 with the parent, prompts, and seed fixed | Overall pass moved from 72.0% to 72.2%, with a paired 95% interval of −0.10 to +0.51 percentage points. Wrong refusals moved from 13.6% to 13.9%, so the larger penalty did not reduce them. Correct abstentions rose from 88.0% to 88.8%. |
| LoRA rank | Halve rank from 16 to 8 in the 16k SFT run, with alpha-to-rank scaling held fixed | Adapter weights shrank from 69.8 MB to 34.9 MB. Overall pass moved from 70.4% to 69.9%, with a paired 95% interval of −1.01 to +0.06 percentage points. Correct abstentions fell from 80.8% to 79.1%. |

Intervals use 2,000 paired bootstrap resamples of the same evaluation items ([compare_ablations.py](scripts/compare_ablations.py)). The overall intervals for the GRPO reward and LoRA rank changes span zero.

### DPO over-refusal

The first DPO recipe wrongly refused **46.6%** of answerable SQuAD questions. Abstention appeared on the preferred side of the reading pairs much more often than on the rejected side. The revised recipe balanced abstention direction per task, added a supervised loss on the chosen reply, and increased DPO beta from 0.10 to 0.25. Wrong refusals fell to **14.8%** after the combined changes. With `balance_abstain_direction` set, as in the DPO config, the pair builder refuses to emit an unbalanced set ([dpo_pairs.py](src/llm_lab/dpo_pairs.py)).

## Serving results

Both engines served Base Qwen and six adapters in FP16 through multi-LoRA: SFT, DPO, and GRPO trained from each of the two SFT parents. (The reward-ablation GRPO adapter in the table above was trained after this benchmark.) Each engine used the same request manifest with 1,211 distinct evaluation items in 5,013 measured requests. Each workload started after warm-up and a prefix-cache flush. KV-cache capacity was matched to within 108 tokens. The engines used different attention kernels on the T4.

| Workload and metric | vLLM 0.35.0 | SGLang 1.0.0 |
| --- | ---: | ---: |
| Shared prefix, one concurrent request · median end-to-end latency | **0.75 s** | 0.85 s |
| Quality workload, 32 concurrent requests · successful requests/s | 2.53 | **3.71** |
| Mixed-length burst · successful requests/s | 2.12 | **2.72** |
| Mixed-length burst · p95 end-to-end latency | 73.1 s | **23.1 s** |

Both engines completed the main benchmark with zero request errors, timeouts, or skips. On 399 test items per checkpoint, served outputs agreed with the offline evaluation verdict on 99.5–100% of items. These measurements apply to the tested T4 and workloads.

**Schema-constrained decoding.** On 120 paired prompts, the trained adapters already produced valid JSON every time, and constraining the output left their correctness unchanged at 70.0%. On a separate 112-item slice, the constraint raised Base Qwen's valid JSON from **95 to 112** and its correct replies from **56 to 59** on both engines.

**Native API tool calls.** Here the tools were sent in the API's `tools` field and a call had to come back in `tool_calls`. On vLLM, Base Qwen got **38/48** expected calls right and the adapters got **8–23/48**, because many adapter calls arrived as JSON in the message content, the format used in training. SGLang returned HTTP 400 for one of the 60 items with every checkpoint; the logs do not say why.

## Run it

Everything before the GPU section runs on a laptop without a GPU. Python 3.12 and [uv](https://docs.astral.sh/uv/) are used throughout.

```sh
uv sync --locked
uv run pytest                      # unit tests, privacy and secret scans, pin consistency
uv run ruff check . && uv run ruff format --check .
```

### Rebuild the data

```sh
uv run hf auth login                       # xLAM is gated: accept its terms on Hugging Face first
uv run python scripts/prepare_data.py      # pinned GSM8K, SQuAD v2, BFCL, MMLU, xLAM revisions
uv run python scripts/make_eval_subset.py  # the frozen 7,909-item evaluation set
```

The build writes records to `artifacts/data/data-v1/` and id manifests to `data/manifests/data-v1/`. It is deterministic. `summary.json` lists each split's digest, and a complete build matches the one used for every result here:

| Split | Items | Manifest SHA-256 (prefix) |
| --- | ---: | --- |
| train | 48,574 | `9938dc13437e510c` |
| validation | 1,826 | `c3ede762ec3193a8` |
| test | 16,642 | `288762c5ce27cf1c` |
| regression | 1,140 | `11308780e1cc859a` |

`prepare_data.py --skip-source xlam` builds everything else without the gated dataset, which is enough to check the pipeline. The evaluation subset and tool-use training need xLAM.

### Re-score predictions

```sh
uv run python scripts/rescore_predictions.py RUN_DIR --check --strict-abstention-reason
```

`RUN_DIR` is any folder written by `scripts/evaluate.py`. The script re-runs the verifier on its `predictions.jsonl`, fails if any verdict or metric differs from what was stored, and reports the strict abstention-reason pass rates.

### GPU: train and evaluate

The same scripts run in three places.

**Your own Linux GPU.** Create the environments from [requirements/](requirements/) (each file shows its install commands), then call the scripts directly. The smoke config trains on 100 examples in a few minutes; `configs/sft_large.toml` is the full run (about 2.8 GPU-hours on an L4). Both need a GPU with native BF16.

```sh
.venv-train/bin/python scripts/train_sft.py --config configs/sft_smoke_l4.toml --run-name sft-smoke --out-dir runs --no-hub
.venv-vllm/bin/python scripts/evaluate.py --stage sft-smoke --mode zero --per-source 15 \
    --adapter /tmp/llm-lab/ckpt/sft-smoke/final-adapter --out-dir runs
```

DPO adds `sample_policy.py` → `build_dpo_pairs.py` → `train_dpo.py`, and GRPO adds `select_grpo_prompts.py` → `train_grpo.py`. Each script's `--help` lists its inputs, and [configs/README.md](configs/README.md) gives the config for each published run.

**Remote runners (Modal, Kaggle).** These run only committed, pushed code, scan the bundle for credentials, restore the data inputs from your Hugging Face model repo, and publish results back to it. Set up once:

```sh
cp .env.example .env                       # then fill in LLM_LAB_HF_REPO and the runner keys
uv run hf repos create <your-hf-user>/<repo-name> --private
uv run python -m llm_lab.artifacts upload  # verifies the local build, uploads it, prints the revision
# add LLM_LAB_INPUTS_REVISION=<printed revision> to .env
```

- **[Modal](scripts/modal_app.py)** (L4) runs training and offline evaluation. After `uv run modal setup`, create the volume and copy the records once, then start a job:
  ```sh
  uv run modal volume create llm-post-training-serving-lab
  uv run modal volume put llm-post-training-serving-lab artifacts/data/data-v1/records /data/data-v1/records
  uv run modal run scripts/modal_app.py --job sft-smoke-l4
  ```
  An optional monthly spend guard is described in `.env.example`.
- **[Kaggle](scripts/kaggle/)** (T4) ran the serving benchmark. Set `KAGGLE_USERNAME` and `KAGGLE_API_TOKEN` in `.env`, and give the runner notebook an `HF_API_TOKEN` Kaggle secret (or set `LLM_LAB_KAGGLE_TOKEN_DATASET`). `uv run python scripts/kaggle/launch.py eval-base-smoke --wait` evaluates the base model on a small slice. The `serve-bench` jobs also need the adapters listed in `configs/bench.toml` in your repo under `adapters/<run>/`.

Settings are read from the environment or a gitignored `.env`; [.env.example](.env.example) documents every key. Hugging Face credentials come from `hf auth login` or an exported `HF_TOKEN`. No account, repo id, or credential is written in the code.

## Models and artifacts

The SFT, DPO, and GRPO adapters, the run records, predictions, and serving logs are stored in a gated Hugging Face repository, available on request.

## Code map

| Area | Entry points |
| --- | --- |
| Data preparation and split checks | [prepare_data.py](scripts/prepare_data.py), [data pipeline](src/llm_lab/data/), [splits](src/llm_lab/data/splits.py) |
| SFT, DPO, and GRPO | [SFT](scripts/train_sft.py), [DPO](scripts/train_dpo.py), [GRPO](scripts/train_grpo.py), [rewards](src/llm_lab/rewards.py), [configs](configs/) |
| Output contract, verification, and evaluation | [contract](src/llm_lab/contract.py), [verifier](src/llm_lab/verify/), [evaluate.py](scripts/evaluate.py), [rescore_predictions.py](scripts/rescore_predictions.py) |
| Serving and paired comparisons | [bench_serving.py](scripts/bench_serving.py), [bench_report.py](scripts/bench_report.py), [compare_ablations.py](scripts/compare_ablations.py) |
| Compute runners and inputs | [Kaggle](scripts/kaggle/), [Modal](scripts/modal_app.py), [artifacts](src/llm_lab/artifacts.py), [settings](src/llm_lab/settings.py) |

## Limitations

- **Selection used the test set.** Each method's row is its best run on the same held-out items, so the reported numbers are slightly optimistic. The paired intervals compare runs; they do not correct for this choice.
- **One seed per run.** Differences of a few tenths of a point are within run-to-run noise.
- **Calibration is not measured.** The checkpoints produce no comparable confidence scores.
- **Serving results are for one T4** and the tested workloads; the two engines used different attention kernels.

## Data and licenses

The code is released under the [Apache License 2.0](LICENSE). The base model and datasets keep their own licenses:

| Source | Use | License |
| --- | --- | --- |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | Base model | Apache-2.0 |
| [xLAM function calling 60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) | Tool-use training | CC-BY-4.0 |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | Math training and test | MIT |
| [SQuAD v2](https://huggingface.co/datasets/rajpurkar/squad_v2) | Passage QA training and test | CC-BY-SA-4.0 |
| [Berkeley Function Calling Leaderboard](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) | Tool-use test only | Apache-2.0 |
| [MMLU](https://huggingface.co/datasets/cais/mmlu) | Regression test only | MIT |

The repository contains no dataset text: only item ids, digests, and model outputs on a few probe items.
