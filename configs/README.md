# Configs

One TOML file per data build, evaluation set or training run. A run records its config, and the config
digest is part of the run identity that guards checkpoint resume. Files that produced published runs keep
their names and keys, even when the name is historical (`dpo_v2.toml`).

**Published results.** The README's three adapters come from `sft_large.toml` (SFT), `dpo_v2.toml` (DPO)
and `grpo_large_false_refusal.toml` (GRPO). The ablation rows compare those runs with the others below.

| Config | What it is | Run it produced | Used in the README |
| --- | --- | --- | --- |
| `data.toml` | Sources, caps, seed and split rules of the `data-v1` build (`scripts/prepare_data.py`) | `data-v1` | All results |
| `eval.toml` | The frozen `eval-core-v1` set and greedy decoding (`scripts/make_eval_subset.py`, `scripts/evaluate.py`) | `eval-core-v1` | All results |
| `bench.toml` | The vLLM vs SGLang serving benchmark (`scripts/bench_serving.py`) | `serve-bench-*` | Serving results |
| `sft_smoke.toml` | 100-example 4-bit QLoRA smoke test on a Kaggle T4: train, publish, resume, load in vLLM | `sft-smoke-*` | No (pipeline check) |
| `sft_smoke_l4.toml` | The same smoke test as bf16 LoRA on a Modal L4 | `sft-smoke-l4-*` | No (pipeline check) |
| `sft.toml` | **SFT (16k)**: 16,000 sampled items, 15,990 trained on | `sft-full-20261220T124903Z-f444c73` | Baseline of the data-scale and LoRA-rank ablations; parent of `dpo.toml`, `dpo_v2.toml`, `grpo.toml` |
| `sft_rank8.toml` | SFT (16k) with LoRA rank 8 instead of 16 | `sft-rank8-20261221T171550Z-9665b70` | LoRA rank ablation |
| `sft_large.toml` | **SFT-large (41k)**: 41,237 sampled items, 41,209 trained on; excludes the DPO/GRPO prompts | `sft-large-20261220T185944Z-9bcbde8` | **SFT** row; data-scale ablation |
| `dpo.toml` | First DPO recipe; it over-refused (46.6% wrong refusals), kept for that documented failure | `dpo-20261220T163257Z-aeab99a` | "DPO over-refusal" section |
| `dpo_v2.toml` | **DPO**: balanced abstain directions, an SFT term on chosen replies, beta 0.25; from SFT (16k) | `dpo-v2-20261220T173233Z-4a88669` | **DPO** row |
| `dpo_large.toml` | The `dpo_v2` recipe from the SFT-large adapter | `dpo-large-20261221T063615Z-b1a7a37` | Larger-parent ablation |
| `grpo.toml` | GRPO from SFT (16k) on 1,285 listed prompts (1,263 after the length filter) | `grpo-train-20261220T163313Z-aeab99a` | Larger-parent ablation (baseline) |
| `grpo_large.toml` | GRPO from SFT-large on 1,210 listed prompts (1,191 after the length filter) | `grpo-large-20261221T063633Z-b1a7a37` | Larger-parent ablation; baseline of the reward ablation |
| `grpo_large_false_refusal.toml` | `grpo_large` with the wrong-refusal penalty raised from 0.20 to 0.35 | `grpo-large-false-refusal-20261221T153912Z-9665b70` | **GRPO** row; reward ablation |

Smoke runs of the DPO and GRPO scripts reuse these configs with `--max-steps` or a few pairs; their run
ids carry a `-smoke` suffix.

## Counts that differ between configs and results

- **SFT examples.** A mixture lists the items sampled. `scripts/train_sft.py` then drops any example whose
  prompt plus reply exceeds `max_length` (1,536 tokens) instead of truncating it: 10 of 16,000 for SFT (16k),
  28 of 41,237 for SFT-large. Each run's `run-*.json` records the drops under `data.train.skipped`.
- **DPO prompts.** The DPO mixtures select 5,000 prompts. `scripts/sample_policy.py` drops the 1 prompt longer
  than `sampling.max_prompt_tokens` (1,400), leaving the 4,999 ids in `data/dpo/prompts-v1.txt`. SFT-large
  excludes exactly those 4,999 ids.
- **GRPO prompts.** `scripts/train_grpo.py` drops listed prompts longer than `train.max_prompt_tokens` (1,024).

## Keys that tie configs together

- `sft_config` (DPO/GRPO): the SFT config that supplies the model, the data version and the prompt selection.
  Prompts are drawn from train items that run never trained on.
- `parent_sft_config` (DPO/GRPO, optional, default `sft_config`): the SFT run that trained the starting
  adapter. `sample_policy.py` and `train_grpo.py` stop if any prompt was one of its training items. This key
  stays out of the run identity because it only feeds that check.
- `exclude_ids_file` (SFT): train ids never used for SFT; its digest joins the run identity.
- `prompt_ids_file` (GRPO): the pinned prompt list from `scripts/select_grpo_prompts.py`.
