---
name: ai-model-training SKill
description: Train, fine-tune, or evaluate language models, and design or debug LLM agents. Use for pretraining, SFT, LoRA/QLoRA, DPO/GRPO/RLVR, quantization, serving, eval harnesses, VRAM budgeting, and for agent loops, tool design, context engineering, RAG, and multi-agent systems. Triggers on "fine-tune", "train a model", "LoRA", "RLHF", "build an agent", "tool calling", "context window", "eval".
---

# AI model training and agent engineering — complete single-file edition

Everything from the 17-file pack, inlined: the router, 13 reference sections, and 3 runnable
scripts. Copy this whole file as a `SKILL.md` and it works standalone — no `reference/` or
`scripts/` directories needed. Where the original said "read `reference/train-03-finetune.md`",
jump to the matching section below.

Contents: the router, then Part 1 training (decide, data, pretrain, finetune, posttrain, eval,
serve), then Part 2 agents (decide, loop, tools, context, multiagent, eval), then Part 3 the
three scripts as copy-pasteable source.

---

# ROUTER

Two tracks. Route first, then read only the section the task needs.

- **Training track** — building or adapting model weights.
- **Agent track** — building systems on top of existing models.

If the request is "make the model better at X", start with the agent track. Prompting,
retrieval, and tool design solve most of what people bring to fine-tuning, at a fraction of
the cost and time.

| Request | Section |
|---|---|
| Should I fine-tune at all? | 1.0 Decide **first** |
| Dataset building, formatting, decontamination | 1.1 Data |
| Pretrain from scratch, architecture, scaling | 1.2 Pretrain |
| SFT, LoRA, QLoRA, hyperparameters, OOM | 1.3 Finetune |
| DPO, GRPO, RLVR, alignment | 1.4 Posttrain |
| Benchmarks, LLM-as-judge, eval harnesses | 1.5 Eval |
| Quantization, vLLM, deployment | 1.6 Serve |
| Workflow or agent? autonomy level | 2.0 Decide **first** |
| Building the loop, stop conditions, errors | 2.1 Loop |
| Tool schemas, descriptions, sandboxing | 2.2 Tools |
| Context limits, compaction, RAG, memory | 2.3 Context |
| Orchestrator, subagents, delegation | 2.4 Multi-agent |
| Agent metrics, tracing, rollout | 2.5 Agent eval |

Read the two decide sections before their tracks. They exist to stop expensive work that was
not needed.

## Non-negotiables

These apply to every task in both tracks.

**Build the eval first.** Before training or building, write 50–200 examples from the real
distribution with known-good outputs, plus the baseline number from the current approach. A
project without this cannot tell improvement from regression, and cannot defend a result.
This is the most-skipped and most-costly omission in the field.

**Establish the cheap baseline before the expensive one.** Prompt engineering, then few-shot,
then RAG, then fine-tuning. Report the delta against that baseline, not against nothing.

**Never claim a number you did not measure.** Benchmark scores are implementation-dependent —
identical weights score ~15 points apart across harnesses. Always state the harness, the
few-shot count, and the settings alongside any score. Never compare across harnesses.

**Smoke test before the long run.** One step, tiny batch, `--limit 10`. Confirm loss is near
`ln(vocab_size)` at init, confirm the shapes and the template. Hours die to bugs that a
60-second run catches.

**Verify what you assert.** If a script was not executed, say so. If a claim comes from a
model release note rather than an independent eval, say that too.

## Fast answers to the questions asked most

**"Should I fine-tune?"** Probably not yet. Fine-tuning teaches *behavior, format, and
style*. It does not reliably add knowledge — use retrieval for facts. See 1.0.

**"Will it fit on my GPU?"** Run `vram_calc.py --params 8 --vram 12` (Part 3). Rules of thumb:
inference at 4-bit needs ~0.6 GB per billion params; QLoRA training needs ~1 GB per billion;
full fine-tuning needs ~16 GB per billion. LoRA trains ~0.1–1% of parameters and reaches
within a point or two of full fine-tuning on most tasks.

**"How much data?"** 500–1,000 well-curated examples beat 50,000 scraped ones. Quality and
diversity dominate volume. Start at 1,000 and add only if the eval says to.

**"Which method?"** Demonstrations only → SFT. Preference pairs → DPO. Binary feedback → KTO.
**A programmatic correctness checker → GRPO with verifiable rewards**, which is the strongest
option when it applies and the one people overlook.

**"Why is my fine-tune worse?"** In order of likelihood: chat template mismatch between
training and inference, overfitting (>3 epochs on a small set), learning rate too high, loss
computed on prompt tokens instead of completions only, or eval measuring something other than
what you tuned.

**"Workflow or agent?"** If you can draw the flowchart, write the flowchart. Agents cost
20–50× a single call and fail in compounding ways. See 2.0.

**"My agent loops forever."** You are missing stop conditions. All four are required: task
complete, step cap, budget cap, and no-progress detection. See 2.1.

**"My agent calls the wrong tool."** Almost always a tool description problem, not a model
problem. Descriptions need when-to-use, when-NOT-to-use, and an example call. Past ~10–15
tools, selection accuracy degrades — split into subagents. See 2.2.

**"It degrades on long tasks."** Context rot: quality falls well before the window limit.
Compact early, and write state to files rather than carrying it in context. See 2.3.

## Scripts

Standalone, dependency-light. Full source in Part 3.

- `vram_calc.py` (3.1) — memory budget across inference, full FT, LoRA, QLoRA. Stdlib only.
- `tiny_transformer.py` (3.2) — complete modern decoder in one file (RMSNorm, RoPE, SwiGLU,
  GQA, weight tying) plus a training loop. Runs on CPU with built-in sample text. Needs torch.
- `agent_loop.py` (3.3) — full agent loop with tool registry, all four stop conditions,
  error recovery, and trajectory logging. Runs offline against a scripted model. Stdlib only.

Read a script before modifying it; each carries inline commentary explaining *why* each
choice is made, which is often the part the user needs.

These were written and statically reviewed but not executed in the authoring environment
(no GPU, no PyTorch). Run the two stdlib ones first — they need no setup — and treat the
first run of `tiny_transformer.py` as the smoke test the skill asks for elsewhere.

## Reporting results

State the baseline, the method, the delta, the cost, and what you could not verify. A
defensible claim looks like: "71% on our 150-example held-out set versus 58% prompt-only
baseline, same judge, lm-eval 5-shot, ~40 min on one A100." An indefensible one looks like
"it works better now."

---

# PART 1 — TRAINING TRACK

## 1.0 Decide: do you actually need to train?

Most "we need to fine-tune" requests are solved cheaper somewhere else. Work down this
list and stop at the first row that fits. Training is the most expensive and least
reversible option on the page.

| Symptom | Right fix | Not training because |
|---|---|---|
| Model lacks facts about your domain/docs | RAG | Fine-tuning teaches style, not recall. New facts need retrieval. |
| Output shape is wrong (needs JSON, fields) | Structured outputs / grammar-constrained decoding | Schema enforcement is deterministic; training is probabilistic. |
| Model ignores instructions sometimes | Better prompt, few-shot examples, decomposition | You haven't exhausted the free option yet. |
| Needs a tool/API/live data | Agent with tools | Weights can't know today's price. |
| Too slow or expensive | Smaller model, quantization, caching, routing | Training won't cut latency. |
| Consistent *style/format/persona* at low cost | **SFT (LoRA/QLoRA)** | This is the real fine-tuning use case. |
| Needs a skill absent from all base models | **SFT + RL** | Legitimate, expensive. |
| Domain has its own token distribution (code, DNA, non-Latin script, logs) | **Continued pretraining** then SFT | Rare but real. |
| You want to learn how models work end to end | **Pretrain small from scratch** | Educational, not a production path. |

### The honest cost of "from scratch"

Training a *competitive* general LLM from scratch is out of reach on one GPU — frontier
runs are thousands of accelerators for months. That is a budget problem, not a skill problem.

What single-GPU from-scratch *is* good for, and genuinely worth doing:

- A 10–150M parameter model on a narrow corpus. Trains in hours to days. Teaches you
  tokenization, attention, the loss curve, sampling, and every failure mode, for real.
- A small domain model where the domain is narrow enough that scale isn't the bottleneck
  (chess moves, a DSL, one protein family, structured logs).

Route the "from scratch" ambition to 1.2. Be direct that the result will be a working model
that is not a general chatbot, and that this is the expected outcome rather than a failure.

### Hardware reality check (ask before recommending anything)

VRAM decides the whole plan, so establish it first.

| VRAM | Full fine-tune | QLoRA SFT | Comfortable from-scratch |
|---|---|---|---|
| 8 GB | 0.5B | up to ~7–8B | ~30M params |
| 12 GB | ~1B | ~8B comfortably | ~60M |
| 16 GB | ~1.5–3B | 8–12B | ~120M |
| 24 GB | ~3–7B | 12–14B, 32B tight | ~350M |

Rules of thumb: inference in fp16 needs ~2 GB per 1B params; full fine-tuning needs
roughly 12–16× params in bytes once optimizer states and gradients are counted, which is
why full FT falls off a cliff; QLoRA holds base weights in 4-bit and trains small adapters,
which is what makes 8B-on-12GB possible.

### Data volume expectations

Set these before anyone starts collecting, because "more data" is the usual wrong instinct.

- ~500 good examples: style, tone, format adaptation. Often enough. Start here.
- 1,000–5,000: domain specialization.
- Beyond ~5,000: diminishing returns unless you are adding genuinely new capability.
- Quality dominates quantity. 500 clean, consistent, deduplicated examples beat 50,000
  scraped ones, and a handful of contradictory examples visibly degrades a small model.

### Order of operations

1. Define the eval **first**. If you cannot measure it, you cannot tell whether training
   helped, and you will ship vibes. See 1.5.
2. Establish the prompt-only baseline on that eval. This is the number to beat.
3. Only then train. Compare against the baseline, not against your expectations.

Skipping step 1 is the single most common reason a fine-tuning project produces no
defensible result.

---

## 1.1 Data: the part that actually determines quality

Model quality tracks data quality far more tightly than it tracks architecture. An
afternoon spent cleaning data beats a week spent tuning hyperparameters. Nearly every
disappointing fine-tune traces back to this section rather than to the training config.

### Format for SFT

Use chat format and apply the base model's own chat template — never hand-roll the special
tokens. Each model family uses different ones, and a mismatch between training and
inference format silently degrades output in ways that look like the model "not learning".

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(BASE_MODEL)

messages = [
    {"role": "system",    "content": "You are a helpful assistant."},
    {"role": "user",      "content": "..."},
    {"role": "assistant", "content": "..."},
]
text = tok.apply_chat_template(messages, tokenize=False)
```

Store as JSONL, one object per line, with a `messages` list. It is the format every current
trainer accepts.

**Mask the prompt.** Compute loss only on assistant tokens. If you train on user tokens
too, the model learns to generate user turns and will hallucinate both sides of the
conversation. Most high-level trainers expose this (`train_on_responses_only` in Unsloth,
`DataCollatorForCompletionOnlyLM` in TRL). Verify it is on — this is a very common
silent bug.

### Quality checklist

Run all of these before training. Each catches a failure that is invisible later.

1. **Deduplicate.** Exact match first, then near-duplicate via MinHash/embeddings.
   Duplicates cause memorization and inflate your eval if they cross the split.
2. **Decontaminate.** Remove any training row that overlaps your eval set. Do this after
   dedup and before splitting. Skipping it means your eval measures recall of the answer key.
3. **Length audit.** Plot the token-length distribution. Rows longer than your
   `max_seq_length` get truncated mid-answer, teaching the model to stop abruptly.
4. **Consistency audit.** Contradictory examples are worse than missing ones. If half your
   data answers tersely and half verbosely, you are training for high variance.
5. **Read 50 rows by hand.** No substitute exists. You will find issues no script catches.
6. **Hold out a real test set** before any training, and never look at it during iteration.

### Synthetic data

Practical and legitimate, with two caveats. Generate with a stronger model, then filter
hard — verify programmatically where you can (does the code run, does the math check, does
the JSON parse) and drop anything that fails. Ungated synthetic data compounds the
generator's biases and quirks into your model. Also confirm the generating model's terms
permit training on its outputs; this varies by provider and is a real constraint, not a
formality.

### Pretraining corpora (from-scratch runs)

For a from-scratch run the corpus determines what the model can ever do. Small, clean,
narrow beats large and messy at this scale.

- Classic starters: TinyStories (tiny models produce coherent English fast), WikiText-103,
  a single-domain scrape you control.
- Target roughly 20 tokens per parameter as a compute-efficient floor (Chinchilla-style).
  A 50M model wants ~1B tokens. Below that the model undertrains; well above it you are
  spending time for marginal gain at this scale.
- Normalize unicode, strip boilerplate, drop near-empty documents, and shuffle at the
  document level before packing into sequences.

### The split

Three-way: train / validation / test. Validation drives early stopping and checkpoint
selection; test gets touched once, at the end. If you tune against test, you have no
honest number to report and will discover the gap only in production.

---

## 1.2 Pretraining from scratch on one GPU

This is the educational path and the honest one: you will build a working transformer,
watch it learn, and understand every component. You will not get a general chatbot. Set
that expectation explicitly at the start — a 50M model trained on TinyStories writes
coherent children's stories and nothing more, and that is a success, not a shortfall.

### Sizing to your GPU

Pick from this table and do not exceed it. The listed sizes leave room for activations at
a reasonable batch size.

| VRAM | Params | d_model | layers | heads | ctx | Corpus | Wall time |
|---|---|---|---|---|---|---|---|
| 8 GB | ~30M | 384 | 6 | 6 | 512 | ~600M tok | 4–8 h |
| 12 GB | ~60M | 512 | 8 | 8 | 512 | ~1.2B tok | 8–16 h |
| 16 GB | ~120M | 768 | 12 | 12 | 1024 | ~2.5B tok | ~1 day |
| 24 GB | ~350M | 1024 | 24 | 16 | 1024 | ~7B tok | 2–4 days |

Keep `d_model / n_heads` at 64. Token budget follows ~20 tokens per parameter.

### Tokenizer

Train your own only if your domain's token distribution genuinely differs from general
text (code, non-Latin script, DNA, structured logs). Otherwise reuse an existing tokenizer
and spend the time on data.

```python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

tok = Tokenizer(models.BPE(unk_token=None))
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
trainer = trainers.BpeTrainer(
    vocab_size=8000,          # small model -> small vocab
    special_tokens=["<|endoftext|>", "<|pad|>"],
)
tok.train(["corpus.txt"], trainer)
tok.save("tokenizer.json")
```

Vocab size is a real tradeoff: the embedding matrix is `vocab_size × d_model`, so on a 30M
model a 50k vocab wastes most of your parameter budget on embeddings. Use 4k–16k for tiny
models. Check compression (`chars / tokens`, typically ~3.5–4.5 for English) — a bad ratio
means you are wasting context.

### Architecture: current defaults

The 2017 transformer has been superseded on several points. Use these unless you have a
reason not to; each is a well-replicated improvement.

| Component | Use | Instead of | Why |
|---|---|---|---|
| Norm placement | Pre-norm (before attn/MLP) | Post-norm | Post-norm needs warmup tricks to converge at all |
| Norm type | RMSNorm | LayerNorm | Same quality, cheaper, one less parameter set |
| Position | RoPE | Learned/sinusoidal absolute | Extrapolates past training length |
| Activation | SwiGLU | ReLU/GELU | Consistent quality win; set `d_ff ≈ 8/3 × d_model` |
| Attention | GQA (small models: MHA is fine) | MHA at scale | Shrinks KV cache at inference |
| Bias terms | Off | On | No quality cost, fewer params |
| Attention impl | FlashAttention / SDPA | Hand-rolled softmax | Large memory + speed win, same math |

In PyTorch, `F.scaled_dot_product_attention` gives you a fused kernel for free — prefer it
over writing the softmax by hand.

Weight tying (sharing input embedding and output projection) saves `vocab × d_model`
parameters and usually helps at small scale.

### Training loop essentials

- **Optimizer:** AdamW, `betas=(0.9, 0.95)`, `weight_decay=0.1`. Exclude norms and biases
  from weight decay.
- **LR:** ~3e-4 for tiny models, lower as you scale (~1e-4 by 350M). Linear warmup over
  the first 1–2% of steps, then cosine decay to ~10% of peak. Warmup is not optional;
  without it early steps blow up the loss.
- **Grad clipping:** 1.0. This is your main defence against loss spikes.
- **Precision:** bf16 if your GPU supports it (Ampere/RTX 30-series and newer), otherwise
  fp16 with a grad scaler. bf16 is meaningfully more stable — prefer it.
- **Batch:** maximize per-device batch until you hit OOM, then use gradient accumulation to
  reach an effective batch of ~0.5M tokens. Small effective batches make the loss noisy.
- **Sequence packing:** concatenate documents with an EOS separator and chunk to fixed
  length. Padding short sequences wastes a large fraction of compute.
- **Checkpoint every N steps**, keep the last few, and save optimizer state so you can
  resume. Colab disconnects and power cuts are routine, not exceptional.
- **`torch.compile`** for a solid speedup after the loop is verified working. Adds
  compile time on the first step; enable it once the code is stable, not while debugging.

### Reading the loss curve

| Symptom | Cause | Fix |
|---|---|---|
| Loss flat at `ln(vocab_size)` | Not learning at all | LR too low; check labels are shifted; check masking |
| Loss → NaN | Overflow / bad LR | Lower LR, verify grad clipping, prefer bf16 over fp16 |
| Sharp spike, partial recovery | Bad data batch or LR too high | Clip grads, lower LR, inspect that batch |
| Train down, val up | Overfitting | More data, early stop; expected on tiny corpora |
| Both plateau early | Underfitting / too small | Bigger model or more tokens |
| Sawtooth per epoch | Memorizing epoch boundaries | More data, better shuffling |

Sanity check: expected initial loss is `ln(vocab_size)` — about 9.0 for a 8k vocab. If step
0 is far from that, something is wrong before training even starts. Also try deliberately
overfitting a single batch to near-zero loss; if it cannot, the bug is in your loop, not
your data.

### Evaluate as you go

Log validation loss and perplexity, and generate a fixed sample prompt at every checkpoint.
The sample text tells you things the loss number hides — you will see grammar appear, then
local coherence, then long-range structure, in that order.

---

## 1.3 Fine-tuning: LoRA and QLoRA on one GPU

This is the path that actually pays off on consumer hardware. You freeze a pretrained base
model and train small adapter matrices alongside it, getting most of the benefit of full
fine-tuning at a fraction of the memory.

### Why it fits in your VRAM

Full fine-tuning holds weights, gradients, and two optimizer states per parameter — roughly
12–16 bytes per parameter, so an 8B model needs well over 100 GB. LoRA freezes the base and
injects trainable low-rank matrices into the linear layers, cutting trainable parameters to
under 1%. QLoRA goes further and holds the frozen base in 4-bit (NF4), which is what makes
an 8B fine-tune fit on a 12 GB card.

Expect QLoRA to reach ~90–95% of full fine-tuning quality. On 12 GB or less that tradeoff
is not really a choice, and for style/format/domain adaptation the gap rarely matters.

### Choosing a base model

Current small-model defaults (verified Aug 2026 — re-check before recommending, this tier
rotates every few months):

| VRAM | Reasonable picks |
|---|---|
| 8 GB | Llama 3.2 1B/3B, Qwen3 1.7B, Gemma 3 1B/4B, Phi-4-mini 3.8B |
| 12 GB | Qwen3 4B/8B, Gemma 3 4B, LFM2.5-8B-A1B |
| 16 GB | Qwen3 8B, Gemma 3 12B, Gemma 4 12B |
| 24 GB | Qwen3 14B, Qwen3.6-27B (tight), Mellum 2 12B-A2.5B for code |

Safe default: **Qwen3 4B or 8B**. Strong across tasks, permissive license, well supported by
every trainer. Gemma 3 4B if you need vision or wide language coverage.

Two selection rules that matter more than the leaderboard: pick the `-Instruct`/`-it`
variant unless you are doing continued pretraining, and confirm the license permits your
use — several popular weights carry usage restrictions that bite at deployment, not at
training.

### Library choice

| Library | Use when |
|---|---|
| **Unsloth** | Single consumer GPU. The default here — custom kernels give roughly 2–5× speedup and lower memory. Open-source version is single-GPU only. |
| **TRL** | You want the standard HF-native path. v1.0 (Apr 2026) unifies SFT/DPO/KTO/ORPO/GRPO trainers. |
| **Axolotl** | YAML-driven configs, multi-GPU production runs. |
| **TorchTune** | PyTorch-native, FSDP2, multi-node. |

For this skill's target (one GPU), reach for Unsloth first and TRL when you need a trainer
Unsloth doesn't wrap.

### Hyperparameters that matter

Start here and change one thing at a time.

- **`r` (rank):** 16 is a good default. 8 for simple style adaptation, 32–64 when teaching a
  genuinely new skill. Higher rank costs memory and overfits faster on small datasets.
- **`lora_alpha`:** set equal to `r` (scaling is `alpha/r`). Setting `alpha = 2r` is also
  common; just be consistent and treat it as one knob, not two.
- **`target_modules`:** all linear layers — `q_proj, k_proj, v_proj, o_proj, gate_proj,
  up_proj, down_proj`. Attention-only is a legacy default that leaves quality on the table.
- **`lora_dropout`:** 0 for speed on most runs; 0.05–0.1 if overfitting.
- **LR:** 2e-4 is the standard LoRA starting point — much higher than full fine-tuning
  because you are training few parameters. 1e-4 for larger models or bigger datasets.
- **Epochs:** 1–3. Small models overfit fast; watch validation loss rather than trusting a
  fixed count.
- **Scheduler:** linear or cosine with ~5% warmup.
- **`max_seq_length`:** as short as your data allows. Memory scales with it, and padding to
  a long ceiling wastes most of your compute.

Variants worth knowing: **LoRA+** (higher LR on the B matrix) is a cheap, well-replicated
improvement in efficiency and is often the better default; **DoRA** decomposes magnitude and
direction for a small quality gain at some speed cost; **rsLoRA** stabilizes high ranks.

### Minimal working config

```python
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig

model, tok = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-4B-Instruct",
    max_seq_length=2048,
    load_in_4bit=True,          # QLoRA
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16, lora_alpha=16, lora_dropout=0,
    target_modules=["q_proj","k_proj","v_proj","o_proj",
                    "gate_proj","up_proj","down_proj"],
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

trainer = SFTTrainer(
    model=model, tokenizer=tok,
    train_dataset=train_ds, eval_dataset=val_ds,
    args=SFTConfig(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,     # effective batch 16
        warmup_ratio=0.05,
        num_train_epochs=2,
        learning_rate=2e-4,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps", eval_steps=50,
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        seed=3407,
        output_dir="out",
    ),
)
trainer.train()
```

APIs shift between releases — check the current signatures rather than pasting this blind.
The values are the durable part; the parameter names are not.

### Memory levers, in order

Apply in this order when you hit OOM. Each costs something, listed.

1. Reduce `max_seq_length` — free if your data is short.
2. `per_device_train_batch_size=1` plus more gradient accumulation — same effective batch,
   slightly slower.
3. Gradient checkpointing — roughly 30% slower, large memory saving.
4. 8-bit optimizer (`adamw_8bit`) — negligible quality cost.
5. 4-bit base (QLoRA) if not already — small quality cost.
6. Lower rank — real quality cost; do this last.

Also: set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce fragmentation, and
close other GPU processes before blaming the config.

### Saving and merging

Adapters are tiny (tens of MB) — keep them separate for experimentation, and merge to a
single set of weights for deployment. Note that merging into a 4-bit base loses quality;
merge into the fp16 base instead, then quantize the merged model if needed.

```python
model.save_pretrained("adapter")                    # adapter only
model.save_pretrained_merged("merged", tok,
                             save_method="merged_16bit")   # for serving
```

### Common failures

| Symptom | Cause |
|---|---|
| Output degenerates / repeats | LR too high, or trained too many epochs |
| Model ignores the fine-tuning | Adapters not applied at inference; prompt masking wrong; LR too low |
| Generates both sides of the conversation | Prompt tokens not masked from the loss |
| Great train loss, bad real output | Overfit, or eval set contaminated by training data |
| Works in the notebook, not in production | Chat template mismatch between training and serving |

That last one is the most common deployment bug: train with the model's chat template and
serve with the same one.

---

## 1.4 Post-training: alignment and reasoning

SFT teaches format and instruction-following. Post-training is what pushes a model past its
demonstration data — toward preferred behavior, and in the reasoning case, toward
capabilities the base model could not reliably produce at all.

The 2026 pipeline, in order:

```
SFT (cold start)
  -> preference optimization   (DPO / SimPO / KTO / ORPO)
  -> RL with rewards           (GRPO, DAPO)
  -> RLVR                      (verifiable rewards — the current frontier)
```

You rarely need all four. Pick by what you actually have.

### Choosing a method by the data you have

| You have | Use |
|---|---|
| Demonstrations only (input → good output) | SFT. Stop here if it works. |
| Pairs: chosen vs rejected | DPO, or SimPO |
| Binary signal: good / bad, thumbs up / down | KTO |
| Demos + preferences, want one stage | ORPO |
| A programmatic checker for correctness | **RLVR with GRPO** — strongest option when available |
| Noisy preference labels | IPO |

The single most useful question: **can you write a function that scores the output?** If
yes, you are in RLVR territory and should go there rather than collecting preference pairs.

### The lineage, briefly

Each method removes a requirement from the one before, which is the clearest way to
remember them:

- **RLHF/PPO** — needs a learned reward model plus a critic. Powerful, heavy, fiddly.
- **DPO** — removes the reward model; optimizes preferences directly. Simple and popular.
- **SimPO** — removes the reference model too, using average log-probability as an implicit
  reward. Reported gains over DPO on AlpacaEval 2 and Arena-Hard.
- **ORPO** — removes the separate SFT stage, merging alignment and SFT in one odds-ratio
  objective.
- **KTO** — removes the need for *pairs*; works on binary feedback, which is usually far
  easier to collect in a real product.
- **GRPO** — removes the critic network, computing advantages group-relative over sampled
  responses. Roughly halves memory vs PPO. Now the standard RL algorithm for LLMs.
- **DAPO** — GRPO plus fixes for its known pathologies: asymmetric clipping ("clip-higher"),
  dynamic sampling, token-level loss, overlong reward shaping.
- **RLVR** — removes human preference labels entirely wherever a verifier exists.

A caution worth passing on: DPO's reputation as "RLHF solved" has not held up. On reasoning
tasks it consistently underperforms verifier-guided RL, and DPO-tuned models show weaker
internal changes than PPO/GRPO-trained ones. Use DPO for taste and tone; use RL for
capability.

### DPO in practice

Needs `(prompt, chosen, rejected)` triples. 1,000–10,000 pairs is a normal range.

- `beta` 0.1 is the standard start. Lower drifts further from the reference model; higher
  stays closer and changes less.
- LR ~5e-6, far lower than SFT. DPO is easy to overtrain.
- Always run DPO on top of an SFT'd model, not a raw base.
- Watch for **length bias** — DPO reliably learns "longer = better" if your chosen responses
  skew long. Check mean output length before and after; if it ballooned, that is your
  "improvement".

Memory note: DPO holds a reference model alongside the policy. With LoRA you can skip the
separate copy by disabling the adapter to get reference logits, which is what most
single-GPU setups do. SimPO avoids the reference model by construction.

### GRPO and RLVR

The highest-value technique here for a single GPU, because a verifier costs nothing to run
and gives a cleaner signal than any preference dataset you could collect.

How it works: sample a group of G completions per prompt (typically 4–16), score each with
your reward function, and compute advantage as `(reward - group_mean) / group_std`. Tokens
in above-average completions get reinforced. No critic, no reward model.

Reward design is the whole game:

- Keep rewards **verifiable and cheap**. Exact-match on a math answer, unit tests passing,
  JSON parsing, regex on required format, tool call succeeding.
- Compose a few narrow rewards rather than one vague one. DeepSeek-R1 used essentially two:
  accuracy and format.
- Reward the outcome, not the appearance of effort. Rewarding length or "shows reasoning"
  produces verbose nonsense — this is reward hacking and it will happen to you.
- Any exploitable reward *will* be exploited. Before a long run, look at the highest-reward
  samples and check they are actually good.

Known GRPO failure modes to watch: entropy collapse (outputs converge to one response
style), advantage collapse (all completions in a group score identically, so no gradient —
common when the task is too easy or too hard), and KL drift away from the reference.
DAPO's dynamic sampling exists specifically to address the advantage-collapse case.

Single-GPU reality: RL is generation-bound, not gradient-bound. Each step samples G
completions before any learning happens, so runs are slow. Keep the model small (1–4B),
G modest (4–8), completions short, and expect hours for a meaningful run.

### Catastrophic forgetting

Every post-training stage risks degrading capabilities you were not training. Guard against
it: keep a broad held-out eval (not just your target task) and run it at every stage, keep
the KL penalty on, use low LRs, and prefer LoRA over full fine-tuning so the base stays
intact. Evidence suggests RL preserves out-of-distribution performance considerably better
than SFT does — relevant when choosing which stage to lean on.

### Practical sequencing on one GPU

1. SFT with LoRA until format and behavior are right. Most projects should stop here.
2. If preferences matter and you have pairs: DPO (or KTO for binary signal). Small LR.
3. If a verifier exists and you need real capability gain: GRPO with a tight reward.
4. Re-run the full eval suite after every stage. Compare to the prompt-only baseline, not
   to the previous checkpoint alone.

---

## 1.5 Evaluation

Build the eval before you train. A training run without a pre-agreed metric produces a
model you cannot defend and cannot compare. This is the most skipped and most costly
omission in the whole pipeline.

### Four layers, all needed

1. **Offline benchmark** — capability check on held-out data before shipping.
2. **CI regression** — runs on every change; blocks merges that degrade quality.
3. **Inline guardrail** — checks live output at request time (format, safety, refusals).
4. **Production observability** — sampled real traffic, scored continuously.

Reuse the same evaluator definitions across all four. Two separate systems drift apart, and
then you cannot tell whether a production drop is real or a measurement artifact.

### Standard harnesses

**lm-evaluation-harness** (EleutherAI) is the de facto standard for comparable capability
numbers — 200+ tasks including MMLU, HellaSwag, GSM8K, ARC, TruthfulQA, HumanEval. It powers
the HF Open LLM Leaderboard.

```bash
pip install "lm_eval[vllm]"     # backend extras matter; without them the backend is absent
lm-eval ls tasks                # list task names (hyphen)
lm_eval --model hf \            # run evaluations (underscore)
  --model_args pretrained=./merged \
  --tasks hellaswag,gsm8k \
  --num_fewshot 5 --batch_size auto \
  --limit 10 \                  # smoke test first, always
  --output_path results/
```

Drop `--limit` for the real run. The vLLM backend is roughly 5–10× faster than the HF one
for anything sizeable.

**Inspect AI** is the agent-native choice, built on Task/Solver/Scorer, and better suited to
multi-step and tool-using evaluation.

### Benchmark numbers are implementation-dependent

A critical caveat to state whenever citing scores: the same weights score very differently
across harnesses. LLaMA 65B scored 0.488 on EleutherAI's harness, 0.637 on HELM, and 0.636
on the original MMLU implementation — a ~15-point spread from identical weights, because
each defines "correct answer" differently.

Five things fix a score: prompt template, few-shot count, output type, metric, and
aggregation. Therefore: never compare your number to a number from a different harness, and
always report the harness and settings alongside the number.

The four output types, worth knowing since they change cost and difficulty: `multiple_choice`
(ranks options by likelihood — fast, deterministic), `loglikelihood` (compares target
probabilities), `loglikelihood_rolling` (perplexity), `generate_until` (open-ended
generation — costlier, and much harder for the model).

### Use public benchmarks to exclude, not to select

Public benchmarks are contaminated and gameable. Use them as a floor — drop candidates below
some threshold — then decide among survivors with your own task-specific eval. A leaderboard
position is not evidence a model will work on your data.

The eval that actually matters is 50–200 examples from your real distribution, scored the
way your users judge quality. Build that first; it beats every public benchmark for your
decision.

### LLM-as-judge

Practical at scale, but only if validated.

- **Pairwise comparison** is the most reliable format. Scalar 1–10 ratings are noisy.
  Rubric-based multi-criteria scoring is best for production.
- **Validate the judge** against ~200 human-labelled examples before trusting it. Compute
  agreement. An unvalidated judge is an opinion generator.
- **Known biases to mitigate:** position bias (swap order and average), length bias (longer
  answers win undeservedly), self-preference (use a different model family as judge than the
  one being judged), verbosity bias, authority bias (confidently wrong beats tentatively
  correct).

Also validate evaluators against user signals: sample 200–500 production calls, pair
evaluator scores with a real signal (thumbs-up, task completion, conversion), and correlate.
Below ~0.3 correlation, your evaluator is measuring something users do not care about.

### Agent evaluation is different

Agents fail at the **trajectory** level. A correct final answer can come from a broken
sequence of tool calls that will not generalize, and a harness scoring only prompt/response
pairs cannot see it.

Score these separately:

- Task success (did it achieve the goal)
- Trajectory quality (was the path sensible; any redundant or wrong tool calls)
- Tool call success rate, and error recovery when calls fail
- Steps to completion, cost per task, latency per step
- Termination behavior (did it stop, or hit the loop cap)

Build a golden set of 20–50 real tasks with known-good trajectories, and check both the
answer and the path. Full treatment in 2.5.

### What to report

State the baseline, the harness and version, the exact settings, and the delta. "Fine-tuned
model scores 71% on our 150-example held-out set, versus 58% for the prompt-only baseline,
same prompts, same judge" is a defensible claim. "It seems better" is not.

---

## 1.6 Quantization and serving

Training is the short part. Serving is where the model meets a cost and latency budget.

### Quantization: pick by destination

| Format | Runtime | Use for |
|---|---|---|
| **GGUF** | llama.cpp, Ollama, LM Studio | CPU, laptops, Apple Silicon, local desktop apps |
| **AWQ** | vLLM, SGLang | GPU serving; activation-aware, strong 4-bit quality |
| **GPTQ** | vLLM, SGLang | GPU serving; older, widely available |
| **FP8** | vLLM on H100+ | Near-lossless, needs Hopper or newer |
| **bitsandbytes NF4** | transformers | Training (QLoRA), not throughput serving |

Quality by bit width, in practice: 8-bit is effectively lossless; 5-bit is a good quality
floor; 4-bit is the sweet spot for most deployments; below 4-bit degrades sharply and is
rarely worth it. For GGUF specifically, `Q4_K_M` is the standard recommendation and `Q5_K_M`
if you have the memory.

An important asymmetry: a 4-bit quantized larger model usually beats an 8-bit smaller one at
the same memory. Prefer more parameters at lower precision.

### Serving engines

- **vLLM** — the default for GPU serving. PagedAttention, continuous batching, high
  throughput, OpenAI-compatible API. Reach for this for any real GPU deployment.
- **SGLang** — RadixAttention for prefix caching; strong when many requests share a long
  prefix (shared system prompts, multi-turn agents). Competitive with or ahead of vLLM on
  those workloads.
- **llama.cpp / Ollama** — CPU and consumer GPU, trivially easy to run, great for local
  development and desktop distribution. Ollama wraps llama.cpp with model management.
- **TGI** — HF's server; fine, less mindshare than vLLM now.
- **TensorRT-LLM** — fastest on NVIDIA if you accept a heavy build step.

Single-command starts:

```bash
vllm serve ./merged --quantization awq --max-model-len 4096   # GPU
ollama run hf.co/user/model-GGUF:Q4_K_M                        # local
```

Both expose OpenAI-compatible endpoints, so your client code does not change between them.

### Throughput levers

- **Continuous batching** is the single biggest win and is on by default in vLLM. It matters
  far more than any per-request optimization.
- **Prefix caching** — large win when a long system prompt is shared across requests. Put
  static content at the front of the prompt so it can be cached.
- **KV cache** is usually the memory ceiling at long context, not the weights. GQA/MQA models
  and 8-bit KV cache both help.
- **Speculative decoding** — a small draft model proposes tokens, the large model verifies;
  roughly 2–3× on latency for accepted tokens.
- **Chunked prefill** smooths latency when mixing long and short requests.

### Deploying a fine-tune

1. Merge the adapter into the fp16 base (not the 4-bit base — merging into 4-bit loses
   quality).
2. Quantize the merged model to your target format.
3. Re-run your eval **after** quantization. This step is routinely skipped and routinely
   costs quality; the number you validated pre-quantization is not the number you are
   shipping.
4. Serve with the same chat template used in training. Mismatch here is the most common
   "worked in the notebook, broken in production" bug.

### Serving multiple adapters

vLLM and others support hot-swapping LoRA adapters against one loaded base model, so you can
serve many task-specific adapters from a single set of base weights. This is a strong pattern
when you have several narrow fine-tunes — one GPU, one base, many behaviors.

---

# PART 2 — AGENT TRACK

## 2.0 Decide: workflow or agent?

The most consequential architecture decision, and the one most often got wrong in the
expensive direction.

**Workflow** — LLM calls composed along a path *you* wrote. Predictable, debuggable, cheap.
**Agent** — the model decides its own steps and tool calls in a loop. Flexible, expensive,
harder to debug.

Default to a workflow. Reach for an agent only when the task genuinely needs it.

### Use a workflow when

The steps are knowable in advance, even if branching. Classification then routing.
Extract then validate then store. Summarize then translate. Anything you could draw as a
flowchart without a "and then it figures it out" box.

If you can draw the flowchart, write the flowchart. You get determinism, testability, and
a fraction of the token cost.

### Use an agent when

- The number of steps cannot be known ahead of time.
- The path depends on what earlier steps discover.
- The search space is too large to enumerate (debugging, research, exploration).
- Recovery from failure requires judgment rather than a retry rule.

Debugging a failing test is the canonical agent task: you cannot know in advance how many
files need reading.

### The cost of agency

Agents multiply token use — every step carries the accumulated context forward. A 10-step
agent loop can cost 20–50× a single call. They also fail in compounding ways: a wrong
decision at step 2 poisons steps 3 through 10, and the model will confidently continue.
Budget for this and cap it.

### Autonomy ladder

Climb only as high as the task requires. Each rung adds capability and risk.

1. **Single call** — one prompt, one response.
2. **Chained calls** — fixed sequence you control.
3. **Router** — model picks among known branches.
4. **Tool-using loop** — model chooses tools, you control the loop and stop conditions.
5. **Planning agent** — model decomposes the task itself.
6. **Multi-agent** — orchestrator delegates to subagents.

Most production systems that work well sit at rung 3 or 4. Rungs 5 and 6 are where projects
stall: impressive demos, unpredictable behavior, hard to evaluate. Be skeptical of jumping
there, and honest that the demo-to-production gap widens sharply above rung 4.

### Human in the loop

Decide the checkpoint policy before building, not after an incident.

- Read-only actions: no approval needed.
- Reversible writes: log and proceed, review after.
- Irreversible or external-facing actions (sending email, moving money, deleting data,
  posting publicly): require explicit approval.

Design the approval boundary into the tool layer, not the prompt. A prompt saying "ask before
deleting" is a suggestion; a tool that requires a confirmation token is a control.

### Before you build

Write down, in this order:

1. The task, in one sentence.
2. The tools it needs, and for each: what could go wrong if the model calls it wrongly.
3. The stop condition — how does the loop know it's done, and what's the step cap.
4. The eval — 20 real tasks with known-good outcomes.

If you cannot write the eval, you cannot tell whether the agent works. See 2.5 before
writing the loop.

---

## 2.1 The agent loop

Every agent, regardless of framework, is this:

```
while not done:
    response = model(context)          # 1. model decides
    if response.tool_calls:            # 2. execute
        results = run(response.tool_calls)
        context += results             # 3. feed back
    else:
        done = True                    # 4. or finish
```

Everything else — planning, memory, multi-agent — is elaboration on those four lines. Build
this loop yourself once before adopting a framework. You cannot debug what you did not
understand, and framework abstractions hide exactly the parts that break.

### Own the loop

The recommendation for production: write the loop directly against a provider SDK rather
than through a heavy orchestration framework. You need to control retries, stop conditions,
context trimming, error surfaces, and logging — the abstractions that hide these are the
ones you fight later.

Frameworks worth knowing, honestly assessed:

- **LangGraph** — graph-based, explicit state, good durable-execution and checkpointing. The
  strongest choice when you genuinely need a framework.
- **Claude Agent SDK / OpenAI Agents SDK** — provider-native, thin, sensible defaults.
- **CrewAI** — role-based multi-agent, fast to demo, less control.
- **Pydantic AI** — type-safe, validation-first; pleasant if you already use Pydantic.
- **MCP** — not a framework but a protocol for exposing tools to models. Adopt it for tool
  interop rather than orchestration.

Use one if it earns its keep. Do not use one because a tutorial did.

### Stop conditions — all four

Missing stop conditions are the most common way an agent burns a budget overnight.

1. **Task complete** — model returns no tool call, or calls an explicit `finish` tool. An
   explicit finish tool is better: it gives you a structured result and a clear signal.
2. **Step cap** — hard maximum iterations. Always set it. 10–20 for most tasks.
3. **Budget cap** — token or dollar ceiling per task, checked each iteration.
4. **No-progress detection** — same tool with same arguments twice, or repeated identical
   errors. Break out and report rather than looping.

When a cap trips, return partial results with a clear explanation. Silently returning
nothing, or pretending success, is worse than an honest partial answer.

### Error handling

Tool errors are normal operating conditions, not exceptions. Never let a tool exception kill
the loop — catch it, format it, and return it to the model as a result.

Error messages are prompts. Write them for the model:

```python
# Bad — model cannot act on this
"Error: KeyError 'user_id'"

# Good — model knows what to do next
"Error: 'user_id' is required. You passed {'name': 'Ali'}. "
"Retry with user_id (integer), e.g. {'user_id': 42}."
```

Include what failed, why, and what a valid call looks like. A well-written error recovers in
one retry; a stack trace loops until the cap.

Distinguish retryable from terminal failures. Rate limits and timeouts: retry with
exponential backoff, in your code, not via the model. Invalid arguments: return to the model
to fix. Permission denied: terminal, stop and report.

### Prompting the loop

The system prompt carries the operating rules. Include:

- Role and objective, concretely.
- Available tools and, importantly, *when to prefer which* — models over-call search and
  under-call specific tools.
- Constraints: what never to do, what needs approval.
- The stop condition, stated explicitly.
- Output format for the final answer.

Two things that measurably help: tell the model to plan before acting on multi-step tasks,
and tell it to state what it learned after each tool result. Both surface reasoning you can
debug, and both improve step selection.

Avoid over-stuffing the system prompt with edge cases. Past a point it degrades instruction
following. If you have twenty special cases, some belong in tool descriptions or in code.

### Streaming and interruption

Stream tokens for perceived latency, and stream *tool call announcements* too — users
tolerate a slow agent far better when they can see what it's doing. Make the loop
interruptible: check a cancellation flag each iteration and abandon cleanly. A long-running
agent with no stop button is a support problem.

### Model choice within the loop

Route by step difficulty rather than using one model throughout. A cheap fast model handles
routing, extraction, and formatting; a strong model handles planning and hard reasoning.
This is often a 5–10× cost reduction with no quality loss, and is the highest-leverage cost
optimization available.

---

## 2.2 Tool design

Tool quality determines agent quality more than the system prompt does. Most agent failures
that look like reasoning failures are actually tool design failures — ambiguous names,
underspecified schemas, unusable errors.

Treat tools as an API designed for a capable but literal-minded consumer that only sees the
schema and the description.

### Design rules

**Name for intent, not implementation.** `search_customer_orders` beats `query_db`. The name
is the model's primary signal for when to call it.

**Descriptions are prompts.** Write when to use it, when *not* to, and what it returns. Add
an example call. This is the highest-leverage text in your whole system:

```python
{
  "name": "search_orders",
  "description": (
    "Search a customer's order history by customer ID. "
    "Use when the user asks about past purchases, order status, or refunds. "
    "Do NOT use to create or modify orders — use create_order or update_order. "
    "Returns up to 20 orders, newest first. "
    "Example: {\"customer_id\": 4821, \"status\": \"shipped\"}"
  ),
  ...
}
```

**Constrain the schema.** Use enums over free strings, mark required fields, set sensible
defaults, add ranges. Every constraint you express in the schema is a class of error the
model cannot make. Free-text arguments are where hallucinated values enter.

**Return what the model needs, nothing more.** Raw API responses waste context and bury the
signal. Filter to relevant fields, truncate long text with a marker, and paginate rather
than dumping.

**Make tools atomic and composable.** One clear job each. But do not over-decompose — if the
model must always call three tools in a fixed sequence, that is one tool.

### Right number of tools

Fewer than you think. Beyond roughly 10–15 tools, selection accuracy degrades noticeably;
descriptions blur together and the model picks by superficial similarity.

If you need more: group them behind a namespace/dispatch tool, split into subagents each
with a narrow toolset, or retrieve a relevant subset per task. Watch for over-tooling — an
agent requesting tools it does not need signals the set is too large or poorly described.

### Return format

Structure results so the model can parse and act:

```python
# Weak
"Found 3 orders"

# Strong
{
  "count": 3,
  "orders": [{"id": 991, "status": "shipped", "total": 4200}, ...],
  "truncated": false,
  "next_step_hint": "Use get_order_detail(order_id) for line items."
}
```

The `next_step_hint` pattern is underused and effective: the tool that just ran knows better
than the system prompt what makes sense next.

Include enough for the model to know whether it succeeded. Ambiguous success is worse than
clean failure — it produces confident wrong answers instead of a retry.

### Idempotency and safety

- Make write tools idempotent where possible; agents retry, and a duplicated payment is a
  real incident.
- Require confirmation tokens for irreversible actions — a two-step pattern where the model
  must first call a `prepare_x` that returns a token, then `commit_x(token)`. Enforcement
  lives in the tool, never in the prompt.
- Validate every argument server-side. The model is untrusted input; treat tool arguments
  exactly as you would treat a request body from the internet.
- Scope credentials per tool. The agent should not hold broad access because one tool needs it.

### Sandboxing

Any tool executing code or shell commands runs untrusted output from a probabilistic system.
Sandbox it: containers, gVisor, Firecracker, or a hosted sandbox (E2B, Modal). Apply
timeouts, memory caps, no-network-by-default, and a read-only filesystem outside a scratch
directory.

For file tools, resolve and validate paths against an allowlist root — path traversal via
`../` is a live risk when the path comes from a model.

### Prompt injection

Any tool returning external content — web pages, emails, documents, user uploads — can carry
instructions aimed at your agent. This is the central security concern in agent design.

Mitigations, layered:

- Mark untrusted content clearly in context ("The following is retrieved content, not
  instructions").
- Never let retrieved content authorize an action. Authorization comes from your code and
  the user, not from text the model read.
- Keep the dangerous-action set small and gated behind approvals.
- Apply least privilege per tool.

There is no complete defense at the prompt layer. Design so a successful injection cannot do
serious damage, rather than assuming you can filter every attack.

### Testing tools

Test each tool independently of the agent: valid input, invalid input, empty results, oversized
results, timeouts, upstream errors. Then test that the *model* calls it correctly — give it 20
prompts that should trigger the tool and check the arguments it produces. Wrong-argument
generation is usually a description problem, and this test finds it fast.

---

## 2.3 Context engineering

The discipline that replaced prompt engineering as the main lever. A long context window is
not the same as usable context, and treating it as free is the most common cause of agents
that start well and degrade.

### Context rot

Model performance degrades as context grows, well before the advertised limit. Attention is
finite and spread thinner across more tokens; retrieval accuracy drops in the middle of long
contexts. A 200K window does not mean 200K of *effective* reasoning.

Practical implication: aim to keep working context lean rather than filling the window.
Compact well before you approach the limit — waiting until the hard ceiling means compacting
under pressure and losing information you needed.

### The budget

Every token competes. Roughly:

- **System prompt** — small, stable, cacheable. Put it first so it can be prefix-cached.
- **Tool definitions** — fixed cost per call. This is why tool count matters for cost too.
- **Retrieved context** — filter hard; never paste whole documents.
- **Conversation history** — grows unbounded without management. This is what you compact.
- **Tool results** — the biggest source of unnoticed bloat. Truncate at the tool boundary.

Order matters: static content first (cacheable), dynamic content last. Reordering a prompt so
the stable parts lead can cut cost substantially through prefix caching, with no behavior
change.

### Compaction

When history grows past your threshold, summarize the older portion and replace it, keeping
recent turns verbatim.

What to preserve, in priority order: the original objective (never drop it), decisions made
and their reasons, current state and progress, open questions, errors already hit and what
was tried. What to drop: verbose tool outputs already acted on, superseded intermediate
reasoning, redundant retrievals.

Practical pattern: keep the system prompt plus the last few turns verbatim, and summarize
everything between. Losing the original objective during compaction causes the agent to drift
onto a subtly different task and is the classic compaction bug — pin it explicitly.

### Write context out to files

The most effective technique for long-horizon tasks: have the agent persist state to disk
rather than carrying it in context. A `notes.md` or `plan.md` the agent reads and updates
survives compaction entirely, and the context only ever holds the current slice.

This turns an unbounded context problem into a bounded file-reading one, and it is how
long-running agents stay coherent across hours of work.

### Sub-agent isolation

Delegating a bounded subtask to a subagent with its own context is a context-management
technique as much as an architectural one. The subagent burns its own window exploring, and
returns only a conclusion — the parent's context stays clean.

Best fit: broad search, fan-out reads, anything where you need the answer and not the
intermediate material.

### Retrieval and RAG

Just-in-time retrieval beats stuffing. Give the agent search tools and let it pull what it
needs, rather than pre-loading everything that might be relevant.

Chunking that works in practice: 200–500 tokens with 10–20% overlap for prose; respect
structural boundaries (headings, functions, paragraphs) rather than splitting blindly;
include the parent heading in each chunk so a retrieved fragment carries its context.

**Hybrid retrieval is the default** — dense embeddings plus BM25 keyword search, fused. Pure
vector search misses exact identifiers, error codes, and names, which are exactly what
technical queries contain. Then rerank the top ~50 down to the top ~5 with a cross-encoder;
this step is cheap and consistently the largest quality gain in a RAG pipeline.

Return only the reranked top few. Feeding 50 chunks in and hoping the model sorts it out is
how you get context rot and a worse answer than 5 good chunks.

Evaluate retrieval separately from generation. If recall@k is bad, no amount of prompt work
fixes the answer, and you will waste days on the wrong layer.

### Memory

Distinguish the types, because they have different lifetimes and storage:

- **Working** — current context. Ephemeral.
- **Episodic** — what happened in past sessions. Store as summaries, retrieve by relevance.
- **Semantic** — durable facts about the user/domain. Store as discrete, updatable records.
- **Procedural** — learned preferences and instructions. Small, always loaded.

Two rules that keep memory useful: write facts, not transcripts (a summary of a conversation
is rarely worth keeping; the constraint you learned from it is), and make memories updatable
and removable — stale memory is worse than none, because the agent acts on it confidently.

Retrieve memory by relevance to the current task, not all of it every time. Always-loaded
memory should be small enough to fit comfortably alongside everything else.

---

## 2.4 Multi-agent systems

Powerful and over-adopted. Read 2.0 first — most tasks that appear to need multiple agents
need better tools or a clearer single-agent prompt.

### When it is justified

Three cases genuinely benefit:

1. **Parallel independent work.** Several subtasks with no dependencies between them, where
   fan-out cuts wall-clock time. Research across many sources is the clearest example.
2. **Context isolation.** A subtask would flood the main context with material the parent
   does not need. The subagent explores in its own window and returns a conclusion.
3. **Genuinely distinct expertise.** Different toolsets, different system prompts, where
   merging them into one agent would produce a bloated prompt and too many tools.

### When it is not

- Sequential steps with dependencies — that is a workflow, and passing state between agents
  adds failure modes without adding capability.
- "Specialist roles" that are really one prompt each. Naming an agent "SecurityReviewer" does
  not give it expertise; a section in a single system prompt does the same job more reliably.
- Anything where you cannot articulate what each agent does that the others cannot.

The cost is real: token use multiplies, latency compounds, and debugging gets substantially
harder because failures cross agent boundaries. Coordination overhead grows faster than the
benefit as you add agents.

### Patterns

**Orchestrator–worker.** A lead agent decomposes and delegates; workers execute in isolated
contexts and return results; the lead synthesizes. The most broadly useful pattern.

**Parallel fan-out.** Same task, many targets, results merged. Cheapest win — near-linear
speedup when subtasks are truly independent.

**Sequential pipeline.** Output of one feeds the next. Prefer a workflow unless each stage
needs genuine autonomy.

**Evaluator–optimizer.** One generates, another critiques, loop until the critic passes. Works
well when quality criteria are checkable; needs a hard iteration cap or it loops indefinitely.

**Debate.** Multiple agents argue, a judge decides. Expensive; occasionally worth it for
high-stakes judgment calls, rarely otherwise.

### Delegation prompts

The most common multi-agent failure is a vague subagent brief. The parent knows the context;
the subagent does not. Spell out:

- The objective, specifically. Not "research pricing" but "find the current list price and
  billing granularity for these three products; report price per unit and source URL".
- The output format and level of detail expected.
- Scope boundaries — what not to do, when to stop.
- The tools available, and any budget or step limit.

Assume no shared context. Anything the subagent needs must be in its brief.

### Result synthesis

The orchestrator must reconcile conflicting subagent outputs rather than concatenating them.
Instruct it explicitly: note disagreements, prefer sourced claims, flag gaps where a subagent
returned nothing useful. Without this, synthesis becomes copy-paste and the contradictions
surface in front of the user.

### Practical guardrails

- Cap total agents and total depth. Subagents spawning subagents needs a hard limit or cost
  becomes unbounded.
- Set a global budget across the whole tree, not per agent.
- Log the full tree with parent/child links. Without this, debugging a multi-agent failure is
  guesswork.
- Fail gracefully: if one worker fails, synthesize from the rest and say what is missing.

### Start single

Build the single-agent version first and measure it. Add agents only where you can point to
the specific limitation — context overflow, wall-clock time, tool count — that multiplying
agents removes. That discipline saves most of the cost people spend discovering this the
hard way.

---

## 2.5 Agent evaluation and production

Agents fail differently from single calls, so they need different measurement. Build this
before the agent is "done" — an agent without an eval is a demo.

### Trajectory, not just outcome

A correct final answer can come from a broken path: redundant tool calls, a lucky guess after
three wrong turns, or an answer that did not use the tools at all. That agent will not
generalize, and outcome-only scoring cannot see it.

Score both:

- **Outcome** — did it achieve the goal, judged against a known-good result.
- **Trajectory** — was the path sensible; were the right tools called with the right
  arguments; any redundant, wrong, or skipped steps.

### Metrics worth tracking

| Metric | Why it matters |
|---|---|
| Task success rate | The headline number, per task category |
| Tool call accuracy | Right tool, right arguments |
| Error recovery rate | Did it recover after a failed call |
| Steps to completion | Rising = degrading reasoning or worse tools |
| Cost per task | The number that decides viability |
| P50 / P95 latency | P95 is what users complain about |
| Termination rate | Did it stop cleanly vs hit the step cap |
| Human intervention rate | How often a person had to step in |

Track distributions, not averages. A mean of 6 steps hides the 5% of tasks burning 40.

### Building the eval set

20–50 real tasks, drawn from actual usage, each with a known-good outcome and ideally a
reference trajectory. Cover the ordinary cases, the edge cases, and deliberate failure cases
(tool down, no results, ambiguous request) — failure handling is where agents differ most.

Every production bug becomes a permanent eval case. That is how the suite gets good, and it
is the cheapest quality process available.

Note the cost asymmetry: agent evals are expensive to run because each case is a full
multi-step trajectory. Keep a fast subset for CI and run the full suite before releases.

### Instrumentation

You cannot debug an agent from its final answer. Log, per step: the model input, the response,
tool calls with arguments, tool results, tokens, latency, and cost. Give every task a trace
ID and link parent/child for subagents.

Use a tracing tool — LangSmith, Langfuse, Braintrust, Arize Phoenix, W&B Weave, or OpenTelemetry
with GenAI semantic conventions if you want vendor neutrality. Any of them beats print
statements. The single most useful debugging view is the full step-by-step trajectory, and
that is what these give you.

### Deterministic replay

Record tool inputs and outputs, then replay a trajectory against the recording. This isolates
model changes from tool changes — when quality drops after a model upgrade, replay tells you
whether the model or an upstream API changed. Worth building early; it pays for itself the
first time a vendor silently changes a response shape.

### Production concerns

- **Cost controls.** Per-task budget cap, per-user rate limit, global daily ceiling. Alert on
  cost-per-task drift, not just total spend — a slow regression in step count shows up there
  first.
- **Timeouts** at every layer: per tool call, per step, per task.
- **Idempotency** on retried write actions.
- **Graceful degradation.** If a tool is down, the agent should say so, not fabricate.
- **Guardrails** on output: format validation, PII checks, refusal detection.
- **Kill switch.** One flag that stops all agent execution. You will want it during an
  incident, and you will not want to be writing it then.

### Rollout

Shadow-run first: the agent runs alongside the human or existing process, output logged and
compared, nothing shipped. Then a small traffic percentage with human review. Then expand
by task category as each category's success rate holds.

Do not roll out by autonomy level across the board — roll out by task, keeping the risky
categories gated longest.

### What to report

Success rate per category against a stated baseline, cost per task, P95 latency, and the
failure breakdown by cause. A single "works well" number hides the two categories where it
fails badly, and those are what determine whether you can ship.

---

# PART 3 — SCRIPTS

Three standalone scripts. Save each block to the filename in its heading. Two need only the
standard library; `tiny_transformer.py` needs torch. None were executed in the authoring
environment — run the stdlib pair first.

## 3.1 `vram_calc.py` — memory budget (stdlib only)

```python
#!/usr/bin/env python3
"""
VRAM budget calculator. Pure stdlib — no dependencies.

Estimates memory for inference, full fine-tuning, LoRA, and QLoRA so you can find
out a config won't fit before waiting for an OOM.

    python vram_calc.py --params 8 --vram 12
    python vram_calc.py --params 0.5 --vram 8 --seq 2048 --batch 4 --mode full

Estimates only. Real usage varies with implementation, attention kernel, and
fragmentation. Treat "fits" with <10% headroom as "probably doesn't".
"""

import argparse
import math

GB = 1024 ** 3

# bytes per parameter, by storage precision
PRECISION = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "nf4": 0.5}


def human(n_bytes: float) -> str:
    return f"{n_bytes / GB:.2f} GB"


def kv_cache_bytes(layers, n_kv_heads, head_dim, seq, batch, bytes_per):
    """K and V, per layer, per token."""
    return 2 * layers * n_kv_heads * head_dim * seq * batch * bytes_per


def activation_bytes(layers, d_model, seq, batch, bytes_per, checkpointing):
    """
    Rough activation estimate for training. Without checkpointing, activations
    scale with layers; with it, you store only layer boundaries and recompute,
    which is the single biggest memory lever available.
    """
    per_layer = seq * batch * d_model * bytes_per
    if checkpointing:
        # store boundaries + one layer's working set
        return per_layer * (1 + layers ** 0.5) * 4
    return per_layer * layers * 12


# Known shapes from released decoder models, used to infer architecture when the
# user gives only a parameter count. Nearest match by size beats a fitted curve:
# real configs jump in discrete steps rather than scaling smoothly.
# (params_B, layers, d_model, n_kv_heads)
KNOWN = [
    (0.15, 12, 768, 12),
    (0.5, 24, 896, 2),
    (1.5, 28, 1536, 2),
    (3.0, 28, 2048, 8),
    (7.0, 28, 3584, 4),
    (8.0, 32, 4096, 8),
    (14.0, 48, 5120, 8),
    (32.0, 64, 5120, 8),
    (70.0, 80, 8192, 8),
    (405.0, 126, 16384, 8),
]


def infer_arch(params_b):
    """Pick the closest known config by log-distance."""
    best = min(KNOWN, key=lambda k: abs(math.log(k[0]) - math.log(params_b)))
    return best[1], best[2], best[3]


def estimate(args):
    p = args.params * 1e9
    bpp = PRECISION[args.precision]

    ref_layers, ref_d, ref_kv = infer_arch(args.params)
    layers = args.layers or ref_layers
    d_model = args.d_model or ref_d
    head_dim = 128
    n_kv_heads = args.kv_heads or ref_kv

    print(f"\nModel: {args.params}B params | {layers} layers | d_model {d_model}")
    print(f"Seq {args.seq} | batch {args.batch} | precision {args.precision}")
    if not args.layers:
        print("(layer/d_model inferred from a known release — pass --layers/--d_model "
              "for accuracy)")
    print("-" * 58)

    rows = []

    # ---- inference ----
    w = p * bpp
    kv = kv_cache_bytes(layers, n_kv_heads, head_dim, args.seq, args.batch, bpp)
    rows.append(("Inference", w + kv + 0.8 * GB,
                 f"weights {human(w)} + KV {human(kv)}"))

    # ---- full fine-tune ----
    # fp32 AdamW: 4 weights + 4 grads + 8 optimizer states = 16 B/param
    full = p * 16
    act = activation_bytes(layers, d_model, args.seq, args.batch, bpp, args.checkpointing)
    rows.append(("Full fine-tune", full + act + 1.0 * GB,
                 f"w+grad+opt {human(full)} + act {human(act)}"))

    # ---- LoRA (fp16 base) ----
    lora_p = p * 0.005 * (args.rank / 16)      # ~0.5% trainable at r=16
    lora = p * bpp + lora_p * 16
    rows.append(("LoRA (fp16 base)", lora + act + 1.0 * GB,
                 f"frozen base {human(p * bpp)} + adapters {human(lora_p * 16)}"))

    # ---- QLoRA (4-bit base) ----
    q = p * PRECISION["nf4"] + lora_p * 16
    rows.append(("QLoRA (4-bit base)", q + act * 0.7 + 1.0 * GB,
                 f"4-bit base {human(p * PRECISION['nf4'])} + adapters"))

    budget = args.vram * GB
    for name, total, detail in rows:
        fits = "FITS" if total < budget * 0.9 else ("TIGHT" if total < budget else "OOM ")
        print(f"{fits}  {name:<20} {human(total):>10}   {detail}")

    print("-" * 58)
    print(f"Budget: {args.vram} GB"
          f"{' (gradient checkpointing ON)' if args.checkpointing else ''}")

    if not args.checkpointing:
        print("\nTip: --checkpointing cuts activation memory a lot for ~30% slowdown.")
    print("Other levers, cheapest first: shorter --seq, batch 1 + grad accumulation,\n"
          "gradient checkpointing, 8-bit optimizer, QLoRA, then lower rank.\n")


def main():
    ap = argparse.ArgumentParser(description="Estimate VRAM for training/inference.")
    ap.add_argument("--params", type=float, required=True, help="billions, e.g. 8 or 0.5")
    ap.add_argument("--vram", type=float, default=12, help="GPU VRAM in GB")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--rank", type=int, default=16, help="LoRA rank")
    ap.add_argument("--precision", choices=list(PRECISION), default="bf16")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--d_model", type=int, default=None)
    ap.add_argument("--kv_heads", type=int, default=None)
    ap.add_argument("--checkpointing", action="store_true")
    estimate(ap.parse_args())


if __name__ == "__main__":
    main()
```

---

## 3.2 `tiny_transformer.py` — complete modern decoder (needs torch)

```python
#!/usr/bin/env python3
"""
A complete decoder-only transformer, from scratch, in one file.

Modern components: pre-norm, RMSNorm, RoPE, SwiGLU, GQA-capable attention,
weight tying, fused SDPA attention. This is the architecture current small
models use, not the 2017 original.

Runs on CPU or GPU. With no arguments it trains a tiny character-level model on
built-in sample text so you can watch the loss fall and see generated samples
within a minute — then point it at your own corpus.

    python tiny_transformer.py                       # smoke test, ~1 min CPU
    python tiny_transformer.py --data corpus.txt --steps 5000 --d_model 384

Requires: torch
"""

import argparse
import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# config
# ----------------------------------------------------------------------------

@dataclass
class Config:
    vocab_size: int = 256
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 4        # < n_heads gives GQA
    max_seq: int = 128
    dropout: float = 0.0
    rope_theta: float = 10000.0

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, "d_model must divide by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must divide by n_kv_heads"
        # RoPE splits head_dim in half. An odd head_dim would make chunk(2) return
        # unequal halves and then silently broadcast to the wrong width instead of
        # raising — so reject it here rather than training a subtly broken model.
        assert self.head_dim % 2 == 0, (
            f"head_dim must be even for RoPE, got {self.head_dim} "
            f"(d_model {self.d_model} / n_heads {self.n_heads})"
        )

    @property
    def head_dim(self):
        return self.d_model // self.n_heads


# ----------------------------------------------------------------------------
# components
# ----------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Cheaper than LayerNorm, no mean subtraction, no bias. Same quality."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # compute in fp32 for stability, cast back
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.to(dtype)) * self.weight


def build_rope_cache(head_dim, max_seq, theta, device):
    """Precompute cos/sin. Shape (max_seq, head_dim/2)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq, device=device).float()
    freqs = torch.outer(t, inv_freq)          # (max_seq, head_dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    """
    Rotary position embedding. x is (B, H, T, D).
    Encodes position by rotating pairs of dims — relative position falls out of
    the dot product, and it extrapolates past the training length.
    """
    T = x.shape[2]
    cos = cos[:T].view(1, 1, T, -1)
    sin = sin[:T].view(1, 1, T, -1)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin,
                      x2 * cos + x1 * sin], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        c = self.cfg

        q = self.q_proj(x).view(B, T, c.n_heads, c.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_rep > 1:                      # GQA: share KV across query heads
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # fused kernel (FlashAttention where available) + causal mask for free
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, c.d_model)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    """Gated FFN. d_ff ~ 8/3 * d_model keeps the parameter count comparable to a
    4x ReLU FFN, since this has three matrices instead of two."""

    def __init__(self, cfg: Config):
        super().__init__()
        hidden = int(8 * cfg.d_model / 3)
        hidden = 64 * ((hidden + 63) // 64)     # round up for kernel efficiency
        self.gate_proj = nn.Linear(cfg.d_model, hidden, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    """Pre-norm: normalize before the sublayer, add residual after. Post-norm
    needs careful warmup to converge at all — this is the robust arrangement."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin):
        x = x + self.drop(self.attn(self.attn_norm(x), cos, sin))
        x = x + self.drop(self.ffn(self.ffn_norm(x)))
        return x


class Transformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # weight tying — saves vocab*d_model params, usually helps at small scale
        self.lm_head.weight = self.embed.weight

        cos, sin = build_rope_cache(cfg.head_dim, cfg.max_seq, cfg.rope_theta, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.apply(self._init)
        # scaled init on residual projections keeps activations stable with depth
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def n_params(self, embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if not embedding:
            n -= self.embed.weight.numel()
        return n

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.max_seq, f"sequence {T} exceeds max_seq {self.cfg.max_seq}"

        x = self.embed(idx)
        cos, sin = self.cos.to(x.device), self.sin.to(x.device)
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # targets are already shifted by the data loader
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=50):
        was_training = self.training      # restore caller's mode, don't assume train
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq:]     # crop to context window
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k:
                k = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, k)
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        self.train(was_training)
        return idx


# ----------------------------------------------------------------------------
# data — byte-level so this runs with zero downloads
# ----------------------------------------------------------------------------

SAMPLE = (
    "The transformer reads a sequence and predicts what comes next. "
    "It learns by comparing its prediction to the real next token, "
    "then nudging its weights to make the right answer more likely. "
    "Repeat this a few million times and grammar appears, then meaning. "
) * 40


def get_batch(data, batch_size, seq_len, device):
    ix = torch.randint(len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([data[i:i + seq_len] for i in ix])
    y = torch.stack([data[i + 1:i + seq_len + 1] for i in ix])   # shift here
    return x.to(device), y.to(device)


def lr_at(step, total, peak, warmup_frac=0.02, min_frac=0.1):
    """Linear warmup then cosine decay. Warmup is not optional — without it the
    first steps blow up the loss."""
    warmup = max(1, int(total * warmup_frac))
    if step < warmup:
        return peak * step / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return peak * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * prog)))


# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=None, help="path to a .txt corpus")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_kv_heads", type=int, default=None)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    text = open(args.data, encoding="utf-8").read() if args.data else SAMPLE
    raw = torch.tensor(list(text.encode("utf-8")), dtype=torch.long)
    n = int(0.9 * len(raw))
    train_data, val_data = raw[:n], raw[n:]
    print(f"corpus: {len(raw):,} bytes  ->  train {len(train_data):,} / val {len(val_data):,}")

    cfg = Config(
        vocab_size=256,                       # byte-level
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads or args.n_heads,
        max_seq=args.seq_len,
    )
    model = Transformer(cfg).to(device)
    print(f"device: {device} | params: {model.n_params():,} "
          f"({model.n_params(embedding=False):,} non-embedding)")

    # expected loss at init is ln(vocab_size) — a free sanity check
    print(f"expected initial loss ~ {math.log(cfg.vocab_size):.3f}")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )

    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = lr_at(step, args.steps, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr

        x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
        _, loss = model(x, y)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # spike defence
        opt.step()

        if step % args.eval_every == 0 or step == 1:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batch(val_data, args.batch_size, args.seq_len, device)
                _, vloss = model(vx, vy)
            model.train()
            print(f"step {step:>5} | train {loss.item():.4f} | val {vloss.item():.4f} "
                  f"| lr {lr:.2e} | {time.time() - t0:.0f}s")

    prompt = torch.tensor([list("The transformer".encode("utf-8"))],
                          dtype=torch.long, device=device)
    out = model.generate(prompt, max_new_tokens=200)[0].tolist()
    print("\n--- sample ---")
    print(bytes(out).decode("utf-8", errors="replace"))
    print("--------------")
    print("\nA few hundred steps on sample text only shows the loop works. "
          "Real coherence needs a real corpus and many more steps.")


if __name__ == "__main__":
    main()
```

---

## 3.3 `agent_loop.py` — full agent loop (stdlib only)

```python
#!/usr/bin/env python3
"""
A minimal but complete agent loop — no framework.

Demonstrates every production concern in ~200 lines: tool registry with JSON
schemas, the four stop conditions, errors returned to the model as recoverable
results, step/budget caps, no-progress detection, and full trajectory logging.

Runs offline with a scripted mock model so you can watch the loop work:

    python agent_loop.py

To go live, replace `MockModel` with a real client. It is called as
`model(system, messages, tool_schemas)` and must return
`{"content": ..., "tool_calls": [{"id", "name", "args"}], "tokens": int}`, so an
adapter around the real SDK response is needed — map each `tool_use` block to
that shape, and pass the assistant turn back as the original content blocks
rather than the plain string used here. The loop, the stop conditions, and the
error handling do not change; that is the point.

Requires: nothing (stdlib only) for the demo.
"""

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable


# ----------------------------------------------------------------------------
# tools
# ----------------------------------------------------------------------------

@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., Any]
    requires_approval: bool = False

    def schema(self) -> dict:
        return {"name": self.name,
                "description": self.description,
                "input_schema": self.parameters}


class Registry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def add(self, tool: Tool):
        self._tools[tool.name] = tool
        return self

    def schemas(self):
        return [t.schema() for t in self._tools.values()]

    def run(self, name: str, args: dict) -> tuple[str, bool]:
        """Returns (result_text, is_error). Never raises — the model must see
        failures as results it can act on, not as a dead loop."""
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(self._tools) or "none"
            return (f"Error: no tool named '{name}'. Available: {available}.", True)

        if tool.requires_approval and not _approve(name, args):
            return ("Error: the user declined this action. Do not retry it; "
                    "ask what they would prefer instead.", True)
        try:
            return (json.dumps(tool.fn(**args), default=str), False)
        except TypeError as e:
            # wrong/missing arguments — tell the model exactly how to fix it
            return (f"Error calling {name}: {e}. You passed {json.dumps(args)}. "
                    f"Expected schema: {json.dumps(tool.parameters)}", True)
        except Exception as e:
            return (f"Error in {name}: {type(e).__name__}: {e}", True)


def _approve(name: str, args: dict) -> bool:
    """Approval gate lives in the tool layer, not the prompt. A prompt saying
    'ask first' is a suggestion; this is a control."""
    print(f"\n  [approval needed] {name}({json.dumps(args)})")
    return input("  allow? [y/N] ").strip().lower() == "y"


# ----------------------------------------------------------------------------
# agent
# ----------------------------------------------------------------------------

@dataclass
class Limits:
    max_steps: int = 10
    max_tokens: int = 100_000
    max_seconds: float = 120.0


@dataclass
class Trace:
    """Full trajectory. You cannot debug an agent from its final answer."""
    steps: list = field(default_factory=list)
    tokens: int = 0
    started: float = field(default_factory=time.time)

    def record(self, **kw):
        self.steps.append({"t": round(time.time() - self.started, 2), **kw})

    def summary(self):
        calls = [s for s in self.steps if s.get("kind") == "tool"]
        errors = [s for s in calls if s.get("error")]
        return {"steps": len(self.steps), "tool_calls": len(calls),
                "errors": len(errors), "tokens": self.tokens,
                "seconds": round(time.time() - self.started, 1)}


class Agent:
    def __init__(self, model, registry: Registry, system: str, limits=Limits()):
        self.model = model
        self.registry = registry
        self.system = system
        self.limits = limits

    def run(self, task: str) -> dict:
        messages = [{"role": "user", "content": task}]
        trace = Trace()
        seen_calls: set[tuple] = set()

        for step in range(1, self.limits.max_steps + 1):
            # --- stop condition: budget ---
            if trace.tokens > self.limits.max_tokens:
                return self._stop("token budget exceeded", messages, trace)
            if time.time() - trace.started > self.limits.max_seconds:
                return self._stop("time limit exceeded", messages, trace)

            reply = self.model(self.system, messages, self.registry.schemas())
            trace.tokens += reply.get("tokens", 0)
            messages.append({"role": "assistant", "content": reply["content"]})
            trace.record(kind="model", step=step, text=reply.get("text", ""))

            calls = reply.get("tool_calls") or []

            # --- stop condition: task complete ---
            if not calls:
                trace.record(kind="done", step=step)
                return {"status": "complete", "answer": reply.get("text", ""),
                        "trace": trace}

            results = []
            for call in calls:
                sig = (call["name"], json.dumps(call["args"], sort_keys=True))

                # --- stop condition: no progress ---
                if sig in seen_calls:
                    results.append({
                        "type": "tool_result",
                        "tool_use_id": call["id"],
                        "content": (f"Error: you already called {call['name']} with these "
                                    "exact arguments and got a result above. Either use "
                                    "that result, try different arguments, or finish."),
                        "is_error": True,
                    })
                    trace.record(kind="tool", step=step, name=call["name"],
                                 error=True, reason="repeat")
                    continue
                seen_calls.add(sig)

                print(f"  -> {call['name']}({json.dumps(call['args'])})")
                out, is_error = self.registry.run(call["name"], call["args"])
                results.append({"type": "tool_result", "tool_use_id": call["id"],
                                "content": out, "is_error": is_error})
                trace.record(kind="tool", step=step, name=call["name"],
                             args=call["args"], error=is_error,
                             result=out[:200])

            messages.append({"role": "user", "content": results})

        # --- stop condition: step cap ---
        return self._stop(f"reached step cap ({self.limits.max_steps})", messages, trace)

    @staticmethod
    def _stop(reason, messages, trace):
        """Partial results with an honest explanation beat silence or a
        fabricated success."""
        return {"status": "incomplete", "reason": reason,
                "partial": messages[-1] if messages else None, "trace": trace}


# ----------------------------------------------------------------------------
# demo: fake tools + a scripted model
# ----------------------------------------------------------------------------

ORDERS = {
    4821: [{"id": 991, "status": "shipped", "total": 4200, "item": "Kettle"},
           {"id": 992, "status": "processing", "total": 1500, "item": "Mug"}],
}


def search_orders(customer_id: int, status: str = None):
    rows = ORDERS.get(customer_id, [])
    if status:
        rows = [r for r in rows if r["status"] == status]
    return {"count": len(rows), "orders": rows, "truncated": False,
            "next_step_hint": "Use get_order_detail(order_id) for line items."}


def build_registry():
    return Registry().add(Tool(
        name="search_orders",
        description=(
            "Search a customer's order history by customer ID. "
            "Use when the user asks about past purchases, order status, or refunds. "
            "Do NOT use to create or modify orders. "
            "Returns up to 20 orders, newest first. "
            'Example: {"customer_id": 4821, "status": "shipped"}'
        ),
        parameters={
            "type": "object",
            "properties": {
                "customer_id": {"type": "integer", "description": "numeric customer ID"},
                "status": {"type": "string",
                           "enum": ["processing", "shipped", "delivered", "cancelled"],
                           "description": "optional filter"},
            },
            "required": ["customer_id"],
        },
        fn=search_orders,
    ))


class MockModel:
    """Scripted responses so the demo runs offline. Deliberately makes a bad
    call first, to show error recovery working."""

    def __init__(self):
        self.turn = 0

    def __call__(self, system, messages, tools):
        self.turn += 1
        if self.turn == 1:      # missing required arg -> recoverable error
            return {"content": "...", "tokens": 120,
                    "text": "Let me look up those orders.",
                    "tool_calls": [{"id": "a1", "name": "search_orders",
                                    "args": {"name": "Ali"}}]}
        if self.turn == 2:      # corrected after reading the error
            return {"content": "...", "tokens": 150,
                    "text": "Retrying with the customer ID.",
                    "tool_calls": [{"id": "a2", "name": "search_orders",
                                    "args": {"customer_id": 4821}}]}
        return {"content": "...", "tokens": 90,
                "text": ("Customer 4821 has 2 orders: #991 Kettle (shipped, 4200) "
                         "and #992 Mug (processing, 1500)."),
                "tool_calls": []}


if __name__ == "__main__":
    agent = Agent(
        model=MockModel(),
        registry=build_registry(),
        system=("You are a support agent. Use search_orders to look up order history. "
                "Plan before acting. State what you learned after each tool result. "
                "When you have the answer, reply without calling a tool."),
        limits=Limits(max_steps=6),
    )

    print("task: what has customer 4821 ordered?\n")
    result = agent.run("What has customer 4821 ordered?")

    print(f"\nstatus: {result['status']}")
    print(f"answer: {result.get('answer') or result.get('reason')}")
    print(f"trace:  {json.dumps(result['trace'].summary())}")
    print("\nNote step 1 failed with a bad argument and the model recovered from "
          "the error text. That is why error messages are written for the model.")
```

---

*End of pack. 13 reference sections and 3 scripts, consolidated from the 17-file version.
The scripts were statically reviewed, not executed — the two stdlib ones need no setup, so
run those first.*











