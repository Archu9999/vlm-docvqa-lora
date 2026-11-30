# VLM DocVQA LoRA

LoRA fine-tuning of **Qwen2-VL-2B-Instruct** for answering questions about
scanned documents (DocVQA). It includes a leak-free train/eval split, the official
**ANLS** metric, and a single evaluation script that compares the base model,
the LoRA model, and a hosted model such as GPT-4o on the same questions.

## What's in here

- **Document-level split.** The public DocVQA release
  (`lmms-lab-encoder/DocVQA`) only has labeled answers for its validation split
  (5,349 questions). I carve my own train/eval split from it **by document
  id**, using a hash, so no page image appears in both sets. Splitting by
  question would leak the same page into training and inflate scores.
- **Answer-only loss.** Prompt and image tokens are masked out of the loss.
  Only the answer tokens are supervised.
- **LoRA on the language model only.** Adapters go on the attention and MLP
  projections of the language model. The vision encoder stays frozen.
- **Visual token budget.** `max_pixels` caps how many image tokens each page
  produces, which controls memory use and speed.
- **ANLS and exact match.** ANLS is the official DocVQA metric. It gives
  partial credit for near-misses like `1,25O` vs `1,250` and none past a 0.5
  edit-distance threshold. Unit tests cover the metric and the split.
- **Per-question predictions.** Every run writes a JSONL file of predictions
  for error analysis.

## Results

The evaluation set is held-out DocVQA documents (about 20% of the 5,349
validation questions, split by document).

| Model | ANLS | Exact match |
|---|---|---|
| Qwen2-VL-2B-Instruct (zero-shot) | *pending GPU run* | |
| Qwen2-VL-2B + LoRA (this repo) | *pending GPU run* | |
| GPT-4o (reference) | *pending* | |

The numbers will be filled in from `results/report_*.json` after the runs.
Nothing here is estimated.

## Quick start

```bash
pip install -r requirements.txt && pytest -q      # metric + split tests, CPU only

pip install -r requirements-gpu.txt               # needs a CUDA GPU (24 GB is enough)
python -m docvqa.evaluate --model Qwen/Qwen2-VL-2B-Instruct --max-eval 500
python -m docvqa.train --max-train 4000 --out checkpoints/qwen2vl-docvqa-lora
python -m docvqa.evaluate --model Qwen/Qwen2-VL-2B-Instruct \
    --adapter checkpoints/qwen2vl-docvqa-lora --max-eval 500

# optional reference model
OPENAI_API_KEY=... python -m docvqa.evaluate --api --model gpt-4o \
    --base-url https://api.openai.com/v1 --max-eval 500
```

## Training settings

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2-VL-2B-Instruct |
| LoRA | r=16, alpha=32, dropout=0.05, LM attention + MLP |
| LR / schedule | 1e-4, cosine, 3% warmup |
| Batch | 2 x 8 gradient accumulation = 16 |
| Precision | bf16, gradient checkpointing |
| Image budget | 256-1024 visual tokens per page |

## Layout

```
docvqa/
  data.py       dataset loading, document-level split, chat messages
  metrics.py    ANLS, normalized exact match, Levenshtein
  train.py      LoRA SFT with answer-only loss
  evaluate.py   local (base or LoRA) and API evaluation, JSONL predictions
tests/
  test_metrics.py
```

## Next steps

- Break ANLS down by `question_types` (tables, forms, handwriting, layout) to see where LoRA helps most.
- Compare full fine-tuning of the projector against LoRA-only.
- Add QLoRA (4-bit) to fit a 7B model on the same GPU.

## About

I built this in November 2026 as a hands-on project on vision-language
fine-tuning for document understanding.

MIT License.
