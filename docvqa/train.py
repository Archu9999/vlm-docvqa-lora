"""LoRA fine-tuning of Qwen2-VL-2B-Instruct on document VQA.

Only the answer tokens are supervised. The vision tower is frozen; LoRA
adapters go on the language model's attention and MLP projections.

Example:
    python -m docvqa.train --max-train 4000 --out checkpoints/qwen2vl-docvqa-lora
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration, Trainer, TrainingArguments

from docvqa.data import build_messages, load_splits


class Collator:
    def __init__(self, processor) -> None:
        self.processor = processor

    def __call__(self, rows: list[dict]) -> dict:
        images = [r["image"].convert("RGB") for r in rows]
        answers = [r["answers"][0] for r in rows]  # train on the first reference answer
        full = [
            self.processor.apply_chat_template(build_messages(r["question"], a), tokenize=False)
            for r, a in zip(rows, answers)
        ]
        prompts = [
            self.processor.apply_chat_template(
                build_messages(r["question"]), tokenize=False, add_generation_prompt=True
            )
            for r in rows
        ]
        batch = self.processor(text=full, images=images, return_tensors="pt", padding=True)
        prompt_lens = self.processor(text=prompts, images=images, return_tensors="pt", padding=True)[
            "attention_mask"
        ].sum(dim=1)

        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        for i, n in enumerate(prompt_lens.tolist()):
            labels[i, :n] = -100  # right padding: the prompt is the prefix
        batch["labels"] = labels
        return batch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    p.add_argument("--out", type=Path, default=Path("checkpoints/qwen2vl-docvqa-lora"))
    p.add_argument("--max-train", type=int, default=4000)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--max-pixels", type=int, default=1024 * 28 * 28, help="caps visual tokens per page")
    args = p.parse_args()

    train, _ = load_splits(max_train=args.max_train)
    print(f"training on {len(train)} questions")

    processor = AutoProcessor.from_pretrained(args.model, min_pixels=256 * 28 * 28, max_pixels=args.max_pixels)
    processor.tokenizer.padding_side = "right"
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=2 * args.lora_r,
            lora_dropout=0.05,
            # language-model projections only; the vision tower stays frozen
            target_modules=r".*model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.out),
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_ratio=0.03,
            lr_scheduler_type="cosine",
            bf16=True,
            logging_steps=10,
            save_strategy="epoch",
            remove_unused_columns=False,
            report_to="none",
        ),
        train_dataset=train,
        data_collator=Collator(processor),
    ).train()
    model.save_pretrained(args.out)
    processor.save_pretrained(args.out)
    print(f"saved LoRA adapter to {args.out}")


if __name__ == "__main__":
    main()
